"""
Unified Pluggable Brain Plugin Interface (`Brain`) + Reference Baseline Plugins.

Every controller — Heuristic, OpenG2G, SafeRL, Sequence RL Agent, or LLM Agent —
receives the EXACT SAME ultra-pure raw `SimObservation` (ZERO mode flags, ZERO priors,
ZERO derived timers, ZERO grid Jacobian probes, ZERO violation receipts) and returns
an ORDERED `list[TaskCommand]`.

Any algorithm-specific bookkeeping (e.g., tracking past arrival rates, estimating job
dwell/runtime, or consulting static model-sizing constants) belongs strictly INSIDE the
brain plugin itself — NEVER baked into the simulator observation!
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import ceil
from typing import Sequence

from .environment import SimObservation
from .task import TaskCommand


@dataclass(frozen=True)
class EpisodeMeta:
    """Minimal public deployment metadata handed to a brain once at episode start."""

    scenario_key: str
    horizon_s: float
    dt_s: float = 30.0
    n_nodes: int = 32
    gpus_per_node: int = 4


class Brain(ABC):
    """Abstract base class for ANY pluggable scheduler / RL / Agent brain."""

    name: str = "UnnamedBrain"

    def reset(self, meta: EpisodeMeta) -> None:
        """Called once before tick 0 of an episode."""
        self._meta = meta

    @abstractmethod
    def act(self, obs: SimObservation) -> Sequence[TaskCommand]:
        """Return an ORDERED list of `TaskCommand`s given ultra-pure raw `obs`."""
        raise NotImplementedError

    def on_step_end(self, next_obs: SimObservation, step_row: dict) -> None:
        """Optional post-step hook for online learning / trajectory recording."""
        return None


# ======================================================================================
# Reference Pluggable Brain 1: Compute-First Baseline & Standard Post-Horizon Drain Brain
# ======================================================================================

# Static serving-capacity constants owned strictly by the HEURISTIC baseline (NOT by sim_core!)
_HEURISTIC_ONLINE_SPECS = {
    # model: (prefill_tps, decode_tps_at_b128, typ_in_tok, typ_out_tok)
    "llama8b":  (15232.6, 6088.3, 1660.0, 404.6),
    "qwen32b":  ( 8568.4, 4493.5, 1660.0, 624.1),
    "llama70b": ( 8704.4, 3428.2, 1660.0, 358.9),
}


def _free_gpus_per_node(free_gpu_ids: tuple[int, ...], n_nodes: int = 32, gpus_per_node: int = 4) -> list[int]:
    counts = [0] * n_nodes
    for g in free_gpu_ids:
        counts[g // gpus_per_node] += 1
    return counts


class ComputeFirstBrain(Brain):
    """
    Reference Compute-First (A-H style) pluggable brain — also serves as the canonical
    post-horizon FIFO tail-drain brain. Uses ONLY the ultra-pure raw `SimObservation`
    and maintains its own arrival-rate / dwell trackers internally.
    """

    name = "ComputeFirst"

    def __init__(self, *, headroom: float = 0.55, down_hold_s: float = 600.0, min_dwell_s: float = 60.0):
        self.headroom = float(headroom)
        self.down_hold_s = float(down_hold_s)
        self.min_dwell_s = float(min_dwell_s)
        self.dt_s: float = 30.0
        self.n_nodes: int = 32
        self.gpus_per_node: int = 4
        self.low_since: dict[str, float] = {}
        self._prev_arrived: dict[str, int] = {}
        self._prev_time_s: float | None = None
        self._last_cmd_s: dict[str, float] = {}
        self._est_run_s: dict[str, float] = {}

    def reset(self, meta: EpisodeMeta) -> None:
        super().reset(meta)
        self.dt_s = float(meta.dt_s)
        self.n_nodes = meta.n_nodes
        self.gpus_per_node = meta.gpus_per_node
        self.low_since.clear()
        self._prev_arrived.clear()
        self._prev_time_s = None
        self._last_cmd_s.clear()
        self._est_run_s.clear()

    def _update_self_trackers(self, obs: SimObservation) -> dict[str, float]:
        """Compute recent arrival rate & self-tracked task runtime purely from raw `obs`."""
        dt = max(obs.time_s - self._prev_time_s, 1.0) if self._prev_time_s is not None else self.dt_s
        rates: dict[str, float] = {}
        for v in obs.online_views:
            prev = self._prev_arrived.get(v.model, 0)
            rates[v.model] = max(0.0, (v.arrived - prev) / dt) if self._prev_time_s is not None else 0.0
            self._prev_arrived[v.model] = v.arrived

        if self._prev_time_s is not None:
            for t in obs.tasks:
                if t.status == "running":
                    self._est_run_s[t.task_id] = self._est_run_s.get(t.task_id, 0.0) + dt
        self._prev_time_s = obs.time_s
        return rates

    def _self_dwell_ok(self, task_id: str, now_s: float) -> bool:
        return (now_s - self._last_cmd_s.get(task_id, -1e12)) >= self.min_dwell_s - 1e-8

    def _mark_cmds(self, cmds: list[TaskCommand], now_s: float) -> None:
        for c in cmds:
            if c.action in ("start", "pause", "set_batch"):
                self._last_cmd_s[c.task_id] = now_s

    def _plan_online(
        self,
        obs: SimObservation,
        rates: dict[str, float],
        headroom: float,
    ) -> tuple[list[TaskCommand], list[tuple[str, int, int, int]]]:
        """Compute desired replica counts purely from raw online counters + heuristic constants."""
        downs: list[TaskCommand] = []
        ups: list[tuple[str, int, int, int]] = []
        for m in obs.online_views:
            prefill_tps, decode_tps, in_tok, out_tok = _HEURISTIC_ONLINE_SPECS[m.model]
            rate = rates[m.model]
            load = ((rate * in_tok / prefill_tps) + (rate * out_tok / decode_tps)) / headroom
            backlog = m.queued / max(1.0, rate * self.dt_s)
            want = max(1, min(24, ceil(load + backlog)))
            if m.oldest_wait_s > 1.0:
                want = max(want, min(24, m.ready + m.loading + 1))

            cur = m.ready + m.loading
            if want >= cur:
                self.low_since.pop(m.model, None)
                if want > cur:
                    ups.append((m.model, cur, want, m.gpus_per_replica))
            else:
                since = self.low_since.setdefault(m.model, obs.time_s)
                if obs.time_s - since >= self.down_hold_s:
                    downs.append(TaskCommand(f"online:{m.model}", action="scale_replicas", target_replicas=max(1, cur - 1)))
                    self.low_since[m.model] = obs.time_s
        return downs, ups

    def act(self, obs: SimObservation) -> list[TaskCommand]:
        rates = self._update_self_trackers(obs)
        downs, ups = self._plan_online(obs, rates, self.headroom)

        per_node = _free_gpus_per_node(obs.free_gpu_ids, self.n_nodes, self.gpus_per_node)
        pauses: list[TaskCommand] = []
        paused_ids: set[str] = set()

        victims = sorted(
            (
                t for t in obs.tasks
                if t.kind in ("offline", "training")
                and t.status == "running"
                and self._self_dwell_ok(t.task_id, obs.time_s)
            ),
            key=lambda t: (t.kind == "training", t.priority == "high", t.arrival_s, t.task_id),
        )
        v_idx = 0
        up_cmds: list[TaskCommand] = []
        for model, cur, want, width in ups:
            for _ in range(want - cur):
                cands = [n for n, cnt in enumerate(per_node) if cnt >= width]
                if not cands:
                    while v_idx < len(victims):
                        v = victims[v_idx]
                        v_idx += 1
                        pauses.append(TaskCommand(v.task_id, action="pause"))
                        paused_ids.add(v.task_id)
                        if v.kind == "offline":
                            for g in v.gpu_ids:
                                per_node[g // self.gpus_per_node] += 1
                            cands = [n for n, cnt in enumerate(per_node) if cnt >= width]
                            if cands:
                                break
                        else:
                            break
                if cands:
                    best = min(cands, key=lambda n: per_node[n])
                    per_node[best] -= width
            up_cmds.append(TaskCommand(f"online:{model}", action="scale_replicas", target_replicas=want))

        waiting_off = sorted(
            (t for t in obs.tasks if t.kind == "offline" and t.status in ("queued", "paused") and t.task_id not in paused_ids),
            key=lambda t: (t.arrival_s, t.task_id),
        )
        waiting_tr = sorted(
            (t for t in obs.tasks if t.kind == "training" and t.status in ("queued", "paused") and t.task_id not in paused_ids),
            key=lambda t: (t.priority != "high", t.arrival_s, t.task_id),
        )
        starts: list[TaskCommand] = [TaskCommand(t.task_id, action="start", batch_size=128) for t in waiting_off]
        starts.extend(TaskCommand(t.task_id, action="start") for t in waiting_tr)

        cmds = downs + pauses + up_cmds + starts
        self._mark_cmds(cmds, obs.time_s)
        return cmds


# ======================================================================================
# Reference Pluggable Brain 2: Lightweight Pure-Physical Grid-Aware Heuristic Plugin
# ======================================================================================

class GridAwareHeuristicBrain(ComputeFirstBrain):
    """
    Mode-free, Jacobian-free, prior-free reference grid-aware heuristic plugin using ONLY
    ultra-pure raw `SimObservation` (voltage, DR cap, raw tasks & online counters).
    """

    name = "GridAwareHeuristic"

    def __init__(
        self,
        *,
        v_warn: float = 0.954,
        v_crit: float = 0.951,
        v_safe: float = 0.957,
        min_dwell_s: float = 60.0,
    ):
        super().__init__(headroom=0.55, down_hold_s=600.0, min_dwell_s=min_dwell_s)
        self.v_warn = float(v_warn)
        self.v_crit = float(v_crit)
        self.v_safe = float(v_safe)

    def act(self, obs: SimObservation) -> list[TaskCommand]:
        rates = self._update_self_trackers(obs)

        # Pure physical triggers (ZERO `mode` flag!)
        dr_stress = (obs.active_cap_kw is not None) and (obs.pod_power_kw > obs.active_cap_kw - 3.0)
        dr_hold = (obs.active_cap_kw is not None) and (obs.pod_power_kw > obs.active_cap_kw - 8.0)
        uv_crit = obs.min_pu < self.v_crit
        uv_warn = obs.min_pu < self.v_warn
        grid_safe = (not dr_hold) and (obs.min_pu >= self.v_safe)
        online_busy = any(v.oldest_wait_s > 0.35 or v.recent_p95_ttft_s > 1.15 for v in obs.online_views)

        if online_busy:
            headroom, down_hold = 0.55, 600.0
        elif uv_crit or dr_stress:
            headroom, down_hold = 0.92, 180.0
        elif uv_warn or dr_hold:
            headroom, down_hold = 0.78, 300.0
        else:
            headroom, down_hold = 0.55, 600.0

        saved_hold = self.down_hold_s
        self.down_hold_s = down_hold
        downs, ups = self._plan_online(obs, rates, headroom)
        self.down_hold_s = saved_hold

        pauses: list[TaskCommand] = []
        batch_cmds: list[TaskCommand] = []
        paused_ids: set[str] = set()

        if uv_crit or dr_stress:
            shed_tr = sorted(
                (
                    t for t in obs.tasks
                    if t.kind == "training"
                    and t.status == "running"
                    and t.priority != "high"
                    and self._self_dwell_ok(t.task_id, obs.time_s)
                    and (obs.time_s - t.arrival_s - self._est_run_s.get(t.task_id, 0.0)) < 18.0 * 3600.0
                ),
                key=lambda t: (-t.required_gpus, t.arrival_s),
            )
            if shed_tr:
                v = shed_tr[0]
                pauses.append(TaskCommand(v.task_id, action="pause"))
                paused_ids.add(v.task_id)
            else:
                shed_off = sorted(
                    (
                        t for t in obs.tasks
                        if t.kind == "offline"
                        and t.status == "running"
                        and self._self_dwell_ok(t.task_id, obs.time_s)
                        and (obs.time_s - t.arrival_s - self._est_run_s.get(t.task_id, 0.0)) < 35.0 * 60.0
                    ),
                    key=lambda t: (-t.required_gpus, t.arrival_s),
                )
                for v in shed_off[:2]:
                    if dr_stress:
                        pauses.append(TaskCommand(v.task_id, action="pause"))
                        paused_ids.add(v.task_id)
                    elif v.batch_size != 32:
                        batch_cmds.append(TaskCommand(v.task_id, action="set_batch", batch_size=32))
        elif grid_safe:
            for t in obs.tasks:
                if t.kind == "offline" and t.status == "running" and t.batch_size != 128 and self._self_dwell_ok(t.task_id, obs.time_s):
                    batch_cmds.append(TaskCommand(t.task_id, action="set_batch", batch_size=128))

        per_node = _free_gpus_per_node(obs.free_gpu_ids, self.n_nodes, self.gpus_per_node)
        for v_id in paused_ids:
            v = next(t for t in obs.tasks if t.task_id == v_id)
            if v.kind == "offline":
                for g in v.gpu_ids:
                    per_node[g // self.gpus_per_node] += 1

        up_cmds: list[TaskCommand] = []
        extra_victims = sorted(
            (
                t for t in obs.tasks
                if t.kind in ("offline", "training")
                and t.status == "running"
                and t.task_id not in paused_ids
                and self._self_dwell_ok(t.task_id, obs.time_s)
            ),
            key=lambda t: (t.kind == "training", t.priority == "high", t.arrival_s, t.task_id),
        )
        v_idx = 0
        for model, cur, want, width in ups:
            for _ in range(want - cur):
                cands = [n for n, cnt in enumerate(per_node) if cnt >= width]
                if not cands:
                    while v_idx < len(extra_victims):
                        v = extra_victims[v_idx]
                        v_idx += 1
                        pauses.append(TaskCommand(v.task_id, action="pause"))
                        paused_ids.add(v.task_id)
                        if v.kind == "offline":
                            for g in v.gpu_ids:
                                per_node[g // self.gpus_per_node] += 1
                            cands = [n for n, cnt in enumerate(per_node) if cnt >= width]
                            if cands:
                                break
                        else:
                            break
                if cands:
                    best = min(cands, key=lambda n: per_node[n])
                    per_node[best] -= width
            up_cmds.append(TaskCommand(f"online:{model}", action="scale_replicas", target_replicas=want))

        starts: list[TaskCommand] = []
        waiting_off = sorted(
            (t for t in obs.tasks if t.kind == "offline" and t.status in ("queued", "paused") and t.task_id not in paused_ids),
            key=lambda t: (t.arrival_s, t.task_id),
        )
        for t in waiting_off:
            waited = obs.time_s - t.arrival_s - self._est_run_s.get(t.task_id, 0.0)
            if grid_safe or (not dr_stress and waited >= 25.0 * 60.0):
                b = 128 if grid_safe else 32
                starts.append(TaskCommand(t.task_id, action="start", batch_size=b))

        waiting_tr = sorted(
            (t for t in obs.tasks if t.kind == "training" and t.status in ("queued", "paused") and t.task_id not in paused_ids),
            key=lambda t: (t.priority != "high", t.arrival_s, t.task_id),
        )
        for t in waiting_tr:
            waited = obs.time_s - t.arrival_s - self._est_run_s.get(t.task_id, 0.0)
            urgent = (t.priority == "high" and waited >= 45.0 * 60.0) or (waited >= 14.0 * 3600.0)
            if grid_safe or (not uv_crit and not dr_stress and urgent):
                starts.append(TaskCommand(t.task_id, action="start"))

        cmds = downs + pauses + batch_cmds + up_cmds + starts
        self._mark_cmds(cmds, obs.time_s)
        return cmds
