"""
Pure-Physical Unified Closed-Loop Simulation Foundation (`UnifiedSimEnv`).

Architecture (Pure-Physical Dumb Coordinator + Pluggable Brain + 3 Isolated Engines):
1. All workloads (online services, offline inference jobs, distributed training jobs)
   are represented by ONE unified `WorkloadTask` class carrying `kind in {"online", "offline", "training"}`.
2. Any pluggable brain (RL, Autoregressive Agent, LLM Agent, Heuristic) reads immutable
   pure-physical `SimObservation` (ZERO hidden future truth, ZERO artificial rule-violation cheat
   receipts) and emits an ordered `list[TaskCommand]`.
3. `UnifiedSimEnv` is a DUMB, FAITHFUL PHYSICAL COORDINATOR:
   - Sole owner of `SharedPool` (128 GPUs = 32 nodes x 4 GPUs); none of the 3 engines holds a reference!
   - Executes `commands` STRICTLY in the exact order received: ZERO automatic sorting, ZERO hidden
     auto-borrowing/preemption!
   - Any physically illegal or infeasible command (wrong action for kind, dwell < 60 s, insufficient
     free GPUs, unknown/unreleased/finished task) is SILENTLY SKIPPED so the task stays unchanged;
     real physical consequences (grid voltage drop, TTFT spike, queue delay) teach the brain!
   - Immediate 0 s pauses (offline pause, idle online replica removal) release GPUs right away during
     command execution so later commands in the SAME ordered list can acquire them if the brain
     ordered releases before allocations.
4. Two-Phase Barrier Synchronization:
   - All 3 isolated engines advance over `[t_k, t_k + dt_s]` without touching `SharedPool`.
   - After all 3 engines finish, `UnifiedSimEnv` atomically releases all `bill.released_owners` at
     `t_k + dt_s`, guaranteeing bit-exact invariance to engine execution order!
5. `UnifiedPowerMeter` combines the 3 bills with ZERO host/idle double counting to compute total
   facility power `pod_kw`, which feeds directly into OpenDSS (`IEEE 13` or `IEEE 34`) for exact
   three-phase AC power flow voltage solving.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import numpy as np

from closedloop_v2.grid_meter import (
    DREvent,
    DRSchedule,
    GridConfig,
    MeterConfig,
    meter_interval,
)
from stage3_benchmark.engine import profile_library
from stage5_rf.final import grid as grid5
from stage5_rf.final.guard import read as read_json
from stage5_rf.step2.design import OLD as S5_OLD

from .offline_engine import OfflineEngine
from .online_engine import OnlineEngine
from .pool import SharedPool
from .task import EnergyBill, OnlineStatusView, TaskCommand, TaskView, WorkloadTask
from .training_engine import TrainingEngine


@dataclass(frozen=True)
class SimObservation:
    """
    Ultra-pure raw physical read-only snapshot handed identically to every pluggable brain:
    - ZERO mode flags, ZERO grid-Jacobian probes, ZERO pre-profiled lookup priors,
      ZERO derived timers/history, ZERO future request peeking, ZERO violation receipts.
    """

    time_s: float
    pod_power_kw: float
    min_pu: float
    max_pu: float
    active_cap_kw: float | None
    announced_caps: tuple[tuple[float, float, float], ...]
    free_gpu_ids: tuple[int, ...]
    tasks: tuple[TaskView, ...]
    online_views: tuple[OnlineStatusView, ...]


class UnifiedPowerMeter:
    """Combines 3 isolated EnergyBills into exact facility active/reactive power (no double counting)."""

    def __init__(self, config: MeterConfig | None = None):
        self.config = config or MeterConfig()

    def compute(self, on_bill: EnergyBill, of_bill: EnergyBill, tr_bill: EnergyBill, dt_s: float):
        # Whole-node CPU+GPU domain (training ONLY)
        tr_active_j = tr_bill.whole_node_active_j
        tr_trans_j = tr_bill.whole_node_transition_j
        tr_covered_s = tr_bill.whole_node_covered_s
        tr_active_s = tr_bill.whole_node_active_s

        # GPU-only domain (online + offline combined cleanly)
        inf_active_j = on_bill.gpu_only_active_j + of_bill.gpu_only_active_j
        inf_trans_j = on_bill.gpu_only_transition_j + of_bill.gpu_only_transition_j
        inf_busy_gpu_s = on_bill.gpu_only_busy_gpu_s + of_bill.gpu_only_busy_gpu_s

        return meter_interval(
            dt_s,
            measured_training_j_by_node=tr_active_j,
            measured_inference_gpu_j_by_node=inf_active_j,
            parameterized_transition_j_by_node={
                "cpu_gpu_node": tr_trans_j,
                "gpu_only": inf_trans_j,
            },
            training_covered_s_by_node=tr_covered_s,
            inference_busy_gpu_s_by_node=inf_busy_gpu_s,
            training_active_s_by_node=tr_active_s,
            config=self.config,
        )


def build_tasks_from_manifest(manifest: dict) -> tuple[list[WorkloadTask], list[WorkloadTask]]:
    """Convert a frozen week manifest into clean `WorkloadTask` lists for training and offline engines."""
    tr_tasks: list[WorkloadTask] = []
    of_tasks: list[WorkloadTask] = []

    for rec in manifest.get("jobs", []):
        kind = rec["kind"]
        model = rec["model"]
        gpus = int(rec["execution_gpus"])

        if kind == "training":
            tr_tasks.append(
                WorkloadTask(
                    task_id=str(rec["job_id"]),
                    kind="training",
                    model=model,
                    priority=str(rec.get("qos", "normal")),
                    arrival_s=float(rec["arrival_s"]),
                    required_nodes=int(rec["source_requested_nodes"]),
                    required_gpus=gpus,
                    status="unreleased",
                    batch_size=None,
                    _total_work=float(rec["groundtruth_total_work"]),
                    _profile_key=str(rec["profile_key"]),
                )
            )
        elif kind == "offline":
            of_tasks.append(
                WorkloadTask(
                    task_id=str(rec["job_id"]),
                    kind="offline",
                    model=model,
                    priority="normal",
                    arrival_s=float(rec["arrival_s"]),
                    required_nodes=0,
                    required_gpus=gpus,
                    status="unreleased",
                    batch_size=128,
                    _total_work=float(rec["groundtruth_total_work"]),
                    _profile_key=str(rec["profile_key"]),
                )
            )
        else:
            raise ValueError(f"Unexpected manifest job kind: {kind}")

    return tr_tasks, of_tasks


class UnifiedSimEnv:
    """
    Pure-physical 3-engine simulation foundation.

    Usage:
        env = UnifiedSimEnv(manifest, output_dir, net="34", reg="auto", mode="aggregate")
        obs = env.observe()
        row = env.step(ordered_commands, dt_s=30.0)
    """

    def __init__(
        self,
        manifest: dict,
        output_dir: Path | str,
        *,
        net: str = "34",
        reg: str = "auto",
        mode: str = "aggregate",
        source_stop_s: float | None = None,
        min_dwell_s: float = 60.0,
        background_tail: str = "wrap",
    ):
        if background_tail not in ("wrap", "hold_last"):
            raise ValueError(f"Unsupported background_tail={background_tail!r}; expected 'wrap' or 'hold_last'")
        self.manifest = manifest
        self.output_dir = Path(output_dir)
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.net = str(net)
        self.reg = str(reg)
        self.mode = str(mode)
        self.background_tail = str(background_tail)
        self.now: float = 0.0

        # 1. Shared 128-GPU physical resource pool (OWNED EXCLUSIVELY BY UnifiedSimEnv!)
        self.pool = SharedPool(n_nodes=32, gpus_per_node=4)

        # 2. Three completely isolated workload physics engines (ZERO reference to self.pool!)
        profiles = profile_library()
        tr_tasks, of_tasks = build_tasks_from_manifest(manifest)

        self.online = OnlineEngine(
            self.output_dir / "online",
            n_nodes=self.pool.n_nodes,
            gpus_per_node=self.pool.gpus_per_node,
            source_stop_s=source_stop_s,
            min_dwell_s=min_dwell_s,
        )
        self.offline = OfflineEngine(
            of_tasks,
            profiles,
            n_nodes=self.pool.n_nodes,
            gpus_per_node=self.pool.gpus_per_node,
            min_dwell_s=min_dwell_s,
        )
        self.training = TrainingEngine(
            tr_tasks,
            profiles,
            n_nodes=self.pool.n_nodes,
            gpus_per_node=self.pool.gpus_per_node,
            min_dwell_s=min_dwell_s,
        )

        # Dispatch table keyed strictly by task.kind
        self.engines = {
            "online": self.online,
            "offline": self.offline,
            "training": self.training,
        }

        # Unified task registry (ALL tasks across all 3 kinds in ONE lookup table)
        self.all_tasks: dict[str, WorkloadTask] = {}
        self.all_tasks.update(self.online.tasks)
        self.all_tasks.update(self.offline.tasks)
        self.all_tasks.update(self.training.tasks)

        # 3. Unified power meter + OpenDSS three-phase AC grid
        self.meter = UnifiedPowerMeter()
        bg = manifest["background"]
        dr_events = tuple(
            DREvent(e["event_id"], float(e["notice_s"]), float(e["start_s"]), float(e["end_s"]), float(e["cap_kw"]))
            for e in manifest.get("dr_events", [])
        )
        dr = DRSchedule(dr_events)
        gcfg = GridConfig(background_tail="hold_last")
        gain = read_json(S5_OLD / "gain.json")["gain"] if self.net == "34" else 1.0
        self.grid = grid5.factory(gcfg, dr=dr, net=self.net, reg=self.reg, gain=gain)
        self.grid.demand_mw = np.array(bg["demand_mw"], dtype=float)
        self.grid.prior_peak_mw = float(bg["reference_mw"])
        self.grid.background_shape = self.grid.demand_mw / self.grid.prior_peak_mw
        self.grid._last_hour = None
        if self.background_tail == "wrap":
            n_bg_hours = len(self.grid.demand_mw)

            def _wrap_hour(t_s: float) -> int:
                if not np.isfinite(t_s) or t_s < 0:
                    raise ValueError("Grid time must be finite and nonnegative")
                return int(t_s // 3600) % n_bg_hours

            self.grid._hour = _wrap_hour

        # Initial steady operating point (all-idle facility base = 15.36 kW)
        self.pod_power_kw: float = 15.36
        self.grid_state: dict = self.grid.evaluate(0.0, self.pod_power_kw, mode=self.mode)
        self.under_pu_s: float = 0.0
        self.over_pu_s: float = 0.0
        self.undervoltage_s: float = 0.0
        self.overvoltage_s: float = 0.0
        self.dr_excess_kwh: float = 0.0
        self.pod_energy_kwh: float = 0.0
        self.transition_kwh: float = 0.0
        self.history: list[dict] = []

    @property
    def all_complete(self) -> bool:
        """True once all training jobs, offline jobs, and online requests have finished."""
        return bool(self.training.all_finished and self.offline.all_finished and self.online.all_complete)

    def close(self) -> None:
        """Flush and close any underlying memory-mapped request journals cleanly."""
        self.online.close()

    def observe(self) -> SimObservation:
        """Build ultra-pure raw physical observation (ZERO priors, ZERO mode flag, ZERO derived timers)."""
        visible = tuple(
            t.to_public_view()
            for t in self.all_tasks.values()
            if t.status not in ("unreleased", "finished")
        )
        caps = self.grid.dr.notified_events(self.now) if self.mode == "single" else []
        announced = tuple((float(e.start_s), float(e.end_s), float(e.cap_kw)) for e in caps)
        active_cap = self.grid.dr.active_cap(self.now) if self.mode == "single" else None

        return SimObservation(
            time_s=self.now,
            pod_power_kw=self.pod_power_kw,
            min_pu=float(self.grid_state["min_pu"]),
            max_pu=float(self.grid_state["max_pu"]),
            active_cap_kw=active_cap,
            announced_caps=announced,
            free_gpu_ids=self.pool.free_gpu_ids,
            tasks=visible,
            online_views=self.online.observe_online_views(),
        )

    def apply_commands(self, commands: list[TaskCommand] | tuple[TaskCommand, ...]) -> None:
        """
        Dumb, faithful, pure-physical command executor:
        - Executes commands STRICTLY in the exact order given (ZERO automatic re-sorting!).
        - ZERO hidden borrowing or preemption!
        - Any illegal, duplicate, or currently infeasible command is silently skipped so the
          task remains unchanged (ZERO artificial violation receipts returned to the brain).
        """
        seen: set[tuple[str, str]] = set()
        for cmd in commands:
            t = self.all_tasks.get(cmd.task_id)
            if t is None or t.status in ("unreleased", "finished"):
                continue
            key = (cmd.task_id, cmd.action)
            if key in seen:
                continue
            seen.add(key)

            if cmd.action == "keep":
                continue

            # ---- 1. Training commands ----
            if t.kind == "training":
                if cmd.action == "start":
                    if not self.training.can_start(t.task_id):
                        continue
                    owner = self.training.owner_id(t.task_id)
                    gpus = self.pool.alloc_whole_nodes(owner, t.required_nodes)
                    if gpus is None:
                        continue
                    ok, _ = self.training.apply_command(cmd, gpu_ids=gpus)
                    if ok:
                        self.online.invalidate_cache(gpus)
                    else:
                        self.pool.release(owner)
                elif cmd.action == "pause":
                    self.training.apply_command(cmd)
                # All other actions (e.g. set_batch, scale_replicas) are physically impossible -> silent no-op

            # ---- 2. Offline inference commands ----
            elif t.kind == "offline":
                if cmd.action == "start":
                    if not self.offline.can_start(t.task_id, cmd.batch_size):
                        continue
                    owner = self.offline.owner_id(t.task_id)
                    gpus = self.pool.alloc_single_node(owner, t.required_gpus)
                    if gpus is None:
                        continue
                    ok, _ = self.offline.apply_command(cmd, gpu_ids=gpus)
                    if ok:
                        self.online.invalidate_cache(gpus)
                    else:
                        self.pool.release(owner)
                elif cmd.action == "pause":
                    ok, released = self.offline.apply_command(cmd)
                    if ok:
                        for owner in released:
                            self.pool.release(owner)
                elif cmd.action == "set_batch":
                    self.offline.apply_command(cmd)
                # All other actions (e.g. scale_replicas) -> silent no-op

            # ---- 3. Online serving commands ----
            elif t.kind == "online":
                if cmd.action == "set_batch":
                    self.online.apply_set_batch(t.task_id, cmd.batch_size)
                elif cmd.action == "scale_replicas":
                    if cmd.target_replicas is None or int(cmd.target_replicas) < 1:
                        continue
                    want = int(cmd.target_replicas)
                    changed_down, released = self.online.scale_down_to(t.task_id, want)
                    for owner in released:
                        self.pool.release(owner)

                    need = self.online.scale_up_deficit(t.task_id, want)
                    added_any = False
                    for _ in range(need):
                        tmp_owner = f"online:pending:{t.task_id}"
                        gpus = self.pool.alloc_single_node(tmp_owner, t.required_gpus)
                        if gpus is None:
                            # Out of single-node free GPUs -> stop here (ZERO hidden preemption!)
                            break
                        self.pool.release(tmp_owner)
                        owner = self.online.add_replica_with_gpus(t.task_id, gpus)
                        self.pool.register_allocated(owner, gpus)
                        added_any = True

                    if changed_down or added_any:
                        self.online.mark_scale_command(t.task_id)
                # All other actions (e.g. start, pause) -> silent no-op

        self.pool.verify_integrity()

    def step(
        self,
        commands: list[TaskCommand] | tuple[TaskCommand, ...],
        dt_s: float = 30.0,
        *,
        _engine_order: tuple[str, str, str] = ("online", "offline", "training"),
    ) -> dict:
        """
        Execute one pure-physical 30 s tick with Two-Phase Barrier synchronization:
        1. Step B (`t_k`): execute `commands` strictly in received order on `self.pool`.
        2. Step C (`t_k -> t_k + dt_s`): advance all 3 isolated engines (NONE touches `self.pool`).
        3. Step D (`t_k + dt_s` barrier): atomically return all `bill.released_owners` to `self.pool`.
        4. Step E (`t_k + dt_s`): meter facility power and solve OpenDSS three-phase AC power flow.
        """
        self.apply_commands(commands)
        t_end = self.now + float(dt_s)

        # Advance the 3 completely isolated workload engines (order-invariant!)
        bills: dict[str, EnergyBill] = {}
        for kind in _engine_order:
            bills[kind] = self.engines[kind].advance(t_end)

        on_bill = bills["online"]
        of_bill = bills["offline"]
        tr_bill = bills["training"]

        # Two-Phase Barrier at t_end: atomically return all mid-step releases to SharedPool
        for bill in (on_bill, of_bill, tr_bill):
            for owner in bill.released_owners:
                self.pool.release(owner)
        self.pool.verify_integrity()

        # Unified facility power meter (zero double counting)
        mres = self.meter.compute(on_bill, of_bill, tr_bill, dt_s)
        self.now = t_end
        self.pod_power_kw = float(mres.pod_facility_kw)
        self.pod_energy_kwh += float(mres.pod_facility_j) / 3.6e6
        trans_j = float(
            tr_bill.whole_node_transition_j.sum()
            + on_bill.gpu_only_transition_j.sum()
            + of_bill.gpu_only_transition_j.sum()
        )
        self.transition_kwh += trans_j / 3.6e6

        # Solve three-phase AC power flow in OpenDSS
        self.grid_state = self.grid.evaluate(self.now, self.pod_power_kw, mode=self.mode)
        under = float(self.grid_state.get("under", 0.0))
        over = float(self.grid_state.get("over", 0.0))
        u_step = under * dt_s
        o_step = over * dt_s
        dr_step_kwh = float(self.grid.dr.excess_kwh(self.now, dt_s, self.pod_power_kw)) if self.mode == "single" else 0.0
        self.under_pu_s += u_step
        self.over_pu_s += o_step
        self.dr_excess_kwh += dr_step_kwh
        if self.grid_state["min_pu"] < 0.95:
            self.undervoltage_s += dt_s
        if self.grid_state["max_pu"] > 1.05:
            self.overvoltage_s += dt_s

        row = {
            "time_s": self.now,
            "dt_s": float(dt_s),
            "pod_kw": self.pod_power_kw,
            "pcc_kw": float(self.grid_state.get("pcc_kw", 0.0)),
            "min_pu": float(self.grid_state["min_pu"]),
            "max_pu": float(self.grid_state["max_pu"]),
            "under": under,
            "over": over,
            "dr_excess_kwh": dr_step_kwh,
            "transition_j": trans_j,
            "online_gpus": on_bill.allocated_gpu_s / dt_s,
            "offline_gpus": of_bill.allocated_gpu_s / dt_s,
            "training_gpus": tr_bill.allocated_gpu_s / dt_s,
        }
        self.history.append(row)
        return row
