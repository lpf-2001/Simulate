"""
Dedicated Physics Engine 3: Online LLM Serving (`OnlineEngine`).

Completely isolated from `SharedPool` and sibling engines:
- Wraps the verified 27.3M-request event-driven Azure `OnlineWorkload` engine behind
  3 persistent `WorkloadTask(kind="online")` objects (`online:llama8b`, `online:qwen32b`,
  `online:llama70b`).
- Does NOT hold or mutate `SharedPool`:
    * `UnifiedSimEnv` allocates single-node GPUs and passes them into `add_replica_with_gpus`.
    * Idle replica removals return immediately released owners to `UnifiedSimEnv`.
    * Draining replicas that finish mid-step are returned via `EnergyBill.released_owners`
      for atomic barrier release at `t_end`.
- Pure physical execution: illegal actions (`start`, `pause`, invalid batch, `target_replicas < 1`)
  silently no-op and leave services unchanged (never crash).
"""
from __future__ import annotations

from pathlib import Path

from closedloop_v2.online_workload import OnlineWorkload, MODEL_LABELS, MODEL_GPUS
from .task import EnergyBill, OnlineStatusView, VALID_BATCHES, WorkloadTask

EPS = 1e-8


class OnlineEngine:
    def __init__(
        self,
        output_dir: Path,
        *,
        n_nodes: int = 32,
        gpus_per_node: int = 4,
        source_stop_s: float | None = None,
        prefill_scale: float = 1.0,
        min_dwell_s: float = 60.0,
    ):
        self.n_nodes = int(n_nodes)
        self.gpus_per_node = int(gpus_per_node)
        self.min_dwell_s = float(min_dwell_s)
        self.backend = OnlineWorkload(
            output_dir,
            node_count=self.n_nodes,
            source_stop_s=source_stop_s,
            prefill_scale=prefill_scale,
        )
        self.now: float = 0.0
        self.last_limit_change: dict[str, float] = {}
        self._active_owners: set[str] = set()
        self._step_model_j: dict[str, float] = {label: 0.0 for label in MODEL_LABELS}

        # Track exact per-model GPU energy (active + loading) without touching protected closedloop_v2
        orig_advance_model = self.backend._advance_model

        def _tracked_advance_model(label: str, stop: float):
            t0 = self.backend.engines[label].now_s
            measured, busy, idle = orig_advance_model(label, stop)
            span = max(0.0, float(stop) - float(t0))
            step_j = 0.0
            for a in self.backend.allocations.values():
                if a.model != label:
                    continue
                if a.state == "loading":
                    step_j += len(a.gpu_ids) * self.backend.loading_w_per_gpu * span
                else:
                    step_j += float(measured[:, a.slot].sum())
            self._step_model_j[label] += step_j
            return measured, busy, idle

        self.backend._advance_model = _tracked_advance_model

        # Represent the 3 online model tiers as unified persistent `WorkloadTask(kind="online")`
        self.tasks: dict[str, WorkloadTask] = {}
        self.label_to_tid: dict[str, str] = {}
        for label, gpus in zip(MODEL_LABELS, MODEL_GPUS):
            self.backend.set_limit(label, 0.0, 128)
            tid = f"online:{label}"
            self.label_to_tid[label] = tid
            self.tasks[tid] = WorkloadTask(
                task_id=tid,
                kind="online",
                model=label,
                priority="tier0_online",
                arrival_s=0.0,
                required_nodes=0,
                required_gpus=gpus,
                status="serving",
                batch_size=128,
                target_replicas=0,
                state_entered_s=0.0,
            )

    @staticmethod
    def owner_id(replica_id: str) -> str:
        return f"online:{replica_id}"

    def _collect_released_owners(self) -> list[str]:
        """Identify any replicas released by the backend since last sync (never touches `SharedPool`)."""
        live_owners = {self.owner_id(rid) for rid in self.backend.allocations}
        released = sorted(self._active_owners - live_owners)
        if released:
            self._active_owners.difference_update(released)
        self._refresh_task_views()
        return released

    def _refresh_task_views(self) -> None:
        for label, tid in self.label_to_tid.items():
            t = self.tasks[tid]
            allocs = [a for a in self.backend.allocations.values() if a.model == label]
            t.gpu_ids = tuple(sorted(g for a in allocs for g in a.gpu_ids))
            t.target_replicas = sum(1 for a in allocs if a.state in ("ready", "loading"))
            t.batch_size = int(self.backend.engines[label].batch)

    def invalidate_cache(self, gpu_ids: tuple[int, ...]) -> None:
        if gpu_ids:
            self.backend.invalidate_cache(gpu_ids)

    def apply_set_batch(self, task_id: str, batch_size: int | None) -> bool:
        """Pure physical batch-limit update with 60 s dwell. Silently ignores invalid inputs."""
        t = self.tasks.get(task_id)
        if t is None or batch_size not in VALID_BATCHES:
            return False
        label = t.model
        cur_cap = int(self.backend.engines[label].batch)
        if int(batch_size) == cur_cap:
            return True
        if (self.now - self.last_limit_change.get(label, -1e12)) < self.min_dwell_s - EPS:
            return False
        self.backend.set_limit(label, self.now, int(batch_size))
        self.last_limit_change[label] = self.now
        t.batch_size = int(batch_size)
        t.batch_change_count += 1
        t.last_command_s = self.now
        t.state_entered_s = self.now
        return True

    def scale_down_to(self, task_id: str, target_replicas: int) -> tuple[bool, list[str]]:
        """
        Remove excess ready replicas that have satisfied `min_dwell_s`.
        Returns `(any_removed, immediate_released_owners)` (draining replicas release at `advance`).
        """
        t = self.tasks.get(task_id)
        if t is None or target_replicas < 1:
            return False, []
        label = t.model
        want = int(target_replicas)
        live = [
            a for a in self.backend.allocations.values()
            if a.model == label and a.state in ("ready", "loading")
        ]
        if len(live) <= want:
            return False, []

        removable = sorted(
            (a for a in live if a.state == "ready" and (self.now - a.load_begin_s) >= self.min_dwell_s - EPS),
            key=lambda a: a.load_begin_s,
            reverse=True,
        )
        victims = removable[: max(0, len(live) - want)]
        if not victims:
            return False, []
        for victim in victims:
            self.backend.remove_replica(label, self.now, victim.replica_id)
        immediate_released = self._collect_released_owners()
        return True, immediate_released

    def scale_up_deficit(self, task_id: str, target_replicas: int) -> int:
        """Return how many additional replicas are needed to reach `target_replicas`."""
        t = self.tasks.get(task_id)
        if t is None or target_replicas < 1:
            return 0
        label = t.model
        live_cnt = sum(
            1 for a in self.backend.allocations.values()
            if a.model == label and a.state in ("ready", "loading")
        )
        return max(0, int(target_replicas) - live_cnt)

    def add_replica_with_gpus(self, task_id: str, gpu_ids: tuple[int, ...]) -> str:
        """Register one new physical replica using GPUs pre-allocated by `UnifiedSimEnv`."""
        t = self.tasks[task_id]
        rid = self.backend.add_replica(t.model, self.now, gpu_ids)
        owner = self.owner_id(rid)
        self._active_owners.add(owner)
        self._refresh_task_views()
        return owner

    def mark_scale_command(self, task_id: str) -> None:
        t = self.tasks[task_id]
        t.last_command_s = self.now
        t.state_entered_s = self.now

    def advance(self, t_end: float) -> EnergyBill:
        """Advance all 3 online models to `t_end` and return standardized GPU-only EnergyBill (pool-free!)."""
        t_start = self.now
        dt_s = max(float(t_end) - t_start, 1e-9)
        for label in MODEL_LABELS:
            self._step_model_j[label] = 0.0

        res = self.backend.advance(float(t_end))
        self.now = float(t_end)
        released = self._collect_released_owners()

        # Populate exact real measured GPU power (W) onto each online service's TaskView
        for label, tid in self.label_to_tid.items():
            self.tasks[tid].observed_power_w = self._step_model_j[label] / dt_s

        bill = EnergyBill(kind="online", n_nodes=self.n_nodes)
        bill.gpu_only_active_j = res["measured_gpu_j"].sum(axis=0)
        bill.gpu_only_transition_j = res["parameter_coldstart_gpu_j"].sum(axis=0)
        bill.gpu_only_busy_gpu_s = res["busy_gpu_s"].sum(axis=0)
        bill.allocated_gpu_s = float(res["allocated_gpu_s"].sum())
        bill.released_owners = released
        return bill

    def observe_online_views(self) -> tuple[OnlineStatusView, ...]:
        """Return ONLY raw, strictly-causal (`arrival <= now_s`) gateway counters (no throughput priors)."""
        raw = self.backend.observe()
        return tuple(
            OnlineStatusView(
                model=v.model,
                gpus_per_replica=int(v.gpus_per_replica),
                ready=int(v.ready),
                loading=int(v.loading),
                draining=int(v.draining),
                limit=int(v.limit),
                queued=int(v.queued),
                active=int(v.active),
                oldest_wait_s=float(v.oldest_wait_s),
                arrived=int(v.arrived),
                completed=int(v.completed),
                recent_p95_ttft_s=float(v.recent_p95_ttft_s),
            )
            for v in raw
        )

    @property
    def all_complete(self) -> bool:
        return bool(self.backend.all_complete)

    def close(self) -> None:
        self.backend.close()

    def metrics(self) -> dict:
        return self.backend.metrics()
