"""
Dedicated Physics Engine 2: Elastic Offline Batch Inference (`OfflineEngine`).

Completely isolated from `SharedPool` and sibling engines:
- Accepts ONLY `WorkloadTask(kind="offline")`.
- Single-node GPU placement (1, 2, or 4 GPUs pre-allocated by `UnifiedSimEnv`).
- Dynamic `batch_size in {8, 32, 64, 128}` control:
    * Changing batch on a running job triggers 2 s `switching` at 75 W/GPU.
    * Pausing is instantaneous (0 s) and returns the owner in `immediate_released_owners`
      so `UnifiedSimEnv` frees its GPUs before any subsequent command in the same slot.
    * Resuming triggers 2 s `resuming` at 75 W/GPU.
- Automatic completion of 2 s `switching`/`resuming` updates `state_entered_s` ONLY and
  NEVER overwrites `last_command_s`, preserving exact 60 s command dwell on a 30 s grid!
- Mid-step job completions are recorded into `EnergyBill.released_owners` for `UnifiedSimEnv`'s
  `t_end` barrier release.
"""
from __future__ import annotations

import math

from .task import EnergyBill, TaskCommand, VALID_BATCHES, WorkloadTask

EPS = 1e-8


class OfflineEngine:
    def __init__(
        self,
        tasks: list[WorkloadTask],
        profiles: dict,
        *,
        n_nodes: int = 32,
        gpus_per_node: int = 4,
        switch_s: float = 2.0,
        resume_s: float = 2.0,
        transition_w_per_gpu: float = 75.0,
        min_dwell_s: float = 60.0,
    ):
        self.n_nodes = int(n_nodes)
        self.gpus_per_node = int(gpus_per_node)
        for t in tasks:
            if t.kind != "offline":
                raise ValueError(f"OfflineEngine received non-offline task: {t.task_id} ({t.kind})")
            if t.batch_size is None:
                t.batch_size = 128

        self.tasks: dict[str, WorkloadTask] = {t.task_id: t for t in tasks}
        self.profiles = profiles
        self.switch_s = float(switch_s)
        self.resume_s = float(resume_s)
        self.transition_w_per_gpu = float(transition_w_per_gpu)
        self.min_dwell_s = float(min_dwell_s)
        self.now: float = 0.0
        self._handle_boundaries()

    @staticmethod
    def owner_id(task_id: str) -> str:
        return f"offline:{task_id}"

    def _profile(self, t: WorkloadTask):
        b = t.batch_size or 128
        return self.profiles[f"offline:{t.model}:{b}"]

    def can_start(self, task_id: str, batch_size: int | None = None) -> bool:
        """Pure physical pre-check before `UnifiedSimEnv` allocates single-node GPUs."""
        t = self.tasks.get(task_id)
        if t is None or t.status not in ("queued", "paused"):
            return False
        if t.status == "paused" and (self.now - t.last_command_s) < self.min_dwell_s - EPS:
            return False
        batch = batch_size if batch_size is not None else (t.batch_size or 128)
        if batch not in VALID_BATCHES:
            return False
        return True

    def apply_command(
        self,
        cmd: TaskCommand,
        *,
        gpu_ids: tuple[int, ...] = (),
    ) -> tuple[bool, list[str]]:
        """
        Execute one command on an offline task using pre-allocated `gpu_ids` from `UnifiedSimEnv`.
        Returns `(applied, immediate_released_owners)`. Never raises on invalid/infeasible actions.
        """
        t = self.tasks.get(cmd.task_id)
        if t is None:
            return False, []
        if cmd.action == "keep":
            return True, []
        if cmd.action not in ("start", "pause", "set_batch"):
            # Physically impossible for offline (e.g. scale_replicas) -> silent no-op
            return False, []

        if cmd.action == "start":
            if not self.can_start(t.task_id, cmd.batch_size):
                return False, []
            if len(gpu_ids) != t.required_gpus:
                return False, []
            batch = cmd.batch_size if cmd.batch_size is not None else (t.batch_size or 128)
            was_paused = (t.status == "paused")
            t.batch_size = int(batch)
            t.gpu_ids = tuple(gpu_ids)
            t.last_command_s = self.now
            t.state_entered_s = self.now
            if t.first_start_s is None:
                t.first_start_s = self.now
            if was_paused:
                t.status = "resuming"
                t._transition_end_s = self.now + self.resume_s
            else:
                t.status = "running"
            return True, []

        if cmd.action == "pause":
            if t.status != "running":
                return False, []
            if (self.now - t.last_command_s) < self.min_dwell_s - EPS:
                return False, []
            t.pause_count += 1
            t.status = "paused"
            t.gpu_ids = ()
            t.observed_power_w = 0.0
            t.last_command_s = self.now
            t.state_entered_s = self.now
            # Offline pause is physically 0 s -> immediately free GPUs in UnifiedSimEnv
            return True, [self.owner_id(t.task_id)]

        # cmd.action == "set_batch"
        if t.status != "running":
            return False, []
        if cmd.batch_size not in VALID_BATCHES:
            return False, []
        if int(cmd.batch_size) == t.batch_size:
            return True, []
        if (self.now - t.last_command_s) < self.min_dwell_s - EPS:
            return False, []
        t.batch_size = int(cmd.batch_size)
        t.batch_change_count += 1
        t.status = "switching"
        t.observed_power_w = 0.0
        t.last_command_s = self.now
        t.state_entered_s = self.now
        t._transition_end_s = self.now + self.switch_s
        return True, []

    def _handle_boundaries(self, released_owners: list[str] | None = None) -> None:
        """Fire internal state transitions at `self.now` (NEVER overwrites `last_command_s`!)."""
        for t in self.tasks.values():
            if t.status == "unreleased" and t.arrival_s <= self.now + EPS:
                t.status = "queued"
                t.state_entered_s = self.now
            if t._transition_end_s is not None and t._transition_end_s <= self.now + EPS:
                t._transition_end_s = None
                t.observed_power_w = 0.0
                t.status = "running"
                t.state_entered_s = self.now
                # CRITICAL: do NOT touch `t.last_command_s`!
                # A 2 s switching/resuming completion must NOT shift the 60 s dwell grid to 90 s.
            if t.status == "running" and (t._total_work - t._work_done) <= max(EPS, self._profile(t).rate * EPS * 10.0):
                t._work_done = t._total_work
                t.status = "finished"
                t.finish_s = self.now
                t.gpu_ids = ()
                t.observed_power_w = 0.0
                t.state_entered_s = self.now
                if released_owners is not None:
                    released_owners.append(self.owner_id(t.task_id))

    def advance(self, t_end: float) -> EnergyBill:
        """Event-accurate integration of offline jobs from `self.now` to `t_end` (pool-free!)."""
        t_end = float(t_end)
        if not math.isfinite(t_end) or t_end < self.now - EPS:
            raise ValueError(f"OfflineEngine clock moved backwards: {self.now} -> {t_end}")

        bill = EnergyBill(kind="offline", n_nodes=self.n_nodes)
        self._handle_boundaries(bill.released_owners)

        while self.now < t_end - EPS:
            candidates = [t_end]
            for t in self.tasks.values():
                if t.status == "unreleased" and t.arrival_s > self.now + EPS:
                    candidates.append(t.arrival_s)
                elif t.status in ("switching", "resuming") and t._transition_end_s is not None:
                    if t._transition_end_s > self.now + EPS:
                        candidates.append(t._transition_end_s)
                elif t.status == "running":
                    prof = self._profile(t)
                    rem_s = max(0.0, (t._total_work - t._work_done) / prof.rate)
                    if rem_s > EPS:
                        candidates.append(self.now + rem_s)

            next_t = min(candidates)
            span = max(0.0, next_t - self.now)

            if span > EPS:
                for t in self.tasks.values():
                    if t.status not in ("running", "switching", "resuming"):
                        continue
                    node = t.gpu_ids[0] // self.gpus_per_node
                    n_gpus = len(t.gpu_ids)
                    bill.allocated_gpu_s += n_gpus * span
                    bill.gpu_only_busy_gpu_s[node] += n_gpus * span

                    if t.status == "running":
                        prof = self._profile(t)
                        old_tok = t._work_done
                        new_tok = min(t._total_work, old_tok + prof.rate * span)
                        c0 = old_tok / prof.rate
                        c1 = min(prof.duration_s, new_tok / prof.rate)
                        e_j = prof.energy_j(c0, c1)
                        t._work_done = new_tok
                        t.active_s += span
                        t._measured_j += e_j
                        t.observed_power_w = e_j / span
                        bill.gpu_only_active_j[node] += e_j
                    else:
                        # switching / resuming: 75 W/GPU GPU-only transition power, zero progress
                        e_j = self.transition_w_per_gpu * n_gpus * span
                        t.transition_s += span
                        t._transition_j += e_j
                        t.observed_power_w = self.transition_w_per_gpu * n_gpus
                        bill.gpu_only_transition_j[node] += e_j

            self.now = next_t
            self._handle_boundaries(bill.released_owners)

        return bill

    @property
    def all_finished(self) -> bool:
        return all(t.status == "finished" for t in self.tasks.values())
