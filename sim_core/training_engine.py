"""
Dedicated Physics Engine 1: Distributed Training (`TrainingEngine`).

Completely isolated from `SharedPool` and sibling engines:
- Accepts ONLY `WorkloadTask(kind="training")`.
- Whole 4-GPU node gang-scheduling (`required_gpus == gpus_per_node * required_nodes`).
- Pure physical execution: illegal actions (e.g. `set_batch`, `scale_replicas`) or infeasible
  commands silently no-op and leave the task unchanged (never crash).
- 60 s checkpoint save (`saving`) and 60 s checkpoint restore (`resuming`) at 600 W/node
  during which nodes remain occupied and effective work progress is frozen.
- Mid-step releases (`saving -> paused` or `running -> finished`) are recorded into
  `EnergyBill.released_owners` for `UnifiedSimEnv`'s `t_end` barrier release.
"""
from __future__ import annotations

import math

from .task import EnergyBill, TaskCommand, WorkloadTask

EPS = 1e-8


class TrainingEngine:
    def __init__(
        self,
        tasks: list[WorkloadTask],
        profiles: dict,
        *,
        n_nodes: int = 32,
        gpus_per_node: int = 4,
        save_s: float = 60.0,
        resume_s: float = 60.0,
        transition_w_per_node: float = 600.0,
        min_dwell_s: float = 60.0,
    ):
        self.n_nodes = int(n_nodes)
        self.gpus_per_node = int(gpus_per_node)
        for t in tasks:
            if t.kind != "training":
                raise ValueError(f"TrainingEngine received non-training task: {t.task_id} ({t.kind})")
            if t.required_gpus != self.gpus_per_node * t.required_nodes:
                raise ValueError(f"Training task {t.task_id} violates whole-node rule")
            if t.batch_size is not None:
                raise ValueError(f"Training task {t.task_id} must not carry batch_size")

        self.tasks: dict[str, WorkloadTask] = {t.task_id: t for t in tasks}
        self.profiles = profiles
        self.save_s = float(save_s)
        self.resume_s = float(resume_s)
        self.transition_w_per_node = float(transition_w_per_node)
        self.min_dwell_s = float(min_dwell_s)
        self.now: float = 0.0
        self._handle_boundaries()

    @staticmethod
    def owner_id(task_id: str) -> str:
        return f"training:{task_id}"

    def can_start(self, task_id: str) -> bool:
        """Pure physical pre-check before `UnifiedSimEnv` allocates whole nodes from `SharedPool`."""
        t = self.tasks.get(task_id)
        if t is None or t.status not in ("queued", "paused"):
            return False
        if t.status == "paused" and (self.now - t.last_command_s) < self.min_dwell_s - EPS:
            return False
        return True

    def apply_command(
        self,
        cmd: TaskCommand,
        *,
        gpu_ids: tuple[int, ...] = (),
    ) -> tuple[bool, list[str]]:
        """
        Execute one command on a training task using pre-allocated `gpu_ids` from `UnifiedSimEnv`.
        Returns `(applied, immediate_released_owners)`. Never raises on invalid/infeasible actions.
        """
        t = self.tasks.get(cmd.task_id)
        if t is None:
            return False, []
        if cmd.action == "keep":
            return True, []
        if cmd.action not in ("start", "pause"):
            # Physically impossible for training (e.g. set_batch / scale_replicas) -> silent no-op
            return False, []

        if cmd.action == "start":
            if not self.can_start(t.task_id):
                return False, []
            if len(gpu_ids) != t.required_gpus:
                return False, []
            was_paused = (t.status == "paused")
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

        # cmd.action == "pause"
        if t.status != "running":
            return False, []
        if (self.now - t.last_command_s) < self.min_dwell_s - EPS:
            return False, []
        t.pause_count += 1
        t.status = "saving"
        t.observed_power_w = 0.0
        t.last_command_s = self.now
        t.state_entered_s = self.now
        t._transition_end_s = self.now + self.save_s
        # Nodes remain physically occupied during the 60 s checkpoint save!
        return True, []

    def _handle_boundaries(self, released_owners: list[str] | None = None) -> None:
        """Fire every internal state transition occurring at `self.now` (never touches `SharedPool`)."""
        for t in self.tasks.values():
            # 1. Arrival: unreleased -> queued (does NOT overwrite last_command_s!)
            if t.status == "unreleased" and t.arrival_s <= self.now + EPS:
                t.status = "queued"
                t.state_entered_s = self.now
            # 2. Checkpoint transition completion (60 s)
            if t._transition_end_s is not None and t._transition_end_s <= self.now + EPS:
                phase = t.status
                t._transition_end_s = None
                t.observed_power_w = 0.0
                t.state_entered_s = self.now
                if phase == "saving":
                    t.status = "paused"
                    t.gpu_ids = ()
                    if released_owners is not None:
                        released_owners.append(self.owner_id(t.task_id))
                elif phase == "resuming":
                    t.status = "running"
                else:
                    raise AssertionError(f"Unexpected training transition state: {phase}")
            # 3. Completion: running -> finished
            if t.status == "running" and (t._total_work - t._work_done) <= EPS:
                t._work_done = t._total_work
                t.status = "finished"
                t.finish_s = self.now
                t.gpu_ids = ()
                t.observed_power_w = 0.0
                t.state_entered_s = self.now
                if released_owners is not None:
                    released_owners.append(self.owner_id(t.task_id))

    def advance(self, t_end: float) -> EnergyBill:
        """Event-accurate integration of training tasks from `self.now` to `t_end` (pool-free!)."""
        t_end = float(t_end)
        if not math.isfinite(t_end) or t_end < self.now - EPS:
            raise ValueError(f"TrainingEngine clock moved backwards: {self.now} -> {t_end}")

        bill = EnergyBill(kind="training", n_nodes=self.n_nodes)
        self._handle_boundaries(bill.released_owners)

        while self.now < t_end - EPS:
            candidates = [t_end]
            for t in self.tasks.values():
                if t.status == "unreleased" and t.arrival_s > self.now + EPS:
                    candidates.append(t.arrival_s)
                elif t.status in ("saving", "resuming") and t._transition_end_s is not None:
                    if t._transition_end_s > self.now + EPS:
                        candidates.append(t._transition_end_s)
                elif t.status == "running":
                    rem_s = max(0.0, t._total_work - t._work_done)
                    if rem_s > EPS:
                        candidates.append(self.now + rem_s)

            next_t = min(candidates)
            span = max(0.0, next_t - self.now)

            if span > EPS:
                for t in self.tasks.values():
                    if t.status not in ("running", "saving", "resuming"):
                        continue
                    nodes = sorted({g // self.gpus_per_node for g in t.gpu_ids})
                    bill.allocated_gpu_s += len(t.gpu_ids) * span
                    for n in nodes:
                        bill.whole_node_covered_s[n] += span

                    if t.status == "running":
                        prof = self.profiles[t._profile_key]
                        old_w = t._work_done
                        new_w = min(t._total_work, old_w + span)
                        e_j = prof.energy_j(old_w, new_w)
                        t._work_done = new_w
                        t.active_s += span
                        t._measured_j += e_j
                        t.observed_power_w = e_j / span
                        per_node_j = e_j / len(nodes)
                        for n in nodes:
                            bill.whole_node_active_j[n] += per_node_j
                            bill.whole_node_active_s[n] += span
                    else:
                        # saving / resuming: 600 W/node whole-node transition power, zero progress
                        e_j = self.transition_w_per_node * len(nodes) * span
                        t.transition_s += span
                        t._transition_j += e_j
                        t.observed_power_w = self.transition_w_per_node * len(nodes)
                        per_node_j = e_j / len(nodes)
                        for n in nodes:
                            bill.whole_node_transition_j[n] += per_node_j

            self.now = next_t
            self._handle_boundaries(bill.released_owners)

        return bill

    @property
    def all_finished(self) -> bool:
        return all(t.status == "finished" for t in self.tasks.values())
