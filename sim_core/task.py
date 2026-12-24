"""
Unified Task Data Model, Ultra-Pure Raw Public Views, Unified Commands & Energy Bills.

Design:
- ONE unified `WorkloadTask` class with explicit `kind in {"online", "offline", "training"}`.
- `TaskView` and `OnlineStatusView` expose ONLY raw, instantaneous, strictly-causal physical
  cluster & gateway telemetry (ZERO derived timers like `dwell_s` / `state_age_s`, ZERO
  pre-profiled power/runtime lookup priors, ZERO future request peeking, ZERO rule hints).
- All algorithms (Heuristic, OpenG2G, RL, Agent) receive the EXACT SAME raw observation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
import numpy as np

TaskKind = Literal["online", "offline", "training"]
CommandAction = Literal["keep", "start", "pause", "set_batch", "scale_replicas"]

VALID_BATCHES = (8, 32, 64, 128)


@dataclass
class WorkloadTask:
    """Unified simulator-side task object for online, offline, and training workloads."""

    # ---- Public metadata (visible once arrived) ----
    task_id: str
    kind: TaskKind                      # "online" | "offline" | "training"
    model: str
    priority: str = "normal"            # "normal" | "high" | "tier0_online"
    arrival_s: float = 0.0
    required_nodes: int = 0             # Whole 4-GPU nodes (training only)
    required_gpus: int = 1              # GPUs per job (or per replica for online)

    # ---- Dynamic lifecycle state (mutated ONLY by its dedicated engine!) ----
    status: str = "unreleased"          # unreleased/queued/running/saving/paused/resuming/switching/finished/serving
    gpu_ids: tuple[int, ...] = ()
    batch_size: int | None = None       # Valid ONLY for offline & online (None for training!)
    target_replicas: int = 0            # Valid ONLY for online

    # ---- Internal simulator physics & post-hoc audit counters (NOT exposed to brains!) ----
    first_start_s: float | None = None
    finish_s: float | None = None
    last_command_s: float = -1e12       # Internal physical dwell guard (NOT exposed in TaskView!)
    state_entered_s: float = 0.0
    active_s: float = 0.0
    transition_s: float = 0.0
    observed_power_w: float = 0.0
    pause_count: int = 0
    batch_change_count: int = 0

    # ---- Hidden simulator ground truth (NEVER exposed to TaskView!) ----
    _total_work: float = 0.0            # seconds (training) or output tokens (offline)
    _work_done: float = 0.0
    _transition_end_s: float | None = None
    _profile_key: str = ""
    _measured_j: float = 0.0
    _transition_j: float = 0.0
    _extra: dict[str, Any] = field(default_factory=dict)

    def to_public_view(self) -> "TaskView":
        """Export ultra-pure raw physical snapshot (zero priors, zero derived timers, zero future truth)."""
        return TaskView(
            task_id=self.task_id,
            kind=self.kind,
            model=self.model,
            priority=self.priority,
            arrival_s=self.arrival_s,
            required_nodes=self.required_nodes,
            required_gpus=self.required_gpus,
            status=self.status,
            gpu_ids=self.gpu_ids,
            batch_size=self.batch_size,
            target_replicas=self.target_replicas,
        )


@dataclass(frozen=True)
class TaskView:
    """Ultra-pure raw physical task snapshot exposed identically to every pluggable brain."""

    task_id: str
    kind: TaskKind
    model: str
    priority: str
    arrival_s: float
    required_nodes: int
    required_gpus: int
    status: str
    gpu_ids: tuple[int, ...]
    batch_size: int | None
    target_replicas: int


@dataclass(frozen=True)
class OnlineStatusView:
    """
    Strictly-causal raw online serving gateway telemetry (ONLY requests with arrival <= now_s!).
    Zero pre-profiled throughput/token priors and zero future peeking.
    """

    model: str
    gpus_per_replica: int
    ready: int
    loading: int
    draining: int
    limit: int
    queued: int
    active: int
    oldest_wait_s: float
    arrived: int
    completed: int
    recent_p95_ttft_s: float


@dataclass(frozen=True)
class TaskCommand:
    """Unified brain command executed strictly in list order by `UnifiedSimEnv`."""

    task_id: str
    action: CommandAction = "keep"
    batch_size: int | None = None
    target_replicas: int | None = None


@dataclass
class EnergyBill:
    """
    Standardized per-node energy, hardware-coverage & deferred-release bill returned by each
    isolated engine after advancing `[t_start, t_end]`.
    """

    kind: TaskKind
    n_nodes: int = 32
    whole_node_active_j: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=float))
    whole_node_transition_j: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=float))
    whole_node_covered_s: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=float))
    whole_node_active_s: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=float))

    gpu_only_active_j: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=float))
    gpu_only_transition_j: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=float))
    gpu_only_busy_gpu_s: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=float))
    allocated_gpu_s: float = 0.0
    released_owners: list[str] = field(default_factory=list)
