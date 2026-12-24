"""
Shared 128-GPU (32-Node x 4-GPU) Physical Resource Pool.

Owned EXCLUSIVELY by `UnifiedSimEnv` (Layer 4); none of the 3 workload engines holds a reference.
Enforces strict physical exclusivity across Online, Offline, and Training workloads:
- Training jobs MUST occupy whole 4-GPU nodes.
- Online replicas & offline jobs MUST fit inside a single physical node (Best-Fit packing
  to preserve whole 4-GPU nodes for multi-node training).
"""
from __future__ import annotations

from collections import Counter


class SharedPool:
    def __init__(self, n_nodes: int = 32, gpus_per_node: int = 4):
        self.n_nodes = int(n_nodes)
        self.gpus_per_node = int(gpus_per_node)
        self.total_gpus = self.n_nodes * self.gpus_per_node
        self.allocations: dict[str, tuple[int, ...]] = {}
        self.used: set[int] = set()
        self.peak_allocated: int = 0

    def free_gpus_by_node(self) -> list[list[int]]:
        return [
            [g for g in range(n * self.gpus_per_node, (n + 1) * self.gpus_per_node) if g not in self.used]
            for n in range(self.n_nodes)
        ]

    @property
    def free_gpu_ids(self) -> tuple[int, ...]:
        return tuple(g for g in range(self.total_gpus) if g not in self.used)

    @property
    def free_whole_node_ids(self) -> tuple[int, ...]:
        per_node = self.free_gpus_by_node()
        return tuple(n for n, gpus in enumerate(per_node) if len(gpus) == self.gpus_per_node)

    def alloc_whole_nodes(self, owner: str, n_need: int) -> tuple[int, ...] | None:
        """Allocate `n_need` completely empty 4-GPU nodes for a gang-scheduled training job."""
        if owner in self.allocations:
            return None
        per_node = self.free_gpus_by_node()
        whole = [gpus for gpus in per_node if len(gpus) == self.gpus_per_node]
        if len(whole) < n_need:
            return None
        picked = tuple(g for gpus in whole[:n_need] for g in gpus)
        self.register_allocated(owner, picked)
        return picked

    def alloc_single_node(self, owner: str, g_need: int) -> tuple[int, ...] | None:
        """Allocate `g_need` GPUs on ONE physical node via Best-Fit (preserves empty whole nodes)."""
        if owner in self.allocations:
            return None
        if not (1 <= g_need <= self.gpus_per_node):
            return None
        per_node = self.free_gpus_by_node()
        cands = [gpus for gpus in per_node if len(gpus) >= g_need]
        if not cands:
            return None
        best = min(cands, key=len)
        picked = tuple(best[:g_need])
        self.register_allocated(owner, picked)
        return picked

    def register_allocated(self, owner: str, gpu_ids: tuple[int, ...]) -> None:
        """Register an exclusive GPU allocation for `owner` with collision assertion."""
        if owner in self.allocations:
            raise AssertionError(f"Duplicate owner registration in SharedPool: {owner}")
        if any(g in self.used for g in gpu_ids):
            raise AssertionError(f"Physical GPU collision detected for {owner}: {gpu_ids}")
        self.allocations[owner] = tuple(gpu_ids)
        self.used.update(gpu_ids)
        self.peak_allocated = max(self.peak_allocated, len(self.used))

    def release(self, owner: str) -> tuple[int, ...]:
        gpus = self.allocations.pop(owner, ())
        for g in gpus:
            self.used.discard(g)
        return gpus

    def verify_integrity(self) -> None:
        """Hard physical invariant check: zero overlap, exact membership."""
        flat = [g for gpus in self.allocations.values() for g in gpus]
        if len(flat) != len(set(flat)):
            dups = [g for g, c in Counter(flat).items() if c > 1]
            raise AssertionError(f"Overlapping GPU allocations detected: {dups}")
        if set(flat) != self.used:
            raise AssertionError("SharedPool.used drifted from allocations")
