"""Layer-5 Plug-in Brain: Grid-Blind HetMCKP-SafeRL (Plan-A Dual Online Heads + IFT)."""
from .mckp_layer import het_mckp_solve, verify_het_mckp_ift
from .model import (
    MAX_TASKS,
    N_ONLINE,
    N_MODES,
    N_BATCHES,
    HIST_LEN,
    D_GLOB,
    D_TASK,
    N_COSTS,
    COST_NAMES,
    PowerNet,
    HetMCKPActor,
    TwinSafeCritics,
)
from .het_mckp_brain import (
    HetMCKPSafeRLBrain,
    compute_pure_physical_reward_and_costs,
    encode_raw_observation,
)

__all__ = [
    "het_mckp_solve",
    "verify_het_mckp_ift",
    "MAX_TASKS",
    "N_ONLINE",
    "N_MODES",
    "N_BATCHES",
    "HIST_LEN",
    "D_GLOB",
    "D_TASK",
    "N_COSTS",
    "COST_NAMES",
    "PowerNet",
    "HetMCKPActor",
    "TwinSafeCritics",
    "HetMCKPSafeRLBrain",
    "compute_pure_physical_reward_and_costs",
    "encode_raw_observation",
]
