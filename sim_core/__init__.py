"""Clean pure-physical 3-engine simulation foundation, pluggable Brain API & Benchmark (`sim_core`)."""
from .task import WorkloadTask, TaskView, OnlineStatusView, TaskCommand, EnergyBill, VALID_BATCHES
from .pool import SharedPool
from .training_engine import TrainingEngine
from .offline_engine import OfflineEngine
from .online_engine import OnlineEngine
from .environment import UnifiedPowerMeter, UnifiedSimEnv, SimObservation, build_tasks_from_manifest
from .brain import Brain, EpisodeMeta, ComputeFirstBrain, GridAwareHeuristicBrain
from .benchmark import (
    ScenarioSpec,
    ContractThresholds,
    DEFAULT_CONTRACT,
    TRAIN_SCENARIOS,
    BLIND_BENCHMARK_CELLS,
    SCENARIOS_BY_KEY,
    load_scenario_manifest,
    summarize_episode,
    evaluate_episode,
    evaluate_suite,
    format_scorecard_table,
)

__all__ = [
    "WorkloadTask",
    "TaskView",
    "OnlineStatusView",
    "TaskCommand",
    "EnergyBill",
    "VALID_BATCHES",
    "SharedPool",
    "TrainingEngine",
    "OfflineEngine",
    "OnlineEngine",
    "UnifiedPowerMeter",
    "UnifiedSimEnv",
    "SimObservation",
    "build_tasks_from_manifest",
    "Brain",
    "EpisodeMeta",
    "ComputeFirstBrain",
    "GridAwareHeuristicBrain",
    "ScenarioSpec",
    "ContractThresholds",
    "DEFAULT_CONTRACT",
    "TRAIN_SCENARIOS",
    "BLIND_BENCHMARK_CELLS",
    "SCENARIOS_BY_KEY",
    "load_scenario_manifest",
    "summarize_episode",
    "evaluate_episode",
    "evaluate_suite",
    "format_scorecard_table",
]
