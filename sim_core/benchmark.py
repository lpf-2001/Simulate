"""
Unified Benchmark Suite, Hard-Contract Gates & Standardized Evaluator for `sim_core`.

Every pluggable `Brain` (Heuristic, SafeRL, Autoregressive RL Agent, Event-Triggered LLM Agent)
is evaluated on the EXACT SAME physical environment, frozen scenario split, tail-drain rule,
and ground-truth metrics:

1. Strict Train / Unseen Double-Blind Split:
   - `TRAIN_SCENARIOS`: 7 historical weeks (`dev`, `ood_a`, `main`) — NEVER leaks blind weeks.
   - `BLIND_BENCHMARK_CELLS`: 6 official sealed double-blind test cells identical to Stage 6/7.
2. Honest, Bug-Fixed Hard-Contract Survival Gates (`ContractThresholds`):
   - Online SLA : `P95 TTFT <= 2000 ms`, `P99 TTFT <= 2000 ms`, `within_2s >= 95%`
   - Training SLA: `weighted added delay <= 24.0 h/job`, `high-priority mean delay <= 120.0 min`
   - Offline SLA : `max added delay <= 60.0 min` (exact max across all arrived offline jobs!)
   - DR Audit    : `DR excess energy <= 0.05 kWh` (in `single` mode)
3. Rich Diagnostic & Brain-Efficiency Scorecard:
   - Grid safety (`U`, `O`, `undervoltage_h`, `overvoltage_h`, `min_pu`, `max_pu`, `dr_excess_kwh`)
   - Compute QoS & stability (`transition_kwh`, `pauses`, `batch_changes`, `mean_gpu_util`)
   - Brain runtime overhead (`choose_ms_mean`, `choose_ms_p95`, `choose_ms_max`, `active_tick_ratio`)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import time
from typing import Callable

import numpy as np
import pandas as pd

from stage3_benchmark.engine import profile_library
from stage5_rf.step2 import run as s5run
from stage6_rf_blind.blind import manifest as blind_manifest

from .brain import Brain, ComputeFirstBrain, EpisodeMeta
from .environment import UnifiedSimEnv


WEEK_S = 604800.0


@dataclass(frozen=True)
class ScenarioSpec:
    """Frozen scenario definition for reproducible training or double-blind evaluation."""

    key: str
    week: str
    net: str              # "13" | "34"
    reg: str              # "auto" | "fixed"
    mode: str             # "aggregate" | "single"
    is_blind: bool = False


# Strictly historical training / validation scenarios (NEVER includes blind weeks!)
TRAIN_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec("dev_34_auto_agg",   "dev",   "34", "auto",  "aggregate", is_blind=False),
    ScenarioSpec("dev_13_fixed_agg",  "dev",   "13", "fixed", "aggregate", is_blind=False),
    ScenarioSpec("dev_34_fixed_agg",  "dev",   "34", "fixed", "aggregate", is_blind=False),
    ScenarioSpec("dev_13_auto_sgl",   "dev",   "13", "auto",  "single",    is_blind=False),
    ScenarioSpec("ooda_13_fixed_agg", "ood_a", "13", "fixed", "aggregate", is_blind=False),
    ScenarioSpec("ooda_34_auto_agg",  "ood_a", "34", "auto",  "aggregate", is_blind=False),
    ScenarioSpec("main_34_auto_agg",  "main",  "34", "auto",  "aggregate", is_blind=False),
)

# Official 6-Cell Unseen Double-Blind Benchmark Suite (identical to Stage 6 RF-v6 & Stage 7!)
BLIND_BENCHMARK_CELLS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec("Stress_34_auto_agg",  "Week_Blind_v6_Stress", "34", "auto",  "aggregate", is_blind=True),
    ScenarioSpec("Stress_13_fixed_agg", "Week_Blind_v6_Stress", "13", "fixed", "aggregate", is_blind=True),
    ScenarioSpec("Stress_34_fixed_agg", "Week_Blind_v6_Stress", "34", "fixed", "aggregate", is_blind=True),
    ScenarioSpec("Stress_13_auto_sgl",  "Week_Blind_v6_Stress", "13", "auto",  "single",    is_blind=True),
    ScenarioSpec("Normal_34_auto_agg",  "Week_Blind_v6_Normal", "34", "auto",  "aggregate", is_blind=True),
    ScenarioSpec("AuxHigh_34_auto_agg", "Aux_High_20250721",    "34", "auto",  "aggregate", is_blind=True),
)

SCENARIOS_BY_KEY: dict[str, ScenarioSpec] = {
    s.key: s for s in (*TRAIN_SCENARIOS, *BLIND_BENCHMARK_CELLS)
}


@dataclass(frozen=True)
class ContractThresholds:
    """Official hard-contract SLA & grid-compliance thresholds."""

    online_p95_ttft_ms_max: float = 2000.0
    online_p99_ttft_ms_max: float = 2000.0
    online_within_2s_min: float = 0.95
    training_weighted_delay_h_max: float = 24.0
    training_high_mean_delay_min_max: float = 120.0
    offline_max_delay_min_max: float = 60.0
    dr_excess_kwh_max: float = 0.05


DEFAULT_CONTRACT = ContractThresholds()


def load_scenario_manifest(scenario: ScenarioSpec) -> dict:
    """Load and verify the frozen SHA-256 manifest for a historical or blind scenario."""
    if scenario.is_blind:
        return blind_manifest(scenario.week)
    return s5run.manifest(scenario.week)


def _jsonable(x):
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return None if not np.isfinite(v) else v
    return x


def summarize_episode(
    env: UnifiedSimEnv,
    *,
    brain_name: str,
    scenario: ScenarioSpec,
    horizon_s: float,
    choose_ms_list: list[float],
    active_ticks: int,
    wall_seconds: float,
    partial: bool = False,
    contract: ContractThresholds = DEFAULT_CONTRACT,
    tail_policy: str = "same",
) -> dict:
    """
    Post-execution ground-truth evaluator for `UnifiedSimEnv`.
    Computes all 21 locked-in metrics uniformly over the ENTIRE completion timeline `[0, T_complete]`
    (all jobs arrived within `[0, horizon_s)` run to 100% completion under the brain's own policy):
    - Grid safety (5): `under_pu_s`, `undervoltage_h`, `over_pu_s`, `overvoltage_h`, `dr_excess_kwh`
    - Online inference (3): `online_within_2s`, `online_p99_ttft_ms`, `online_p99_completion_s`
    - High-priority training (3): `training_high_mean_delay_min`, `training_high_p99_delay_min`, `training_high_within_2h_rate`
    - Normal-priority training (3): `training_normal_mean_delay_h`, `training_normal_p99_delay_h`, `training_normal_within_24h_rate`
    - Offline inference (3): `offline_mean_delay_min`, `offline_p99_delay_min`, `offline_within_1h_rate`
    - Stability & runtime (4): `transition_kwh`, `training_pauses`, `online_cold_starts`, `choose_ms_mean`
    """
    now = env.now
    cutoff = min(now, horizon_s)
    series = pd.DataFrame(env.history)
    hours = max(float(series["dt_s"].sum()) / 3600.0, 1e-9) if len(series) else 1e-9

    # ---- 1. Training added delays (split cleanly by high vs. normal priority, plain arithmetic means & SLA rates) ----
    tr_normal_s: list[float] = []
    tr_high_s: list[float] = []
    tr_finished = 0
    tr_delayed_over_24h = 0
    tr_normal_delayed_over_24h = 0
    tr_high_delayed_over_2h = 0
    tr_pauses = 0
    for t in env.training.tasks.values():
        if t.arrival_s > cutoff + 1e-8:
            continue
        end = t.finish_s if t.finish_s is not None else now
        delay = max(0.0, end - t.arrival_s - t._work_done)
        if t.priority == "high":
            tr_high_s.append(delay)
            if delay > contract.training_high_mean_delay_min_max * 60.0 + 1e-8:
                tr_high_delayed_over_2h += 1
        else:
            tr_normal_s.append(delay)
            if delay > contract.training_weighted_delay_h_max * 3600.0 + 1e-8:
                tr_normal_delayed_over_24h += 1
        if delay > contract.training_weighted_delay_h_max * 3600.0 + 1e-8:
            tr_delayed_over_24h += 1
        if t.finish_s is not None:
            tr_finished += 1
        tr_pauses += t.pause_count

    n_train = len(tr_normal_s) + len(tr_high_s)
    n_tr_high = len(tr_high_s)
    n_tr_normal = len(tr_normal_s)
    all_tr_s = tr_normal_s + tr_high_s
    tr_weighted_s = sum(tr_normal_s) + 2.0 * sum(tr_high_s)
    tr_weighted_h_per_job = (tr_weighted_s / 3600.0) / max(1, n_train)
    tr_mean_h = float(np.mean(all_tr_s) / 3600.0) if all_tr_s else 0.0
    tr_normal_mean_h = float(np.mean(tr_normal_s) / 3600.0) if tr_normal_s else 0.0
    tr_normal_p99_h = float(np.quantile(tr_normal_s, 0.99) / 3600.0) if tr_normal_s else 0.0
    tr_high_mean_min = float(np.mean(tr_high_s) / 60.0) if tr_high_s else 0.0
    tr_high_p99_min = float(np.quantile(tr_high_s, 0.99) / 60.0) if tr_high_s else 0.0
    tr_high_mean_h = tr_high_mean_min / 60.0
    tr_high_within_2h_rate = (n_tr_high - tr_high_delayed_over_2h) / n_tr_high if n_tr_high else 1.0
    tr_normal_within_24h_rate = (n_tr_normal - tr_normal_delayed_over_24h) / n_tr_normal if n_tr_normal else 1.0

    # ---- 2. Offline added delays (exact token-work reference at batch=128, plain arithmetic mean & <=1h SLA rate) ----
    profiles = profile_library()
    off_delays_s: list[float] = []
    off_finished = 0
    off_delayed_over_60m = 0
    off_pauses = 0
    off_batch_changes = 0
    for t in env.offline.tasks.values():
        if t.arrival_s > cutoff + 1e-8:
            continue
        ref_rate = profiles[f"offline:{t.model}:128"].rate
        end = t.finish_s if t.finish_s is not None else now
        delay = max(0.0, end - t.arrival_s - (t._work_done / ref_rate))
        off_delays_s.append(delay)
        if delay > contract.offline_max_delay_min_max * 60.0 + 1e-8:
            off_delayed_over_60m += 1
        if t.finish_s is not None:
            off_finished += 1
        off_pauses += t.pause_count
        off_batch_changes += t.batch_change_count

    n_off = len(off_delays_s)
    off_mean_min = float(np.mean(off_delays_s) / 60.0) if off_delays_s else 0.0
    off_p99_min = float(np.quantile(off_delays_s, 0.99) / 60.0) if off_delays_s else 0.0
    off_max_min = float(np.max(off_delays_s) / 60.0) if off_delays_s else 0.0
    off_within_1h_rate = (n_off - off_delayed_over_60m) / n_off if n_off else 1.0

    # ---- 3. Online per-request TTFT & End-to-End Completion Latency (exact right-censoring if partial=True) ----
    model_p95_ms: dict[str, float] = {}
    ttft_parts: list[np.ndarray] = []
    comp_parts: list[np.ndarray] = []
    for label, eng in env.online.backend.engines.items():
        d = np.asarray(eng._req.first_delay, dtype=float).copy()
        c = np.asarray(eng._req.finish_delay, dtype=float).copy()
        if partial:
            arr = np.asarray(eng._req.arrival, dtype=float)
            seen = arr <= now + 1e-8
            missing_d = (~np.isfinite(d)) & seen
            d[missing_d] = np.maximum(0.0, now - arr[missing_d])
            d = d[seen]
            missing_c = (~np.isfinite(c)) & seen
            c[missing_c] = np.maximum(0.0, now - arr[missing_c])
            c = c[seen]
        else:
            d = d[np.isfinite(d)]
            c = c[np.isfinite(c)]
        model_p95_ms[label] = float(np.quantile(d, 0.95) * 1000.0) if d.size else 0.0
        ttft_parts.append(d)
        comp_parts.append(c)

    all_ttft_s = np.concatenate(ttft_parts) if ttft_parts else np.zeros(0, dtype=float)
    all_comp_s = np.concatenate(comp_parts) if comp_parts else np.zeros(0, dtype=float)
    on_p95_ms = float(np.quantile(all_ttft_s, 0.95) * 1000.0) if all_ttft_s.size else 0.0
    on_p99_ms = float(np.quantile(all_ttft_s, 0.99) * 1000.0) if all_ttft_s.size else 0.0
    on_within_2s = float(np.mean(all_ttft_s <= 2.0)) if all_ttft_s.size else 1.0
    on_over_2s = int(np.sum(all_ttft_s > 2.0)) if all_ttft_s.size else 0
    on_p99_comp_s = float(np.quantile(all_comp_s, 0.99)) if all_comp_s.size else 0.0

    # ---- 4. Grid safety & energy metrics uniformly over the ENTIRE completion timeline [0, T_complete] ----
    under_pu_s = float((series["under"] * series["dt_s"]).sum()) if len(series) else 0.0
    over_pu_s = float((series["over"] * series["dt_s"]).sum()) if len(series) else 0.0
    voltage_pu_s = under_pu_s + over_pu_s
    uv_h = float(series.loc[series["min_pu"] < 0.95, "dt_s"].sum() / 3600.0) if len(series) else 0.0
    ov_h = float(series.loc[series["max_pu"] > 1.05, "dt_s"].sum() / 3600.0) if len(series) else 0.0
    min_pu = float(series["min_pu"].min()) if len(series) else 1.0
    max_pu = float(series["max_pu"].max()) if len(series) else 1.0
    dr_kwh = float(series["dr_excess_kwh"].sum()) if len(series) else 0.0
    n_dr = sum(1 for e in env.manifest.get("dr_events", []) if float(e["start_s"]) < now)

    pod_mean_kw = float(series["pod_kw"].mean()) if len(series) else 0.0
    pod_peak_kw = float(series["pod_kw"].max()) if len(series) else 0.0
    pod_energy_kwh = float((series["pod_kw"] * series["dt_s"]).sum() / 3600.0) if len(series) else 0.0
    trans_kwh = float(series["transition_j"].sum() / 3.6e6) if len(series) else 0.0
    mean_gpu_util = float(
        ((series["online_gpus"] + series["offline_gpus"] + series["training_gpus"]) / 128.0).mean()
    ) if len(series) else 0.0

    # Online replica churn from backend command log
    on_cold = sum(1 for c in env.online.backend.commands if c["action"] == "add" and not c.get("warm_start", False))
    on_rem = sum(1 for c in env.online.backend.commands if c["action"] == "remove")

    # ---- 5. Brain runtime efficiency ----
    cms = np.asarray(choose_ms_list, dtype=float)
    n_ticks = max(1, len(choose_ms_list))
    choose_mean = float(cms.mean()) if cms.size else 0.0
    choose_p95 = float(np.quantile(cms, 0.95)) if cms.size else 0.0
    choose_max = float(cms.max()) if cms.size else 0.0

    # ---- 6. Hard-Contract Gate Verdicts (100% honest, fixed keys!) ----
    gates = {
        "online_p95": bool(on_p95_ms <= contract.online_p95_ttft_ms_max),
        "online_p99": bool(on_p99_ms <= contract.online_p99_ttft_ms_max),
        "online_2s": bool(on_within_2s >= contract.online_within_2s_min),
        "train_weighted": bool(tr_weighted_h_per_job <= contract.training_weighted_delay_h_max),
        "train_high": bool(tr_high_mean_min <= contract.training_high_mean_delay_min_max),
        "offline_max": bool(off_max_min <= contract.offline_max_delay_min_max),
        "dr_cap": bool((dr_kwh <= contract.dr_excess_kwh_max) if scenario.mode == "single" else True),
    }
    contract_pass = all(gates.values())

    return {
        # Metadata
        "brain": brain_name,
        "scenario_key": scenario.key,
        "week": scenario.week,
        "net": scenario.net,
        "reg": scenario.reg,
        "mode": scenario.mode,
        "is_blind": scenario.is_blind,
        "horizon_s": float(horizon_s),
        "total_duration_s": float(now),
        "tail_policy": str(tail_policy),
        "background_tail": str(env.background_tail),
        "partial": bool(partial),
        # Hard-contract verdict (kept for internal training/validation compatibility)
        "contract_pass": contract_pass,
        "gates": gates,
        # Grid safety (uniformly over full completion timeline [0, T_complete])
        "under_pu_s": round(under_pu_s, 2),
        "over_pu_s": round(over_pu_s, 2),
        "voltage_pu_s": round(voltage_pu_s, 2),
        "voltage_pu_s_per_h": round(voltage_pu_s / hours, 4),
        "undervoltage_h": round(uv_h, 3),
        "overvoltage_h": round(ov_h, 3),
        "min_pu": round(min_pu, 5),
        "max_pu": round(max_pu, 5),
        "dr_excess_kwh": round(dr_kwh, 5),
        "dr_events": int(n_dr),
        "dr_kwh_per_event": round(dr_kwh / max(1, n_dr), 5),
        # Online SLA (TTFT <= 2s rate, P99 TTFT, P99 end-to-end completion latency)
        "online_requests": int(all_ttft_s.size),
        "online_over_2s_requests": int(on_over_2s),
        "online_p95_ttft_ms": round(on_p95_ms, 2),
        "online_p99_ttft_ms": round(on_p99_ms, 2),
        "online_within_2s": round(on_within_2s, 6),
        "online_p99_completion_s": round(on_p99_comp_s, 3),
        "online_model_p95_ms": {k: round(v, 2) for k, v in model_p95_ms.items()},
        # Training SLA (split by high vs. normal priority: arithmetic mean, P99 added delay, SLA attainment rate)
        "training_jobs_seen": int(n_train),
        "training_high_seen": int(n_tr_high),
        "training_normal_seen": int(n_tr_normal),
        "training_finished": int(tr_finished),
        "training_high_mean_delay_min": round(tr_high_mean_min, 2),
        "training_high_p99_delay_min": round(tr_high_p99_min, 2),
        "training_high_mean_delay_h": round(tr_high_mean_h, 4),
        "training_high_delayed_over_2h": int(tr_high_delayed_over_2h),
        "training_high_within_2h_rate": round(tr_high_within_2h_rate, 6),
        "training_normal_mean_delay_h": round(tr_normal_mean_h, 3),
        "training_normal_p99_delay_h": round(tr_normal_p99_h, 3),
        "training_normal_delayed_over_24h": int(tr_normal_delayed_over_24h),
        "training_normal_within_24h_rate": round(tr_normal_within_24h_rate, 6),
        "training_mean_delay_h": round(tr_mean_h, 3),
        "training_delayed_over_24h": int(tr_delayed_over_24h),
        "training_weighted_delay_h_per_job": round(tr_weighted_h_per_job, 3),
        # Offline SLA (arithmetic mean, P99 added delay, <= 1h SLA attainment rate)
        "offline_jobs_seen": int(n_off),
        "offline_finished": int(off_finished),
        "offline_mean_delay_min": round(off_mean_min, 2),
        "offline_p99_delay_min": round(off_p99_min, 2),
        "offline_delayed_over_60m": int(off_delayed_over_60m),
        "offline_within_1h_rate": round(off_within_1h_rate, 6),
        "offline_max_delay_min": round(off_max_min, 2),
        # Energy & Stability
        "pod_mean_kw": round(pod_mean_kw, 3),
        "pod_peak_kw": round(pod_peak_kw, 3),
        "pod_energy_kwh": round(pod_energy_kwh, 2),
        "transition_kwh": round(trans_kwh, 3),
        "training_pauses": int(tr_pauses),
        "offline_pauses": int(off_pauses),
        "offline_batch_changes": int(off_batch_changes),
        "online_cold_starts": int(on_cold),
        "online_replica_removals": int(on_rem),
        "mean_gpu_util": round(mean_gpu_util, 4),
        "peak_allocated_gpus": int(env.pool.peak_allocated),
        "all_complete": bool(env.all_complete),
        # Brain runtime efficiency
        "decisions": int(len(choose_ms_list)),
        "brain_active_tick_ratio": round(active_ticks / n_ticks, 4),
        "choose_ms_mean": round(choose_mean, 3),
        "choose_ms_p95": round(choose_p95, 3),
        "choose_ms_max": round(choose_max, 3),
        "wall_seconds": round(float(wall_seconds), 2),
    }


def evaluate_episode(
    brain: Brain,
    scenario: ScenarioSpec | str,
    out_dir: Path | str,
    *,
    horizon_s: float | None = None,
    dt_s: float = 30.0,
    drain_tail: bool = True,
    tail_policy: str = "same",
    background_tail: str = "wrap",
    drain_brain: Brain | None = None,
    save_timeseries: bool = True,
    keep_online_raw: bool = False,
    contract: ContractThresholds = DEFAULT_CONTRACT,
    progress_every_h: float | None = None,
) -> dict:
    """
    Run ONE complete closed-loop benchmark episode for ANY pluggable `Brain` on `UnifiedSimEnv`.

    - During `[0, horizon_s)`: calls `brain.act(obs)` and `brain.on_step_end(next_obs, row)`.
    - If `drain_tail=True`:
      - `tail_policy="same"` (default): the SAME `brain` keeps scheduling under its own policy
        after `horizon_s` with cyclic diurnal grid background (`background_tail="wrap"`, Day 7
        23:00 -> Day 1 00:00) until every job & request arrived within `[0, horizon_s)` finishes
        (up to a 7-day safety cap).
      - `tail_policy="compute_first"` (or explicit `drain_brain`): uses that drain brain instead.
    - Automatically cleans up multi-GB raw `.npy` request journals unless `keep_online_raw=True`.
    """
    if tail_policy not in ("same", "compute_first"):
        raise ValueError(f"Unsupported tail_policy={tail_policy!r}; expected 'same' or 'compute_first'")
    spec = SCENARIOS_BY_KEY[scenario] if isinstance(scenario, str) else scenario
    manifest = load_scenario_manifest(spec)
    full_horizon = float(manifest["spec"]["horizon_s"])
    horizon = float(horizon_s if horizon_s is not None else full_horizon)
    out = Path(out_dir)
    source_stop_s = None
    if horizon < full_horizon - 1e-6:
        source_stop_s = horizon
        manifest = dict(manifest)
        manifest["jobs"] = [j for j in manifest.get("jobs", []) if float(j["arrival_s"]) < horizon - 1e-8]

    env = UnifiedSimEnv(
        manifest,
        out,
        net=spec.net,
        reg=spec.reg,
        mode=spec.mode,
        source_stop_s=source_stop_s,
        background_tail=background_tail,
    )
    meta = EpisodeMeta(
        scenario_key=spec.key,
        horizon_s=horizon,
        dt_s=float(dt_s),
        n_nodes=env.pool.n_nodes,
        gpus_per_node=env.pool.gpus_per_node,
    )
    brain.reset(meta)
    effective_tail_policy = tail_policy
    if drain_brain is not None:
        drain = drain_brain
        drain.reset(meta)
        effective_tail_policy = f"custom:{drain_brain.name}"
    elif tail_policy == "same":
        drain = brain
    else:
        drain = ComputeFirstBrain()
        drain.reset(meta)

    choose_ms: list[float] = []
    active_ticks = 0
    t_wall0 = time.monotonic()

    try:
        obs = env.observe()
        while True:
            in_horizon = env.now < horizon - 1e-8
            active = brain if in_horizon else drain

            t0 = time.perf_counter()
            cmds = list(active.act(obs))
            t1 = time.perf_counter()

            if active is brain:
                choose_ms.append((t1 - t0) * 1e3)
                if any(c.action != "keep" for c in cmds):
                    active_ticks += 1

            row = env.step(cmds, dt_s=dt_s)
            next_obs = env.observe()
            if in_horizon or active is brain:
                brain.on_step_end(next_obs, row)
            obs = next_obs

            if progress_every_h and int(round(env.now)) % int(round(progress_every_h * 3600)) == 0:
                print(
                    f"  [{brain.name} | {spec.key}] h={env.now/3600:.0f}/{horizon/3600:.0f} "
                    f"P={row['pod_kw']:.1f}kW Vmin={row['min_pu']:.4f} free={len(obs.free_gpu_ids)} "
                    f"wall={time.monotonic()-t_wall0:.1f}s",
                    flush=True,
                )

            if not drain_tail and env.now >= horizon - 1e-8:
                break
            if drain_tail and env.now >= horizon - 1e-8 and env.all_complete:
                break
            if env.now > horizon + 7.0 * 86400.0:
                raise RuntimeError(f"Episode tail did not clear within 7 extra days for {brain.name} on {spec.key}")

        summary = summarize_episode(
            env,
            brain_name=brain.name,
            scenario=spec,
            horizon_s=horizon,
            choose_ms_list=choose_ms,
            active_ticks=active_ticks,
            wall_seconds=time.monotonic() - t_wall0,
            partial=not drain_tail,
            contract=contract,
            tail_policy=effective_tail_policy,
        )

        if save_timeseries:
            pd.DataFrame(env.history).to_parquet(out / "timeseries.parquet", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=_jsonable) + "\n")
        return summary
    finally:
        env.close()
        if not keep_online_raw:
            online_dir = out / "online"
            if online_dir.exists():
                for npy in online_dir.glob("*_requests.npy"):
                    npy.unlink(missing_ok=True)
        del env
        gc.collect()


def _eval_worker(payload: tuple) -> dict:
    brain_factory, spec, out_dir, kwargs = payload
    brain = brain_factory()
    return evaluate_episode(brain, spec, out_dir, **kwargs)


def evaluate_suite(
    brain_factory: Callable[[], Brain],
    scenarios: tuple[ScenarioSpec, ...] = BLIND_BENCHMARK_CELLS,
    out_root: Path | str = ".",
    *,
    workers: int = 1,
    **episode_kwargs,
) -> dict:
    """Evaluate a pluggable `Brain` across a multi-cell scenario suite and write `suite_summary.json`."""
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    payloads = [
        (brain_factory, spec, str(root / spec.key), episode_kwargs)
        for spec in scenarios
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(payloads))) as ex:
            rows = list(ex.map(_eval_worker, payloads))
    else:
        rows = [_eval_worker(p) for p in payloads]

    passed = sum(1 for r in rows if r["contract_pass"])
    agg_rows = [r for r in rows if r["mode"] == "aggregate"]
    report = {
        "brain": rows[0]["brain"] if rows else "unknown",
        "passed": passed,
        "total": len(rows),
        "aggregate_mean_under_pu_s": round(float(np.mean([r["under_pu_s"] for r in agg_rows])), 2) if agg_rows else 0.0,
        "aggregate_mean_uv_h": round(float(np.mean([r["undervoltage_h"] for r in agg_rows])), 3) if agg_rows else 0.0,
        "mean_choose_ms": round(float(np.mean([r["choose_ms_mean"] for r in rows])), 3) if rows else 0.0,
        "cells": {r["scenario_key"]: r for r in rows},
    }
    (root / "suite_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=_jsonable) + "\n")
    return report


def format_scorecard_table(summaries: list[dict]) -> str:
    """Format a compact side-by-side leaderboard table of the 16 locked-in metrics."""
    header = (
        f"{'Brain':15s} | "
        f"{'U(pu*s)':7s} | {'UV(h)':5s} | {'O(pu*s)':7s} | {'OV(h)':5s} | {'DR(kWh)':7s} | "
        f"{'On<=2s':7s} | {'TrHi(m)':7s} | {'Hi<=2h':6s} | {'TrNo(h)':7s} | {'No<=24h':7s} | "
        f"{'Off(m)':6s} | {'Off<=1h':7s} | {'TrkWh':5s} | {'trP':3s} | {'onCS':4s} | {'ms':5s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for s in summaries:
        lines.append(
            f"{s['brain']:15s} | "
            f"{s['under_pu_s']:7.1f} | {s['undervoltage_h']:5.2f} | "
            f"{s['over_pu_s']:7.1f} | {s['overvoltage_h']:5.2f} | "
            f"{s['dr_excess_kwh']:7.3f} | "
            f"{s['online_within_2s']*100:6.3f}% | "
            f"{s['training_high_mean_delay_min']:7.2f} | {s['training_high_within_2h_rate']*100:5.1f}% | "
            f"{s['training_normal_mean_delay_h']:7.2f} | {s['training_normal_within_24h_rate']*100:6.1f}% | "
            f"{s['offline_mean_delay_min']:6.2f} | {s['offline_within_1h_rate']*100:6.1f}% | "
            f"{s['transition_kwh']:5.1f} | {s['training_pauses']:3d} | "
            f"{s['online_cold_starts']:4d} | {s['choose_ms_mean']:5.2f}"
        )
    return "\n".join(lines)
