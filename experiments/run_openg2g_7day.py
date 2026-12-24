"""
7-Day Closed-Loop Evaluation of OpenG2G (Online Feedback Optimization Batch-Size Control)
vs. Uncontrolled Baseline (`ComputeFirst`) on Pure-Physical `sim_core` (`Normal_34_auto_agg`).

Faithful implementation of OpenG2G (`arXiv:2605.05519`) / GPU-to-Grid (`arXiv:2602.05116`):
- Primal-dual Online Feedback Optimization (OFO) maintaining lower/upper voltage multipliers
  `lam_under`, `lam_over` against `[0.95, 1.05]` pu.
- Control knob: dynamic LLM inference batch sizes `b in {8, 32, 64, 128}` across BOTH
  online serving models AND offline LLM inference jobs (giving OpenG2G maximum fair scope).
- Fairness guard: online replica sizing uses nominal `b=128` throughput so the autoscaler
  does NOT panic-scale-up extra GPUs to fight OFO's deliberate batch-size power reduction,
  and an explicit TTFT/queue guard prevents catastrophic online latency blowup.
- Training jobs are admitted Compute-First (OpenG2G has no distributed training pause knob).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from closedloop_v2.online_workload import MODEL_LABELS, MODEL_IDS, MODEL_GPUS, load_model_profiles
from stage3_benchmark.engine import profile_library
from sim_core import (
    ComputeFirstBrain,
    EpisodeMeta,
    TaskCommand,
    VALID_BATCHES,
    evaluate_episode,
    format_scorecard_table,
)

OUT_DIR = Path("/Users/lipingfan/博士/算电协同/GPT/实验/阶段七_安全强化学习调度/openg2g_comparison")
ARTIFACT_DIR = Path("/Users/lipingfan/.gemini/antigravity/brain/3911011b-d6ed-48f6-996b-615fefac3ab8")


class OpenG2GOFOBrain(ComputeFirstBrain):
    """
    Faithful OpenG2G Primal-Dual Online Feedback Optimization (OFO) Batch-Size Controller
    implemented strictly as a pluggable `Brain` on pure-physical `sim_core`.
    """

    name = "OpenG2G-OFO"

    def __init__(
        self,
        *,
        v_low: float = 0.95,
        v_high: float = 1.05,
        eta_v: float = 120.0,
        lam_max: float = 3.0,
        ttft_guard_s: float = 1.2,
        min_dwell_s: float = 60.0,
    ):
        super().__init__(headroom=0.55, down_hold_s=600.0, min_dwell_s=min_dwell_s)
        self.v_low = float(v_low)
        self.v_high = float(v_high)
        self.eta_v = float(eta_v)
        self.lam_max = float(lam_max)
        self.ttft_guard_s = float(ttft_guard_s)
        self.lam_under: float = 0.0
        self.lam_over: float = 0.0

        # Load real measured H100 power-vs-batch and throughput-vs-batch tables (ML.ENERGY + GPQA)
        self.online_curve: dict[str, dict[int, tuple[float, float]]] = {}
        self.online_nom_tps: dict[str, float] = {}
        self.lam_lat: dict[str, float] = {label: 0.0 for label in MODEL_LABELS}
        self.batch_ticks_online: dict[int, int] = {b: 0 for b in VALID_BATCHES}
        self.batch_ticks_online_uv: dict[int, int] = {b: 0 for b in VALID_BATCHES}
        self.online_batch_changes: int = 0
        for label, mid, gpus in zip(MODEL_LABELS, MODEL_IDS, MODEL_GPUS):
            profs, _ = load_model_profiles(mid, gpus)
            self.online_curve[label] = {}
            for b in VALID_BATCHES:
                p = profs[b]
                w = float(p.power_w.mean())
                tps = float(p.output_tps)
                self.online_curve[label][b] = (w, tps)

        lib = profile_library()
        self.offline_curve: dict[str, dict[int, tuple[float, float]]] = {}
        for model in ("Qwen/Qwen3-8B", "Qwen/Qwen3-14B", "Qwen/Qwen3-32B"):
            self.offline_curve[model] = {}
            for b in VALID_BATCHES:
                p = lib[f"offline:{model}:{b}"]
                w = float(p.energy_j(0.0, p.duration_s) / p.duration_s)
                self.offline_curve[model][b] = (w, float(p.rate))

    def reset(self, meta: EpisodeMeta) -> None:
        super().reset(meta)
        self.lam_under = 0.0
        self.lam_over = 0.0
        self.online_nom_tps.clear()
        self.lam_lat = {label: 0.0 for label in MODEL_LABELS}
        self.batch_ticks_online = {b: 0 for b in VALID_BATCHES}
        self.batch_ticks_online_uv = {b: 0 for b in VALID_BATCHES}
        self.online_batch_changes = 0

    def _ofo_choose_batch(self, curve: dict[int, tuple[float, float]], *, lat_dual: float = 0.0, min_batch: int = 8) -> int:
        """
        Primal step of OpenG2G OFO:
          max_{b in B_feas}  (1 + lat_dual) * R(b)/R(128) - (lam_under - lam_over) * (P(b) - P(8)) / (P(128) - P(8))
        - Undervoltage (lam_under > 0): penalizes higher GPU power -> lowers batch (128 -> 64 -> 32 -> 8)
        - Overvoltage  (lam_over > 0):  rewards higher GPU power -> raises batch (-> 128)
        - Latency stress (lat_dual > 0): boosts throughput weight -> raises batch to protect TTFT SLA
        """
        p_min = curve[8][0]
        p_max = curve[128][0]
        p_span = max(p_max - p_min, 1e-6)
        r_max = max(curve[128][1], 1e-6)
        net_dual = self.lam_under - self.lam_over
        tp_weight = 1.0 + lat_dual

        best_b = 128
        best_val = -1e18
        for b in VALID_BATCHES:
            if b < min_batch:
                continue
            w, tps = curve[b]
            val = tp_weight * (tps / r_max) - net_dual * ((w - p_min) / p_span)
            if val > best_val:
                best_val = val
                best_b = b
        return best_b

    def act(self, obs) -> list[TaskCommand]:
        # 1. Dual updates from real measured feeder voltages V_min, V_max
        self.lam_under = float(np.clip(self.lam_under + self.eta_v * (self.v_low - obs.min_pu), 0.0, self.lam_max))
        self.lam_over = float(np.clip(self.lam_over + self.eta_v * (obs.max_pu - self.v_high), 0.0, self.lam_max))

        # Track actual online batch-size distribution across episode & during undervoltage
        for v in obs.online_views:
            self.batch_ticks_online[v.limit] = self.batch_ticks_online.get(v.limit, 0) + 1
            if obs.min_pu < self.v_low:
                self.batch_ticks_online_uv[v.limit] = self.batch_ticks_online_uv.get(v.limit, 0) + 1

        # 2. ComputeFirstBrain already sizes online replicas from nominal b=128 constants using ONLY raw obs!
        base_cmds = super().act(obs)

        # 3. Primal-Dual OFO batch-size modulation on ALL 3 online LLM models
        batch_cmds: list[TaskCommand] = []
        for v in obs.online_views:
            lat_err = (v.recent_p95_ttft_s - self.ttft_guard_s) + 1.5 * v.oldest_wait_s
            self.lam_lat[v.model] = float(np.clip(self.lam_lat[v.model] + 2.0 * lat_err, 0.0, 5.0))
            if v.oldest_wait_s > 0.8 or v.recent_p95_ttft_s > 1.5:
                tgt_b = 128
            else:
                tgt_b = self._ofo_choose_batch(self.online_curve[v.model], lat_dual=self.lam_lat[v.model])

            if tgt_b != v.limit:
                batch_cmds.append(TaskCommand(f"online:{v.model}", action="set_batch", batch_size=tgt_b))
                self.online_batch_changes += 1

        # 4. Also apply Primal OFO batch-size modulation to running & newly-started offline LLM jobs
        final_cmds: list[TaskCommand] = []
        for c in base_cmds:
            t_match = next((t for t in obs.tasks if t.task_id == c.task_id), None)
            if t_match is not None and t_match.kind == "offline" and c.action == "start":
                curve = self.offline_curve.get(t_match.model)
                b_start = self._ofo_choose_batch(curve) if curve is not None else 128
                final_cmds.append(TaskCommand(c.task_id, action="start", batch_size=b_start))
            else:
                final_cmds.append(c)

        for t in obs.tasks:
            if t.kind == "offline" and t.status == "running" and self._self_dwell_ok(t.task_id, obs.time_s):
                curve = self.offline_curve.get(t.model)
                if curve is None:
                    continue
                waited = obs.time_s - t.arrival_s - self._est_run_s.get(t.task_id, 0.0)
                min_b = 128 if waited >= 35.0 * 60.0 else 8
                tgt_b = self._ofo_choose_batch(curve, min_batch=min_b)
                if tgt_b != t.batch_size:
                    batch_cmds.append(TaskCommand(t.task_id, action="set_batch", batch_size=tgt_b))
                    self._last_cmd_s[t.task_id] = obs.time_s

        return final_cmds + batch_cmds


def _run_one(tag: str) -> dict:
    brain = ComputeFirstBrain() if tag == "uncontrolled" else OpenG2GOFOBrain()
    res = evaluate_episode(
        brain,
        "Normal_34_auto_agg",
        OUT_DIR / tag,
        horizon_s=None,       # Full 7 days (604,800 s)
        dt_s=30.0,
        drain_tail=True,
        save_timeseries=True,
        keep_online_raw=False,
        progress_every_h=24.0,
    )
    if isinstance(brain, OpenG2GOFOBrain):
        res["online_batch_ticks_all"] = brain.batch_ticks_online
        res["online_batch_ticks_uv"] = brain.batch_ticks_online_uv
        res["online_batch_cmd_count"] = brain.online_batch_changes
        print(
            f"  [OpenG2G-OFO Diagnostics] online_batch_cmds={brain.online_batch_changes}, "
            f"all_ticks={brain.batch_ticks_online}, uv_ticks={brain.batch_ticks_online_uv}",
            flush=True,
        )
    return res


def plot_comparison(res_unc: dict, res_ofo: dict) -> Path:
    df_unc = pd.read_parquet(OUT_DIR / "uncontrolled" / "timeseries.parquet")
    df_ofo = pd.read_parquet(OUT_DIR / "openg2g_ofo" / "timeseries.parquet")
    df_unc = df_unc[df_unc["time_s"] <= 604800.0].copy()
    df_ofo = df_ofo[df_ofo["time_s"] <= 604800.0].copy()

    t_unc = df_unc["time_s"].to_numpy() / 86400.0
    t_ofo = df_ofo["time_s"].to_numpy() / 86400.0

    # Configure clean Chinese-capable font on macOS
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(3, 1, figsize=(14, 10.5), sharex=True, dpi=180)
    c_unc = "#2563EB"   # Blue: Uncontrolled
    c_ofo = "#EA580C"   # Orange: OpenG2G OFO
    c_lim = "#DC2626"   # Red dashed: 0.95 / 1.05 safety bounds

    # Panel 1: Facility Total Power (kW)
    ax = axes[0]
    ax.plot(t_unc, df_unc["pod_kw"], color=c_unc, lw=0.85, alpha=0.82,
            label=f"无调度基线 (ComputeFirst): 均值 {res_unc['pod_mean_kw']:.2f} kW, 峰值 {res_unc['pod_peak_kw']:.1f} kW")
    ax.plot(t_ofo, df_ofo["pod_kw"], color=c_ofo, lw=0.85, alpha=0.88,
            label=f"OpenG2G (OFO 批大小调控): 均值 {res_ofo['pod_mean_kw']:.2f} kW, 峰值 {res_ofo['pod_peak_kw']:.1f} kW")
    ax.set_ylabel("机房总功率 (kW)", fontsize=11, fontweight="bold")
    ax.set_title(
        "7 天真实混合集群（在线 + 离线 + 训练）OpenDSS IEEE-34 闭环对比：无调度 vs OpenG2G (OFO)",
        fontsize=13, fontweight="bold", pad=10,
    )
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.92)

    # Panel 2: Feeder Minimum Voltage V_min (pu)
    ax = axes[1]
    ax.plot(t_unc, df_unc["min_pu"], color=c_unc, lw=0.9, alpha=0.82,
            label=f"无调度基线: U = {res_unc['under_pu_s']:.1f} pu·s, 欠压 {res_unc['undervoltage_h']:.2f} h, 最低 {res_unc['min_pu']:.4f} pu")
    ax.plot(t_ofo, df_ofo["min_pu"], color=c_ofo, lw=0.9, alpha=0.88,
            label=f"OpenG2G (OFO): U = {res_ofo['under_pu_s']:.1f} pu·s, 欠压 {res_ofo['undervoltage_h']:.2f} h, 最低 {res_ofo['min_pu']:.4f} pu")
    ax.axhline(0.95, color=c_lim, ls="--", lw=1.4, label="安全下限阈值 (0.95 pu)")
    ax.fill_between(t_unc, df_unc["min_pu"], 0.95, where=(df_unc["min_pu"] < 0.95), color=c_unc, alpha=0.10)
    ax.fill_between(t_ofo, df_ofo["min_pu"], 0.95, where=(df_ofo["min_pu"] < 0.95), color=c_ofo, alpha=0.12)
    ax.set_ylabel("馈线最低电压 V_min (pu)", fontsize=11, fontweight="bold")
    ax.set_ylim(min(0.885, min(res_unc["min_pu"], res_ofo["min_pu"]) - 0.006), 1.005)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.92)

    # Panel 3: Feeder Maximum Voltage V_max (pu)
    ax = axes[2]
    ax.plot(t_unc, df_unc["max_pu"], color=c_unc, lw=0.9, alpha=0.82,
            label=f"无调度基线: O = {res_unc['over_pu_s']:.1f} pu·s, 过压 {res_unc['overvoltage_h']:.2f} h, 最高 {res_unc['max_pu']:.4f} pu")
    ax.plot(t_ofo, df_ofo["max_pu"], color=c_ofo, lw=0.9, alpha=0.88,
            label=f"OpenG2G (OFO): O = {res_ofo['over_pu_s']:.1f} pu·s, 过压 {res_ofo['overvoltage_h']:.2f} h, 最高 {res_ofo['max_pu']:.4f} pu")
    ax.axhline(1.05, color=c_lim, ls="--", lw=1.4, label="安全上限阈值 (1.05 pu)")
    ax.set_ylabel("馈线最高电压 V_max (pu)", fontsize=11, fontweight="bold")
    ax.set_xlabel("仿真时间（天，Week_Blind_v6_Normal，30 秒步长 × 20,160 拍）", fontsize=11, fontweight="bold")
    ax.set_xlim(0.0, 7.0)
    ax.set_xticks(np.arange(0, 8, 1))
    ax.set_xticklabels([f"Day {d}" for d in range(8)])
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.92)

    fig.tight_layout()
    out_png = OUT_DIR / "openg2g_7day_normal_34auto.png"
    art_png = ARTIFACT_DIR / "openg2g_7day_normal_34auto.png"
    fig.savefig(out_png, dpi=180)
    fig.savefig(art_png, dpi=180)
    plt.close(fig)
    return art_png


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    unc_sum = OUT_DIR / "uncontrolled" / "summary.json"
    unc_ts = OUT_DIR / "uncontrolled" / "timeseries.parquet"
    if unc_sum.exists() and unc_ts.exists():
        print("[OpenG2G 7-Day Exp] Reusing completed 7-day Uncontrolled run; launching OpenG2G-OFO...", flush=True)
        res_unc = json.loads(unc_sum.read_text())
        res_ofo = _run_one("openg2g_ofo")
    else:
        print("[OpenG2G 7-Day Exp] Launching Uncontrolled vs OpenG2G-OFO in parallel on Normal_34_auto_agg...", flush=True)
        with ProcessPoolExecutor(max_workers=2) as ex:
            res_unc, res_ofo = list(ex.map(_run_one, ["uncontrolled", "openg2g_ofo"]))

    print("\n" + format_scorecard_table([res_unc, res_ofo]), flush=True)
    print(f"\n[Detail] Uncontrolled: online_p95={res_unc['online_p95_ttft_ms']:.1f}ms, within_2s={res_unc['online_within_2s']*100:.3f}%, "
          f"off_batch_ch={res_unc['offline_batch_changes']}, trans_kwh={res_unc['transition_kwh']:.2f}", flush=True)
    print(f"[Detail] OpenG2G-OFO : online_p95={res_ofo['online_p95_ttft_ms']:.1f}ms, within_2s={res_ofo['online_within_2s']*100:.3f}%, "
          f"off_batch_ch={res_ofo['offline_batch_changes']}, trans_kwh={res_ofo['transition_kwh']:.2f}", flush=True)

    # Also log online batch-limit change counts from summary/commands
    art_png = plot_comparison(res_unc, res_ofo)
    (OUT_DIR / "comparison_summary.json").write_text(
        json.dumps({"uncontrolled": res_unc, "openg2g_ofo": res_ofo}, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"\n[Done] Plot saved to {art_png} (total wall: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
