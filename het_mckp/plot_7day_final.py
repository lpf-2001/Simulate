"""
Publication-grade 2x3 7-day comparison figure on unseen `Week_Blind_v6_Normal` (IEEE 34-auto):
  - Columns: ComputeFirst (无调度) | OpenG2G-OFO | HetMCKP-SafeRL (我们的方法)
  - Row 0  : Facility Power P_pod (kW)
  - Row 1  : Combined Feeder Voltage Envelope [V_min, V_max] (pu) against [0.95, 1.05] pu safe band
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "experiments" / "results"
ARTIFACT_PNG = REPO_ROOT / "docs" / "figures" / "het_mckp_7day_normal_34auto.png"


def main() -> None:
    summaries = json.loads((EVAL_DIR / "summary_3way.json").read_text())
    du = pd.read_parquet(EVAL_DIR / "ComputeFirst" / "timeseries.parquet")
    do = pd.read_parquet(EVAL_DIR / "OpenG2G-OFO" / "timeseries.parquet")
    dr = pd.read_parquet(EVAL_DIR / "HetMCKP-SafeRL" / "timeseries.parquet")
    max_day = max(
        float(du["time_s"].max()),
        float(do["time_s"].max()),
        float(dr["time_s"].max()),
    ) / 86400.0

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 2 rows (Power | Combined V_min & V_max) x 3 columns, shared Y axes across columns
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 8.4), sharex="col", sharey="row", dpi=200)

    cols = [
        (0, du, summaries["ComputeFirst"],   "#2563EB", "#93C5FD", "ComputeFirst（无调度基线）"),
        (1, do, summaries["OpenG2G-OFO"],    "#EA580C", "#FDBA74", "OpenG2G-OFO（批大小调控）"),
        (2, dr, summaries["HetMCKP-SafeRL"], "#059669", "#6EE7B7", "HetMCKP-SafeRL（我们的方法）"),
    ]
    c_lim = "#DC2626"
    c_safe = "#DCFCE7"

    for ci, df, res, col_dark, col_light, title in cols:
        t = df["time_s"].to_numpy(dtype=float) / 86400.0
        pod_kw = df["pod_kw"].to_numpy(dtype=float)
        vmin = df["min_pu"].to_numpy(dtype=float)
        vmax = df["max_pu"].to_numpy(dtype=float)

        # ---- Row 0: Facility Power P_pod (kW) ----
        ax0 = axes[0, ci]
        ax0.plot(t, pod_kw, color=col_dark, lw=0.85)
        ax0.fill_between(t, 0.0, pod_kw, color=col_light, alpha=0.22)
        ax0.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax0.set_ylim(10.0, 110.0)
        ax0.grid(True, ls=":", alpha=0.5)
        ax0.text(
            0.018, 0.94,
            f"训练暂停 {res['training_pauses']} 次 ｜ 切换损耗 {res['transition_kwh']:.1f} kWh",
            transform=ax0.transAxes, ha="left", va="top", fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#CBD5E1", alpha=0.93),
        )
        if ci == 0:
            ax0.set_ylabel("机房总功率 $P_{\\mathrm{pod}}$ (kW)", fontsize=11.5, fontweight="bold")

        # ---- Row 1: Combined Voltage Envelope [V_min, V_max] vs [0.95, 1.05] pu ----
        ax1 = axes[1, ci]
        # Safe voltage corridor [0.95, 1.05] pu
        ax1.axhspan(0.95, 1.05, color=c_safe, alpha=0.42, zorder=0, label="安全带 [0.95, 1.05] pu")
        ax1.axhline(1.05, color=c_lim, ls="--", lw=1.25, zorder=2, label="越限红线 0.95 / 1.05 pu")
        ax1.axhline(0.95, color=c_lim, ls="--", lw=1.25, zorder=2)

        # Envelope shading between V_min and V_max
        ax1.fill_between(t, vmin, vmax, color=col_light, alpha=0.25, zorder=1)
        ax1.plot(t, vmax, color=col_dark, lw=0.80, ls="-", alpha=0.72, zorder=3, label="最高电压 $V_{\\max}$")
        ax1.plot(t, vmin, color=col_dark, lw=1.10, ls="-", zorder=4, label="最低电压 $V_{\\min}$")

        # Highlight violations in crimson red (both undervoltage < 0.95 and overvoltage > 1.05)
        ax1.fill_between(t, vmin, 0.95, where=(vmin < 0.95), color=c_lim, alpha=0.34, zorder=5, label="越限红区")
        ax1.fill_between(t, 1.05, vmax, where=(vmax > 1.05), color=c_lim, alpha=0.34, zorder=5)

        ax1.text(
            0.50, 0.04,
            f"欠压 U = {res['under_pu_s']:.1f} pu·s（{res['undervoltage_h']:.2f} h）｜ 过压 O = {res['over_pu_s']:.1f} pu·s（{res['overvoltage_h']:.2f} h）",
            transform=ax1.transAxes, ha="center", va="bottom", fontsize=9.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#CBD5E1", alpha=0.94),
        )
        ax1.set_ylim(0.878, 1.076)
        ax1.set_xlim(0.0, max_day)
        ax1.set_xticks(np.arange(0, 8, 1))
        ax1.set_xticklabels([f"Day {d}" for d in range(8)], fontsize=10)
        ax1.set_xlabel("仿真时间（Week_Blind_v6_Normal，IEEE 34-auto）", fontsize=10.5)
        ax1.grid(True, ls=":", alpha=0.5)
        if ci == 0:
            ax1.set_ylabel("馈线电压上下界 $V_{\\min},\\, V_{\\max}$ (pu)", fontsize=11.5, fontweight="bold")
            ax1.legend(loc="center", bbox_to_anchor=(0.50, 0.585), ncol=2, fontsize=8.4, framealpha=0.94, edgecolor="#CBD5E1")

    fig.suptitle(
        "7 天未见盲测周（Week_Blind_v6_Normal · IEEE 34-auto）功率与馈线电压区间三方对比",
        fontsize=14.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_local = EVAL_DIR / "het_mckp_7day_normal_34auto.png"
    fig.savefig(out_local, dpi=200)
    fig.savefig(ARTIFACT_PNG, dpi=200)
    plt.close(fig)
    print(f"Saved merged-voltage 2x3 figure to:\n  {out_local}\n  {ARTIFACT_PNG}")


if __name__ == "__main__":
    main()
