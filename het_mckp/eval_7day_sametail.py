"""
Zero-Shot Full-Timeline Blind Evaluation (`Week_Blind_v6_Normal`, IEEE 34-auto) for all 3 pluggable brains
(`ComputeFirst`, `OpenG2G-OFO`, `HetMCKP-SafeRL`) under the finalized 21-metric full-timeline protocol.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
import torch

CODE_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
try:
    import opendssdirect  # noqa: F401
except ModuleNotFoundError:
    for sp in sorted((ROOT_DIR / ".venv" / "lib").glob("python*/site-packages")):
        if str(sp) not in sys.path:
            sys.path.append(str(sp))

from sim_core import (
    ComputeFirstBrain,
    evaluate_episode,
    format_scorecard_table,
)
from het_mckp.model import HetMCKPActor, PowerNet
from het_mckp.het_mckp_brain import HetMCKPSafeRLBrain

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = REPO_ROOT / "checkpoints" / "het_mckp_best.pt"
OUT_ROOT = REPO_ROOT / "experiments" / "results"


def _worker(payload: dict) -> dict:
    torch.set_num_threads(1)
    kind = payload["kind"]
    out_dir = Path(payload["out_dir"])
    if kind == "ComputeFirst":
        br = ComputeFirstBrain()
    elif kind == "OpenG2G-OFO":
        from experiments.run_openg2g_7day import OpenG2GOFOBrain
        br = OpenG2GOFOBrain()
    else:
        ckpt = torch.load(payload["ckpt_path"], map_location="cpu")
        ac = HetMCKPActor(d_model=128)
        ac.load_state_dict(ckpt["actor"])
        ac.eval()
        pn = PowerNet()
        pn.load_state_dict(ckpt["power_net"])
        pn.eval()
        br = HetMCKPSafeRLBrain(
            ac, pn, device="cpu", tau=ckpt.get("tau_mckp", 0.18), explore_std=0.0, name="HetMCKP-SafeRL"
        )
    res = evaluate_episode(
        br,
        "Normal_34_auto_agg",
        out_dir,
        horizon_s=None,
        dt_s=30.0,
        drain_tail=True,
        tail_policy="same",
        background_tail="wrap",
        save_timeseries=True,
        keep_online_raw=False,
        progress_every_h=48.0,
    )
    if isinstance(br, HetMCKPSafeRLBrain):
        res["online_batch_counts"] = br.online_batch_counts
    return res


def main() -> None:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    payloads = [
        {"kind": kind, "out_dir": str(OUT_ROOT / kind), "ckpt_path": str(CKPT_PATH)}
        for kind in ("ComputeFirst", "OpenG2G-OFO", "HetMCKP-SafeRL")
    ]
    results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for res in ex.map(_worker, payloads):
            results[res["brain"]] = res

    ordered = [results["ComputeFirst"], results["OpenG2G-OFO"], results["HetMCKP-SafeRL"]]
    (OUT_ROOT / "summary_3way.json").write_text(
        json.dumps({r["brain"]: r for r in ordered}, indent=2, ensure_ascii=False) + "\n"
    )
    print("\n=== FULL-TIMELINE 3-WAY BLIND SCORECARD (21 locked-in metrics, IEEE 34-auto) ===")
    print(format_scorecard_table(ordered))
    print("\n--- Exact 21 Locked-In Metrics ---")
    for r in ordered:
        print(
            f"[{r['brain']:15s}] "
            f"U={r['under_pu_s']:.1f} UV={r['undervoltage_h']:.2f}h O={r['over_pu_s']:.1f} OV={r['overvoltage_h']:.2f}h DR={r['dr_excess_kwh']:.4f}kWh | "
            f"On<=2s={r['online_within_2s']*100:.3f}% P99_TTFT={r['online_p99_ttft_ms']:.1f}ms P99_E2E={r['online_p99_completion_s']:.2f}s | "
            f"TrHi={r['training_high_mean_delay_min']:.2f}m P99={r['training_high_p99_delay_min']:.2f}m (<=2h: {r['training_high_within_2h_rate']*100:.1f}%) "
            f"TrNo={r['training_normal_mean_delay_h']:.2f}h P99={r['training_normal_p99_delay_h']:.2f}h (<=24h: {r['training_normal_within_24h_rate']*100:.1f}%) | "
            f"Off={r['offline_mean_delay_min']:.2f}m P99={r['offline_p99_delay_min']:.2f}m (<=1h: {r['offline_within_1h_rate']*100:.1f}%) | "
            f"trans={r['transition_kwh']:.1f}kWh trP={r['training_pauses']} onCS={r['online_cold_starts']} ms={r['choose_ms_mean']:.2f}"
        )
    print(f"\nDone in {(time.time() - t0)/60:.2f} min -> {OUT_ROOT / 'summary_3way.json'}")


if __name__ == "__main__":
    main()
