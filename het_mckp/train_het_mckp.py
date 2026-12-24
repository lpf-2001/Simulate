"""
Offline-to-Online SafeRL Trainer & Zero-Shot 7-Day Evaluator for `HetMCKP-SafeRL`.

Strict Scientific Discipline:
1. ZERO mutation of protected directories (`closedloop_v2`, `stage3..stage6`, `GPT/.venv`).
2. Strictly historical training scenarios ONLY (`dev`, `ood_a`) — NEVER sees `Week_Blind_v6_*`
   or `Aux_High_*` during warmstart, RL training, or checkpoint selection!
3. Ultra-pure raw `SimObservation` ONLY (zero `mode`, zero Jacobian, zero priors, zero dwell hints,
   zero `rejected_cmds`).
4. Verifies exact analytical IFT gradients through Het-MCKP before training.
5. Evaluates frozen checkpoint zero-shot on full 7-day `Week_Blind_v6_Normal` (IEEE 34-auto)
   with full FIFO tail drain and explicit overdue / unfinished-at-horizon task auditing,
   then generates a publication-grade 7-day comparison plot (`ComputeFirst` vs `OpenG2G-OFO` vs `HetMCKP-SafeRL`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path
import shutil
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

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
    GridAwareHeuristicBrain,
    SCENARIOS_BY_KEY,
    evaluate_episode,
    format_scorecard_table,
)
from het_mckp import (
    COST_NAMES,
    D_GLOB,
    D_TASK,
    MAX_TASKS,
    N_BATCHES,
    N_COSTS,
    N_MODES,
    N_ONLINE,
    HetMCKPActor,
    HetMCKPSafeRLBrain,
    PowerNet,
    TwinSafeCritics,
    verify_het_mckp_ift,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "outputs" / "het_mckp"
FIG_DIR = REPO_ROOT / "docs" / "figures"

# Strictly historical scenarios ONLY (zero blind-week leakage! Covers 34-auto, 13-fixed, AND single-mode DR!)
HIST_TRAIN_SPECS = [
    ("dev_34_auto_agg", 48 * 3600.0),
    ("ooda_34_auto_agg", 48 * 3600.0),
    ("main_34_auto_agg", 48 * 3600.0),
    ("dev_13_auto_sgl", 48 * 3600.0),
]
HIST_VAL_SPECS = [
    ("dev_34_auto_agg", 48 * 3600.0),
    ("ooda_34_auto_agg", 48 * 3600.0),
    ("dev_13_auto_sgl", 48 * 3600.0),
]

# Per-step physical cost budget targets d_j for auto-tuned Lagrangian multipliers [grid, online, train, offline, churn]
COST_LIMITS = np.array([0.020, 0.015, 0.045, 0.010, 0.040], dtype=np.float32)


class HetReplayBuffer:
    """Compact NumPy ring buffer for variable-task HetMCKP transitions."""

    def __init__(self, capacity: int = 80000):
        self.cap = int(capacity)
        self.ptr = 0
        self.size = 0

        self.glob_x = np.zeros((capacity, D_GLOB), dtype=np.float32)
        self.task_x = np.zeros((capacity, MAX_TASKS, D_TASK), dtype=np.float32)
        self.task_kind = np.zeros((capacity, MAX_TASKS), dtype=np.int64)
        self.gpu_cost = np.zeros((capacity, MAX_TASKS, N_MODES), dtype=np.float32)
        self.mode_mask = np.zeros((capacity, MAX_TASKS, N_MODES), dtype=np.float32)

        self.y_act = np.zeros((capacity, MAX_TASKS, N_MODES), dtype=np.float32)
        self.b_act = np.zeros((capacity, N_ONLINE, N_BATCHES), dtype=np.float32)
        self.p_bud = np.zeros((capacity,), dtype=np.float32)
        self.chosen_modes = np.zeros((capacity, MAX_TASKS), dtype=np.int64)
        self.bc_slot_w = np.ones((capacity, MAX_TASKS), dtype=np.float32)
        self.chosen_on_b = np.zeros((capacity, N_ONLINE), dtype=np.int64)
        self.on_anchor_tgt = np.ones((capacity, N_ONLINE), dtype=np.float32)
        self.is_teacher = np.zeros((capacity,), dtype=np.float32)

        self.reward = np.zeros((capacity,), dtype=np.float32)
        self.costs = np.zeros((capacity, N_COSTS), dtype=np.float32)

        self.n_glob_x = np.zeros((capacity, D_GLOB), dtype=np.float32)
        self.n_task_x = np.zeros((capacity, MAX_TASKS, D_TASK), dtype=np.float32)
        self.n_task_kind = np.zeros((capacity, MAX_TASKS), dtype=np.int64)
        self.n_gpu_cost = np.zeros((capacity, MAX_TASKS, N_MODES), dtype=np.float32)
        self.n_mode_mask = np.zeros((capacity, MAX_TASKS, N_MODES), dtype=np.float32)

        self.pow_on_gpus = np.zeros((capacity, N_ONLINE), dtype=np.float32)
        self.pow_on_b_idx = np.zeros((capacity, N_ONLINE), dtype=np.int64)
        self.pow_off_gpus = np.zeros((capacity, N_BATCHES), dtype=np.float32)
        self.pow_tr_gpus = np.zeros((capacity,), dtype=np.float32)
        self.pow_trans_gpus = np.zeros((capacity,), dtype=np.float32)
        self.pow_target_kw = np.zeros((capacity,), dtype=np.float32)

    def add_batch(self, transitions: list[dict]) -> int:
        for tr in transitions:
            i = self.ptr
            self.glob_x[i] = tr["glob_x"]
            self.task_x[i] = tr["task_x"]
            self.task_kind[i] = tr["task_kind"]
            self.gpu_cost[i] = tr["gpu_cost"]
            self.mode_mask[i] = tr["mode_mask"]
            self.y_act[i] = tr["y_act"]
            self.b_act[i] = tr["b_act"]
            self.p_bud[i] = tr["p_bud"]
            self.chosen_modes[i] = tr["chosen_modes"]
            self.bc_slot_w[i] = tr["bc_slot_w"]
            self.chosen_on_b[i] = tr["chosen_on_b"]
            self.on_anchor_tgt[i] = tr["on_anchor_tgt"]
            self.is_teacher[i] = 1.0 if tr.get("is_teacher", False) else 0.0
            self.reward[i] = tr["reward"]
            self.costs[i] = tr["costs"]
            self.n_glob_x[i] = tr["next_glob_x"]
            self.n_task_x[i] = tr["next_task_x"]
            self.n_task_kind[i] = tr["next_task_kind"]
            self.n_gpu_cost[i] = tr["next_gpu_cost"]
            self.n_mode_mask[i] = tr["next_mode_mask"]
            self.pow_on_gpus[i] = tr["pow_on_gpus"]
            self.pow_on_b_idx[i] = tr["pow_on_b_idx"]
            self.pow_off_gpus[i] = tr["pow_off_gpus"]
            self.pow_tr_gpus[i] = tr["pow_tr_gpus"]
            self.pow_trans_gpus[i] = tr.get("pow_trans_gpus", 0.0)
            self.pow_target_kw[i] = tr["pow_target_kw"]
            self.ptr = (self.ptr + 1) % self.cap
            self.size = min(self.size + 1, self.cap)
        return len(transitions)

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        rng: np.random.Generator,
        *,
        safe_demo_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        if safe_demo_only:
            valid_idx = np.flatnonzero(self.is_teacher[: self.size] > 0.5)
            idx = rng.choice(valid_idx, size=batch_size, replace=True)
        else:
            idx = rng.integers(0, self.size, size=batch_size)
        return {
            "glob_x": torch.from_numpy(self.glob_x[idx]).to(device),
            "task_x": torch.from_numpy(self.task_x[idx]).to(device),
            "task_kind": torch.from_numpy(self.task_kind[idx]).to(device),
            "gpu_cost": torch.from_numpy(self.gpu_cost[idx]).to(device),
            "mode_mask": torch.from_numpy(self.mode_mask[idx]).to(device),
            "y_act": torch.from_numpy(self.y_act[idx]).to(device),
            "b_act": torch.from_numpy(self.b_act[idx]).to(device),
            "p_bud": torch.from_numpy(self.p_bud[idx]).to(device),
            "chosen_modes": torch.from_numpy(self.chosen_modes[idx]).to(device),
            "bc_slot_w": torch.from_numpy(self.bc_slot_w[idx]).to(device),
            "chosen_on_b": torch.from_numpy(self.chosen_on_b[idx]).to(device),
            "on_anchor_tgt": torch.from_numpy(self.on_anchor_tgt[idx]).to(device),
            "is_teacher": torch.from_numpy(self.is_teacher[idx]).to(device),
            "reward": torch.from_numpy(self.reward[idx]).to(device),
            "costs": torch.from_numpy(self.costs[idx]).to(device),
            "n_glob_x": torch.from_numpy(self.n_glob_x[idx]).to(device),
            "n_task_x": torch.from_numpy(self.n_task_x[idx]).to(device),
            "n_task_kind": torch.from_numpy(self.n_task_kind[idx]).to(device),
            "n_gpu_cost": torch.from_numpy(self.n_gpu_cost[idx]).to(device),
            "n_mode_mask": torch.from_numpy(self.n_mode_mask[idx]).to(device),
            "pow_on_gpus": torch.from_numpy(self.pow_on_gpus[idx]).to(device),
            "pow_on_b_idx": torch.from_numpy(self.pow_on_b_idx[idx]).to(device),
            "pow_off_gpus": torch.from_numpy(self.pow_off_gpus[idx]).to(device),
            "pow_tr_gpus": torch.from_numpy(self.pow_tr_gpus[idx]).to(device),
            "pow_trans_gpus": torch.from_numpy(self.pow_trans_gpus[idx]).to(device),
            "pow_target_kw": torch.from_numpy(self.pow_target_kw[idx]).to(device),
        }

    @staticmethod
    def sample_rlpd(
        demo_buf: "HetReplayBuffer",
        online_buf: "HetReplayBuffer",
        batch_size: int,
        device: torch.device,
        rng: np.random.Generator,
    ) -> dict[str, torch.Tensor]:
        """RLPD 50/50 stratified sampling (Ball et al. ICML 2023): prevents OOD drift & catastrophic forgetting!"""
        if online_buf.size < batch_size:
            return demo_buf.sample(batch_size, device, rng)
        h = batch_size // 2
        b1 = demo_buf.sample(h, device, rng)
        b2 = online_buf.sample(batch_size - h, device, rng)
        return {k: torch.cat([b1[k], b2[k]], dim=0) for k in b1}


class HetMCKPSafeRLTrainer:
    """TD3-Lagrangian 4-Loss SafeRL Trainer (PowerNet MSE + Huber Twin Safe Critics + Delayed IFT Actor + Target Actor)."""

    def __init__(self, *, device: str = "cpu", seed: int = 42, lr_actor: float = 2.0e-4, lr_critic: float = 3e-4):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)

        self.power_net = PowerNet().to(self.device)
        self.actor = HetMCKPActor(d_model=128).to(self.device)
        self.target_actor = copy.deepcopy(self.actor).to(self.device)
        self.critics = TwinSafeCritics(d_model=128).to(self.device)
        self.target_critics = copy.deepcopy(self.critics).to(self.device)
        for p in self.target_actor.parameters():
            p.requires_grad_(False)
        for p in self.target_critics.parameters():
            p.requires_grad_(False)

        self.opt_pow = torch.optim.Adam(self.power_net.parameters(), lr=1e-3)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.opt_critic = torch.optim.Adam(self.critics.parameters(), lr=lr_critic)

        self.gamma = 0.98
        self.polyak = 0.015
        self.tau_mckp = 0.35
        self.actor_delay = 2
        self._step_cnt = 0
        self.cost_limits = torch.tensor(COST_LIMITS, device=self.device, dtype=torch.float32)
        self.lam = torch.tensor([3.0, 4.0, 2.0, 2.0, 2.0], device=self.device, dtype=torch.float32)
        self.lam_lr = 0.10
        self.lam_max = 12.0

    def sync_target_actor(self) -> None:
        self.target_actor.load_state_dict(self.actor.state_dict())

    def warmup_critic_step(self, batch: dict[str, torch.Tensor]) -> float:
        """Pre-train Twin Safe Critics with Huber loss on full diverse historical buffer BEFORE actor RL updates."""
        valid = batch["task_kind"] > 0
        n_valid = batch["n_task_kind"] > 0
        with torch.no_grad():
            n_out = self.target_actor(
                batch["n_glob_x"], batch["n_task_x"], batch["n_task_kind"],
                batch["n_gpu_cost"], batch["n_mode_mask"], self.power_net, tau=self.tau_mckp,
            )
            nr1, nr2, nc1, nc2 = self.target_critics(
                batch["n_glob_x"], batch["n_task_x"], n_valid,
                n_out["y_probs"], n_out["on_b_probs"], n_out["p_budget"],
            )
            targ_r = batch["reward"] + self.gamma * torch.minimum(nr1, nr2)
            targ_c = batch["costs"] + self.gamma * torch.maximum(nc1, nc2)

        r1, r2, c1, c2 = self.critics(
            batch["glob_x"], batch["task_x"], valid,
            batch["y_act"], batch["b_act"], batch["p_bud"],
        )
        loss = (
            F.smooth_l1_loss(r1, targ_r)
            + F.smooth_l1_loss(r2, targ_r)
            + F.smooth_l1_loss(c1, targ_c)
            + F.smooth_l1_loss(c2, targ_c)
        )
        self.opt_critic.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critics.parameters(), 3.0)
        self.opt_critic.step()
        with torch.no_grad():
            for p, pt in zip(self.critics.parameters(), self.target_critics.parameters()):
                pt.data.mul_(1.0 - self.polyak).add_(self.polyak * p.data)
        return float(loss.item())

    def update_power_net(self, batch: dict[str, torch.Tensor]) -> float:
        pred_kw = self.power_net.predict_total_kw(
            batch["pow_on_gpus"],
            batch["pow_on_b_idx"],
            batch["pow_off_gpus"],
            batch["pow_tr_gpus"],
            batch["pow_trans_gpus"],
        )
        # Huber loss prevents transient step spikes from pulling kW/GPU estimates off-track!
        loss = F.smooth_l1_loss(pred_kw, batch["pow_target_kw"], beta=3.0)
        self.opt_pow.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.power_net.parameters(), 2.0)
        self.opt_pow.step()
        return float(torch.sqrt(F.mse_loss(pred_kw.detach(), batch["pow_target_kw"])).item())

    def warmstart_bc_step(self, batch: dict[str, torch.Tensor], pow_batch: dict[str, torch.Tensor] | None = None) -> dict:
        """
        End-to-End Differentiable Het-MCKP Warmstart (via exact IFT backward!) on safe historical demos.
        Uses `bc_slot_w` (masks out GPU-full ghost skips, upweights real START/RUN transitions!)
        so Epoch 1 starts cleanly on the feasible safe frontier with ZERO queued-OFF deadlock!
        """
        pow_rmse = self.update_power_net(pow_batch if pow_batch is not None else batch)
        valid = batch["task_kind"] > 0

        for p in self.power_net.parameters():
            p.requires_grad_(False)
        out = self.actor(
            batch["glob_x"],
            batch["task_x"],
            batch["task_kind"],
            batch["gpu_cost"],
            batch["mode_mask"],
            self.power_net,
            tau=self.tau_mckp,
        )
        for p in self.power_net.parameters():
            p.requires_grad_(True)

        # Class-balanced, GPU-full-masked End-to-End NLL directly on `y_probs` AFTER Het-MCKP!
        y_p = out["y_probs"].gather(-1, batch["chosen_modes"].unsqueeze(-1)).squeeze(-1).clamp(min=1e-6)
        nll_m = -torch.log(y_p)
        slot_w = batch["bc_slot_w"] * valid.float()
        loss_m = (nll_m * slot_w).sum() / slot_w.sum().clamp(min=1.0)

        # Online Head 1 (batch 4-way) CE + Head 2a (direct replica anchor regression)
        # + UV/DR/Urgent-weighted sharp P_budget supervision (learns voltage shedding, DR compliance, AND >13h SLA relief!)
        logp_b = F.log_softmax(out["on_b_logits"], dim=-1)
        nll_b = -logp_b.gather(-1, batch["chosen_on_b"].unsqueeze(-1)).squeeze(-1)
        loss_b = nll_b.mean()
        loss_anc = F.smooth_l1_loss(out["on_anchor"] / 10.0, batch["on_anchor_tgt"] / 10.0)
        is_uv = (batch["glob_x"][:, 3] < 0.12).float()
        is_dr = (batch["glob_x"][:, 7] > 0.5).float()
        is_urg = (batch["glob_x"][:, 14] > 0.55).float()
        w_p = 1.0 + 3.0 * is_uv + 6.0 * is_dr + 4.0 * is_urg
        p_err = F.smooth_l1_loss(out["p_budget"] / 20.0, batch["p_bud"] / 20.0, reduction="none")
        loss_p = (p_err * w_p).sum() / w_p.sum().clamp(min=1.0)

        loss = loss_m + 0.5 * loss_b + 2.0 * loss_anc + 6.0 * loss_p
        self.opt_actor.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 2.0)
        self.opt_actor.step()
        return {
            "pow_rmse_kw": pow_rmse,
            "bc_loss": float(loss.item()),
            "anc_mae": float((out["on_anchor"] - batch["on_anchor_tgt"]).abs().mean().item()),
            "p_bud": float(out["p_budget"].mean().item()),
        }

    def update_step(self, batch: dict[str, torch.Tensor], *, bc_weight: float = 0.0) -> dict:
        self._step_cnt += 1
        # ---- 1. Self-supervised PowerNet MSE update ----
        pow_rmse = self.update_power_net(batch)

        valid = batch["task_kind"] > 0
        n_valid = batch["n_task_kind"] > 0

        # ---- 2. Twin Safe Critics Bellman TD update (using smooth Target Actor + Huber loss!) ----
        with torch.no_grad():
            n_out = self.target_actor(
                batch["n_glob_x"],
                batch["n_task_x"],
                batch["n_task_kind"],
                batch["n_gpu_cost"],
                batch["n_mode_mask"],
                self.power_net,
                tau=self.tau_mckp,
            )
            nr1, nr2, nc1, nc2 = self.target_critics(
                batch["n_glob_x"],
                batch["n_task_x"],
                n_valid,
                n_out["y_probs"],
                n_out["on_b_probs"],
                n_out["p_budget"],
            )
            targ_r = batch["reward"] + self.gamma * torch.minimum(nr1, nr2)
            targ_c = batch["costs"] + self.gamma * torch.maximum(nc1, nc2)

        r1, r2, c1, c2 = self.critics(
            batch["glob_x"],
            batch["task_x"],
            valid,
            batch["y_act"],
            batch["b_act"],
            batch["p_bud"],
        )
        critic_loss = (
            F.smooth_l1_loss(r1, targ_r)
            + F.smooth_l1_loss(r2, targ_r)
            + F.smooth_l1_loss(c1, targ_c)
            + F.smooth_l1_loss(c2, targ_c)
        )
        self.opt_critic.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critics.parameters(), 3.0)
        self.opt_critic.step()

        # Polyak target critics every step
        with torch.no_grad():
            for p, pt in zip(self.critics.parameters(), self.target_critics.parameters()):
                pt.data.mul_(1.0 - self.polyak).add_(self.polyak * p.data)

        # ---- 3. TD3-Delayed Actor Lagrangian SafeRL Update (exact IFT through Het-MCKP!) ----
        gnorm = 0.0
        actor_loss_val = 0.0
        q_r_val = float(torch.minimum(r1, r2).detach().mean().item())
        p_bud_val = float(batch["p_bud"].mean().item())
        mean_qc_val = torch.maximum(c1, c2).detach().mean(dim=0)

        if self._step_cnt % self.actor_delay == 0:
            for p in self.critics.parameters():
                p.requires_grad_(False)
            for p in self.power_net.parameters():
                p.requires_grad_(False)

            out = self.actor(
                batch["glob_x"],
                batch["task_x"],
                batch["task_kind"],
                batch["gpu_cost"],
                batch["mode_mask"],
                self.power_net,
                tau=self.tau_mckp,
            )
            qr1, qr2, qc1, qc2 = self.critics(
                batch["glob_x"],
                batch["task_x"],
                valid,
                out["y_probs"],
                out["on_b_probs"],
                out["p_budget"],
            )
            q_r = torch.minimum(qr1, qr2)
            q_c = torch.maximum(qc1, qc2)  # [B, 5] conservative cost upper bound
            # Conservative twin-critic uncertainty guard prevents late-epoch OOD actor drift!
            unc_pen = 0.04 * (torch.abs(qr1 - qr2) + torch.abs(qc1 - qc2).sum(dim=-1))

            # Healthy gradient scale (~0.20x Q) so SafeRL actively improves Actor every epoch!
            lag_obj = ((-q_r + (q_c * self.lam.unsqueeze(0)).sum(dim=-1) + unc_pen) * 0.20).mean()

            # Mild entropy bonus on Online Head 1 so all 4 batch sizes remain explorable
            ent_b = -(out["on_b_probs"] * torch.log(out["on_b_probs"].clamp(min=1e-8))).sum(dim=-1).mean()
            actor_loss = lag_obj - 0.008 * ent_b

            # Keep online anchor calibrated on safe demo transitions
            if batch["is_teacher"].sum() > 0.5:
                anc_err = F.smooth_l1_loss(
                    out["on_anchor"] / 10.0, batch["on_anchor_tgt"] / 10.0, reduction="none"
                ).mean(dim=-1)
                loss_anc_reg = (anc_err * batch["is_teacher"]).sum() / batch["is_teacher"].sum().clamp(min=1.0)
                actor_loss = actor_loss + 0.4 * loss_anc_reg

            # Optional decaying end-to-end Het-MCKP BC regularization on safe demos in early epochs ONLY
            if bc_weight > 0.0 and batch["is_teacher"].sum() > 0.5:
                y_p = out["y_probs"].gather(-1, batch["chosen_modes"].unsqueeze(-1)).squeeze(-1).clamp(min=1e-6)
                t_w = batch["is_teacher"].unsqueeze(-1) * batch["bc_slot_w"] * valid.float()
                bc_m = (-torch.log(y_p) * t_w).sum() / t_w.sum().clamp(min=1.0)
                bc_b = (
                    -F.log_softmax(out["on_b_logits"], dim=-1)
                    .gather(-1, batch["chosen_on_b"].unsqueeze(-1))
                    .squeeze(-1)
                    .mean(dim=-1)
                    * batch["is_teacher"]
                ).sum() / batch["is_teacher"].sum().clamp(min=1.0)
                # Keep online/budget aligned mildly during early epochs, annealing strictly to 0.0!
                bc_p = (
                    F.smooth_l1_loss(out["p_budget"] / 20.0, batch["p_bud"] / 20.0, reduction="none")
                    * batch["is_teacher"]
                ).sum() / batch["is_teacher"].sum().clamp(min=1.0)
                actor_loss = actor_loss + bc_weight * (bc_m + 0.3 * bc_b + 3.0 * bc_p)

            self.opt_actor.zero_grad()
            actor_loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.5).item())
            self.opt_actor.step()

            for p in self.critics.parameters():
                p.requires_grad_(True)
            for p in self.power_net.parameters():
                p.requires_grad_(True)

            # ---- 4. Auto-tuned Lagrangian dual update + target actor Polyak update ----
            with torch.no_grad():
                mean_qc_val = q_c.mean(dim=0)
                per_step_qc = (1.0 - self.gamma) * mean_qc_val
                self.lam = torch.clamp(self.lam + self.lam_lr * (per_step_qc - self.cost_limits), 0.0, self.lam_max)
                for p, pt in zip(self.actor.parameters(), self.target_actor.parameters()):
                    pt.data.mul_(1.0 - self.polyak).add_(self.polyak * p.data)

            actor_loss_val = float(actor_loss.item())
            q_r_val = float(q_r.mean().item())
            p_bud_val = float(out["p_budget"].mean().item())

        return {
            "pow_rmse_kw": pow_rmse,
            "critic_loss": float(critic_loss.item()),
            "actor_loss": actor_loss_val,
            "grad_norm": gnorm,
            "q_r": q_r_val,
            "q_c_step": [round(float(x), 4) for x in ((1.0 - self.gamma) * mean_qc_val).cpu().tolist()],
            "lam": [round(float(x), 3) for x in self.lam.cpu().tolist()],
            "p_bud_mean": p_bud_val,
        }

    def state_dict_cpu(self) -> dict:
        return {
            "actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
            "power_net": {k: v.detach().cpu() for k, v in self.power_net.state_dict().items()},
            "critics": {k: v.detach().cpu() for k, v in self.critics.state_dict().items()},
            "lam": self.lam.detach().cpu().tolist(),
            "tau_mckp": self.tau_mckp,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict_cpu(), path)


def _rollout_worker(payload: dict) -> dict:
    """Picklable worker running ONE pure-physical `sim_core` episode on CPU."""
    torch.set_num_threads(1)
    actor = HetMCKPActor(d_model=128)
    power_net = PowerNet()
    if payload.get("actor_state") is not None:
        actor.load_state_dict(payload["actor_state"])
    if payload.get("power_state") is not None:
        power_net.load_state_dict(payload["power_state"])
    actor.eval()
    power_net.eval()

    teacher = None
    if payload.get("teacher_kind") == "grid_aware":
        teacher = GridAwareHeuristicBrain(v_warn=0.954, v_crit=0.951, v_safe=0.957)
    elif payload.get("teacher_kind") == "compute_first":
        teacher = ComputeFirstBrain()
    elif payload.get("teacher_kind") == "grid_tight":
        teacher = GridAwareHeuristicBrain(v_warn=0.956, v_crit=0.953, v_safe=0.959)
    elif payload.get("teacher_kind") == "openg2g_ofo":
        from experiments.run_openg2g_7day import OpenG2GOFOBrain
        teacher = OpenG2GOFOBrain()

    brain = HetMCKPSafeRLBrain(
        actor,
        power_net,
        device="cpu",
        tau=payload.get("tau", 0.25),
        explore_std=payload.get("explore_std", 0.0),
        sample_actions=payload.get("sample_actions", False),
        record_transitions=payload.get("record_transitions", False),
        teacher_brain=teacher,
        teacher_prob=payload.get("teacher_prob", 0.0),
        is_safe_demo=payload.get("is_safe_demo", False),
        batch_explore_prob=payload.get("batch_explore_prob", 0.0),
        seed=payload.get("seed", 0),
        name=payload.get("name", "HetMCKP-SafeRL"),
    )
    t0 = time.time()
    summary = evaluate_episode(
        brain,
        payload["scenario_key"],
        Path(payload["out_dir"]),
        horizon_s=payload.get("horizon_s"),
        dt_s=30.0,
        drain_tail=payload.get("drain_tail", False),
        save_timeseries=payload.get("save_timeseries", False),
        keep_online_raw=False,
        progress_every_h=payload.get("progress_every_h"),
    )
    summary["online_batch_counts"] = brain.online_batch_counts
    summary["worker_wall_s"] = round(time.time() - t0, 1)
    return {
        "tag": payload.get("tag", payload["scenario_key"]),
        "scenario_key": payload["scenario_key"],
        "summary": summary,
        "transitions": brain.transitions if payload.get("record_transitions", False) else [],
    }


def _eval_7day_worker(payload: dict) -> dict:
    """Top-level picklable 7-day zero-shot evaluation worker (safe on macOS spawn!)."""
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
        save_timeseries=True,
        keep_online_raw=False,
        progress_every_h=48.0,
    )
    if isinstance(br, HetMCKPSafeRLBrain):
        res["online_batch_counts"] = br.online_batch_counts
    return res


def _hist_val_rank(val_summaries: list[dict]) -> tuple:
    """Strictly-historical validation rank (higher is better): maximize contract passes, minimize U, SLA & transition churn!"""
    passes = sum(int(s["contract_pass"]) for s in val_summaries)
    total_u = sum(float(s["under_pu_s"]) for s in val_summaries)
    total_o = sum(float(s["over_pu_s"]) for s in val_summaries)
    churn_pen = sum(float(s.get("transition_kwh", 0.0)) * 2.5 for s in val_summaries)
    sla_pen = sum(
        max(0.0, s["online_p99_ttft_ms"] - 2000.0) * 1.0
        + max(0.0, s["training_weighted_delay_h_per_job"] - 24.0) * 40.0
        + max(0.0, s["training_high_mean_delay_min"] - 120.0) * 5.0
        + max(0.0, s["offline_max_delay_min"] - 60.0) * 8.0
        + max(0.0, s["dr_excess_kwh"] - 0.05) * 400.0
        for s in val_summaries
    )
    return (passes, -(total_u + 0.5 * total_o + churn_pen + sla_pen))


def plot_7day_3way(res_unc: dict, res_ofo: dict, res_rl: dict, out_root: Path) -> Path:
    """Plot crystal-clear 7-day 3-way comparison: Uncontrolled vs OpenG2G-OFO vs HetMCKP-SafeRL."""
    du = pd.read_parquet(out_root / "eval_7day_normal" / "ComputeFirst" / "timeseries.parquet")
    do = pd.read_parquet(out_root / "eval_7day_normal" / "OpenG2G-OFO" / "timeseries.parquet")
    dr = pd.read_parquet(out_root / "eval_7day_normal" / "HetMCKP-SafeRL" / "timeseries.parquet")
    du = du[du["time_s"] <= 604800.0].copy()
    do = do[do["time_s"] <= 604800.0].copy()
    dr = dr[dr["time_s"] <= 604800.0].copy()

    tu = du["time_s"].to_numpy() / 86400.0
    to = do["time_s"].to_numpy() / 86400.0
    tr = dr["time_s"].to_numpy() / 86400.0

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 3 rows (Power, V_min, V_max) x 3 columns (ComputeFirst | OpenG2G-OFO | HetMCKP-SafeRL), shared Y axes!
    fig, axes = plt.subplots(3, 3, figsize=(19, 10.5), sharex="col", sharey="row", dpi=180)
    cols = [
        (0, du, tu, res_unc, "#2563EB", "无调度基线（ComputeFirst）"),
        (1, do, to, res_ofo, "#EA580C", "OpenG2G（OFO 批大小调控）"),
        (2, dr, tr, res_rl,  "#059669", "HetMCKP-SafeRL（我们的方法 · 零样本盲测）"),
    ]
    c_lim = "#DC2626"

    for ci, df, t, res, col, title in cols:
        pod_kw = df["pod_kw"].to_numpy(dtype=float)
        vmin = df["min_pu"].to_numpy(dtype=float)
        vmax = df["max_pu"].to_numpy(dtype=float)

        # Row 0: Power
        ax = axes[0, ci]
        ax.plot(t, pod_kw, color=col, lw=0.8)
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=8)
        ax.text(
            0.985, 0.94,
            f"均值 {res['pod_mean_kw']:.2f} kW ｜ 峰值 {res['pod_peak_kw']:.1f} kW",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CBD5E1", alpha=0.92),
        )
        ax.set_ylim(10, 110)
        ax.grid(True, ls=":", alpha=0.5)
        if ci == 0:
            ax.set_ylabel("机房总功率 P_pod (kW)", fontsize=11, fontweight="bold")

        # Row 1: V_min + 0.95 pu
        ax = axes[1, ci]
        ax.plot(t, vmin, color=col, lw=0.85)
        ax.axhline(0.95, color=c_lim, ls="--", lw=1.35, label="安全下限 0.95 pu")
        ax.fill_between(t, vmin, 0.95, where=(vmin < 0.95), color=c_lim, alpha=0.20)
        ax.text(
            0.985, 0.06,
            f"U = {res['under_pu_s']:.1f} pu·s ｜ 欠压 {res['undervoltage_h']:.2f} h ｜ 最低 {res['min_pu']:.4f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.0,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CBD5E1", alpha=0.92),
        )
        ax.set_ylim(0.885, 0.990)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
        ax.grid(True, ls=":", alpha=0.5)
        if ci == 0:
            ax.set_ylabel("馈线最低电压 V_min (pu)", fontsize=11, fontweight="bold")

        # Row 2: V_max + 1.05 pu
        ax = axes[2, ci]
        ax.plot(t, vmax, color=col, lw=0.85)
        ax.axhline(1.05, color=c_lim, ls="--", lw=1.35, label="安全上限 1.05 pu")
        ax.fill_between(t, vmax, 1.05, where=(vmax > 1.05), color=c_lim, alpha=0.20)
        ax.text(
            0.985, 0.06,
            f"O = {res['over_pu_s']:.1f} pu·s ｜ 过压 {res['overvoltage_h']:.2f} h ｜ 最高 {res['max_pu']:.4f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.0,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CBD5E1", alpha=0.92),
        )
        ax.set_ylim(1.018, 1.073)
        ax.set_xlim(0.0, 7.0)
        ax.set_xticks(np.arange(0, 8, 1))
        ax.set_xticklabels([f"Day {d}" for d in range(8)])
        ax.set_xlabel("仿真时间（Week_Blind_v6_Normal，IEEE 34-auto）", fontsize=10)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
        ax.grid(True, ls=":", alpha=0.5)
        if ci == 0:
            ax.set_ylabel("馈线最高电压 V_max (pu)", fontsize=11, fontweight="bold")

    fig.suptitle(
        "7 天未见盲测周（Week_Blind_v6_Normal, IEEE 34-auto）三方分栏对比：无调度 vs OpenG2G-OFO vs HetMCKP-SafeRL",
        fontsize=14, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_png = out_root / "het_mckp_7day_normal_34auto.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_png = FIG_DIR / "het_mckp_7day_normal_34auto.png"
    fig.savefig(out_png, dpi=180)
    fig.savefig(fig_png, dpi=180)
    plt.close(fig)
    return fig_png


def run_smoke():
    """Fast smoke check: exact IFT gradient test + 24h rollout + 20 SafeRL updates."""
    t0 = time.time()
    ift = verify_het_mckp_ift()
    print("[Smoke 1] Het-MCKP Exact IFT Gradient Verification:", ift, flush=True)
    assert ift["passed"], f"IFT verification failed: {ift}"

    buf = HetReplayBuffer(capacity=10000)
    tmp_dir = OUT_ROOT / "_smoke_tmp"
    out = _rollout_worker({
        "scenario_key": "dev_34_auto_agg",
        "out_dir": str(tmp_dir),
        "horizon_s": 24 * 3600.0,
        "drain_tail": False,
        "record_transitions": True,
        "teacher_kind": "grid_aware",
        "teacher_prob": 1.0,
        "is_safe_demo": True,
        "batch_explore_prob": 0.02,
        "seed": 7,
        "name": "SmokeWarm",
    })
    n_tr = buf.add_batch(out["transitions"])
    print(f"[Smoke 2] 24h historical dev rollout done in {out['summary']['worker_wall_s']}s (+{n_tr} trans), U={out['summary']['under_pu_s']}", flush=True)

    trainer = HetMCKPSafeRLTrainer(device="cpu", seed=42)
    t1 = time.time()
    for _ in range(15):
        trainer.update_power_net(buf.sample(32, trainer.device, trainer.rng))
    for _ in range(10):
        bc_stat = trainer.warmstart_bc_step(buf.sample(32, trainer.device, trainer.rng, safe_demo_only=True))
    trainer.sync_target_actor()
    for _ in range(16):
        rl_stat = trainer.update_step(buf.sample(32, trainer.device, trainer.rng), bc_weight=0.1)
    print(f"[Smoke 3] 10 E2E-MCKP BC + 16 TD3-SafeRL updates took {time.time()-t1:.2f}s | bc={bc_stat} | rl={rl_stat}", flush=True)
    assert rl_stat["grad_norm"] > 0.0 and np.isfinite(rl_stat["critic_loss"]), "Gradient flow check failed!"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[Smoke] ALL CHECKS PASSED in {time.time()-t0:.1f}s!", flush=True)


def run_train_and_eval(epochs: int = 6, updates_per_epoch: int = 160, workers: int = 4, seed: int = 42):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # 1. Verify exact analytical IFT gradients first
    ift = verify_het_mckp_ift()
    print("[Step 1] Het-MCKP Exact IFT Check:", ift, flush=True)
    assert ift["passed"], f"IFT failed: {ift}"
    (OUT_ROOT / "ift_check.json").write_text(json.dumps(ift, indent=2) + "\n")

    # 2. Collect diverse historical warmstart transitions (STRICTLY historical weeks: dev + ood_a + main!)
    #    RLPD Dual-Buffer architecture: `demo_buf` preserves historical baseline contrast forever while
    #    `online_buf` accumulates fresh closed-loop HetMCKP-SafeRL trajectories!
    demo_buf = HetReplayBuffer(capacity=60000)
    online_buf = HetReplayBuffer(capacity=120000)
    warm_tasks = []
    warm_plan = [
        ("dev_34_auto_agg",   48 * 3600.0, "grid_aware",    True,  0.00, 101),
        ("ooda_34_auto_agg",  48 * 3600.0, "grid_aware",    True,  0.00, 102),
        ("main_34_auto_agg",  48 * 3600.0, "grid_aware",    True,  0.00, 103),
        ("dev_13_auto_sgl",   48 * 3600.0, "grid_aware",    True,  0.00, 104),
        ("dev_34_auto_agg",   48 * 3600.0, "grid_tight",    True,  0.00, 105),
        ("dev_13_fixed_agg",  48 * 3600.0, "grid_tight",    False, 0.00, 106),
        ("dev_34_auto_agg",   48 * 3600.0, "compute_first", False, 0.025, 107),
        ("ooda_34_auto_agg",  48 * 3600.0, "compute_first", False, 0.025, 108),
        ("dev_34_auto_agg",   48 * 3600.0, "openg2g_ofo",   False, 0.00, 109),
    ]
    for wi, (skey, hor, tkind, is_safe, bexp, sd) in enumerate(warm_plan):
        warm_tasks.append({
            "tag": f"warm_{wi}_{skey}_{tkind}",
            "scenario_key": skey,
            "out_dir": str(OUT_ROOT / "_warm_tmp" / f"w{wi}_{skey}"),
            "horizon_s": hor,
            "drain_tail": False,
            "record_transitions": True,
            "teacher_kind": tkind,
            "teacher_prob": 1.0,
            "is_safe_demo": is_safe,
            "batch_explore_prob": bexp,
            "seed": sd,
            "name": f"Warm_{tkind}",
        })
    print(f"[Step 2] Collecting diverse historical warmstart rollouts ({len(warm_tasks)} runs, workers={workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(warm_tasks))) as ex:
        warm_outs = list(ex.map(_rollout_worker, warm_tasks))
    for wo in warm_outs:
        n_add = demo_buf.add_batch(wo["transitions"])
        s = wo["summary"]
        print(
            f"  {wo['tag']:36s} | +{n_add:4d} trans | {s['worker_wall_s']:4.1f}s | "
            f"U={s['under_pu_s']:6.1f} UV={s['undervoltage_h']:4.2f}h P99={s['online_p99_ttft_ms']:6.1f}ms "
            f"D_T={s['training_weighted_delay_h_per_job']:4.2f}h OffM={s['offline_max_delay_min']:4.1f}m",
            flush=True,
        )
    shutil.rmtree(OUT_ROOT / "_warm_tmp", ignore_errors=True)

    # 3. Pre-fit self-supervised PowerNet -> End-to-End Het-MCKP IFT Warmstart -> Huber Twin Critics Warmup
    trainer = HetMCKPSafeRLTrainer(device="cpu", seed=seed)
    print(f"[Step 3] Pre-fitting PowerNet (180 steps), E2E Het-MCKP Actor (220 steps on safe demos), & Twin Critics (200 steps) on {demo_buf.size} historical transitions...", flush=True)
    for _ in range(180):
        pr = trainer.update_power_net(demo_buf.sample(64, trainer.device, trainer.rng))
    print(
        f"  [PowerNet Pre-Fit] pow_rmse={pr:.2f} kW | base={trainer.power_net.base_kw().item():.2f} kW, "
        f"tr_kw/gpu={trainer.power_net.tr_kw_per_gpu().item():.3f}, trans_kw/gpu={trainer.power_net.trans_kw_per_gpu().item():.3f}",
        flush=True,
    )
    for step_i in range(220):
        st = trainer.warmstart_bc_step(
            demo_buf.sample(64, trainer.device, trainer.rng, safe_demo_only=True),
            pow_batch=demo_buf.sample(64, trainer.device, trainer.rng),
        )
        if (step_i + 1) % 55 == 0:
            print(
                f"  warm_step {step_i+1:3d}/220 | pow_rmse={st['pow_rmse_kw']:.2f} kW | "
                f"e2e_bc_loss={st['bc_loss']:.4f} | anc_mae={st['anc_mae']:.2f} | Pbud={st['p_bud']:.1f}",
                flush=True,
            )
    trainer.sync_target_actor()
    for g in trainer.opt_pow.param_groups:
        g["lr"] = 1.5e-4
    for _ in range(200):
        cl = trainer.warmup_critic_step(demo_buf.sample(64, trainer.device, trainer.rng))
    print(
        f"  [Warmup Done] critic_huber={cl:.4f} | Self-Learned PowerNet: base={trainer.power_net.base_kw().item():.2f} kW, "
        f"tr={trainer.power_net.tr_kw_per_gpu().item():.3f}, trans={trainer.power_net.trans_kw_per_gpu().item():.3f}, "
        f"off={[round(x,3) for x in trainer.power_net.off_kw_per_gpu().tolist()]} | "
        f"Learned Hyst: stay_tr={trainer.actor.stay_bonus_tr().item():.2f} stay_on={trainer.actor.stay_bonus_on().item():.2f} hyst_kw={trainer.actor.hyst_margin_kw().item():.1f}",
        flush=True,
    )

    # 4. Closed-Loop Online RLPD-TD3-Lagrangian SafeRL Epochs (strictly on historical scenarios!)
    best_rank = None
    best_ep = 0
    best_ckpt = OUT_ROOT / "checkpoints" / "het_mckp_best.pt"
    history = []

    print(f"[Step 4] Starting {epochs} epochs of Closed-Loop Online RLPD-SafeRL (5-Cost Churn-Aware IFT Het-MCKP)...", flush=True)
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        trainer.tau_mckp = max(0.20, 0.35 - 0.025 * (ep - 1))
        bc_w = max(0.0, 0.12 * (1.0 - (ep - 1) / max(1, epochs - 2))) if ep <= epochs - 2 else 0.0
        exp_std = max(0.05, 0.22 * (1.0 - (ep - 1) / max(1, epochs)))

        # (a) Parallel online rollouts with OUR OWN HetMCKP-SafeRL Actor (train + strict historical val!)
        snap = trainer.state_dict_cpu()
        roll_tasks = []
        for si, (skey, hor) in enumerate(HIST_TRAIN_SPECS):
            roll_tasks.append({
                "tag": f"tr_{skey}",
                "scenario_key": skey,
                "out_dir": str(OUT_ROOT / "_roll_tmp" / f"ep{ep}_tr_{skey}"),
                "horizon_s": hor,
                "drain_tail": False,
                "record_transitions": True,
                "actor_state": snap["actor"],
                "power_state": snap["power_net"],
                "tau": trainer.tau_mckp,
                "explore_std": exp_std,
                "sample_actions": True,
                "seed": seed * 100 + ep * 17 + si,
                "name": "HetMCKP-Train",
            })
        for vi, (skey, hor) in enumerate(HIST_VAL_SPECS):
            roll_tasks.append({
                "tag": f"val_{skey}",
                "scenario_key": skey,
                "out_dir": str(OUT_ROOT / "_roll_tmp" / f"ep{ep}_val_{skey}"),
                "horizon_s": hor,
                "drain_tail": True,
                "record_transitions": False,
                "actor_state": snap["actor"],
                "power_state": snap["power_net"],
                "tau": trainer.tau_mckp,
                "explore_std": 0.0,
                "sample_actions": False,
                "seed": 999 + vi,
                "name": "HetMCKP-Val",
            })

        with ProcessPoolExecutor(max_workers=min(workers, len(roll_tasks))) as ex:
            r_outs = list(ex.map(_rollout_worker, roll_tasks))
        shutil.rmtree(OUT_ROOT / "_roll_tmp", ignore_errors=True)

        val_sums = []
        added = 0
        for ro in r_outs:
            if ro["tag"].startswith("val_"):
                val_sums.append(ro["summary"])
            else:
                added += online_buf.add_batch(ro["transitions"])

        # Track best strictly-historical checkpoint
        rk = _hist_val_rank(val_sums)
        is_best = (best_rank is None) or (rk > best_rank)
        if is_best:
            best_rank = rk
            best_ep = ep
            trainer.save(best_ckpt)

        # (b) Batched RLPD 50/50 SafeRL updates (PowerNet + Twin Critics + Exact-IFT Lagrangian Actor + Auto Duals)
        stats = [
            trainer.update_step(
                HetReplayBuffer.sample_rlpd(demo_buf, online_buf, 64, trainer.device, trainer.rng),
                bc_weight=bc_w,
            )
            for _ in range(updates_per_epoch)
        ]
        mean_pow = float(np.mean([x["pow_rmse_kw"] for x in stats]))
        mean_cl = float(np.mean([x["critic_loss"] for x in stats]))
        act_stats = [x for x in stats if x["grad_norm"] > 0.0] or stats
        mean_gn = float(np.mean([x["grad_norm"] for x in act_stats]))
        mean_qr = float(np.mean([x["q_r"] for x in act_stats]))
        mean_pb = float(np.mean([x["p_bud_mean"] for x in act_stats]))
        cur_lam = stats[-1]["lam"]

        v_dev = next(s for s in val_sums if s["scenario_key"] == "dev_34_auto_agg")
        v_ood = next(s for s in val_sums if s["scenario_key"] == "ooda_34_auto_agg")
        v_dr = next(s for s in val_sums if s["scenario_key"] == "dev_13_auto_sgl")
        star = "*" if is_best else " "
        print(
            f"  [Ep {ep:02d}/{epochs}]{star} {time.time()-t_ep:4.1f}s | +{added} onBuf={online_buf.size} bc={bc_w:.2f} "
            f"powRMSE={mean_pow:.2f}kW gn={mean_gn:.2f} Pbud={mean_pb:.1f} lam={cur_lam} | "
            f"Dev: pass={v_dev['contract_pass']} U={v_dev['under_pu_s']:.1f} P99={v_dev['online_p99_ttft_ms']:.0f}ms "
            f"D_T={v_dev['training_weighted_delay_h_per_job']:.2f}h trP={v_dev['training_pauses']} trKwh={v_dev['transition_kwh']:.1f} | "
            f"OODa: pass={v_ood['contract_pass']} U={v_ood['under_pu_s']:.1f} D_T={v_ood['training_weighted_delay_h_per_job']:.2f}h trP={v_ood['training_pauses']} | "
            f"DRsgl: pass={v_dr['contract_pass']} drKwh={v_dr['dr_excess_kwh']:.3f}",
            flush=True,
        )
        history.append({
            "epoch": ep,
            "is_best": is_best,
            "pow_rmse_kw": round(mean_pow, 3),
            "critic_loss": round(mean_cl, 4),
            "grad_norm": round(mean_gn, 4),
            "q_r": round(mean_qr, 3),
            "p_bud_mean": round(mean_pb, 2),
            "lam": cur_lam,
            "val_dev": v_dev,
            "val_ooda": v_ood,
            "val_dr_sgl": v_dr,
        })

    # Final post-last-epoch historical val check in case final updates improved further
    snap = trainer.state_dict_cpu()
    final_val_tasks = [
        {
            "tag": f"val_{skey}",
            "scenario_key": skey,
            "out_dir": str(OUT_ROOT / "_roll_tmp" / f"final_val_{skey}"),
            "horizon_s": hor,
            "drain_tail": True,
            "record_transitions": False,
            "actor_state": snap["actor"],
            "power_state": snap["power_net"],
            "tau": trainer.tau_mckp,
            "explore_std": 0.0,
            "sample_actions": False,
            "seed": 999 + vi,
            "name": "HetMCKP-Val",
        }
        for vi, (skey, hor) in enumerate(HIST_VAL_SPECS)
    ]
    with ProcessPoolExecutor(max_workers=min(workers, len(final_val_tasks))) as ex:
        f_outs = list(ex.map(_rollout_worker, final_val_tasks))
    shutil.rmtree(OUT_ROOT / "_roll_tmp", ignore_errors=True)
    f_sums = [x["summary"] for x in f_outs]
    if _hist_val_rank(f_sums) > best_rank:
        best_ep = epochs + 1
        trainer.save(best_ckpt)
    trainer.save(OUT_ROOT / "checkpoints" / "het_mckp_last.pt")
    (OUT_ROOT / "train_history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n")
    print(f"  Best historical checkpoint selected from Ep {best_ep} -> {best_ckpt}", flush=True)

    # 5. ZERO-SHOT FULL-TIMELINE EVALUATION on UNSEEN `Week_Blind_v6_Normal` (IEEE 34-auto)
    print("\n[Step 5] Zero-Shot Full-Timeline Evaluation on UNSEEN `Week_Blind_v6_Normal` (IEEE 34-auto)...", flush=True)
    eval_results: dict[str, dict] = {}
    eval_payloads = [
        {"kind": kind, "out_dir": str(OUT_ROOT / "eval_7day_normal" / kind), "ckpt_path": str(best_ckpt)}
        for kind in ("ComputeFirst", "OpenG2G-OFO", "HetMCKP-SafeRL")
    ]
    with ProcessPoolExecutor(max_workers=len(eval_payloads)) as ex:
        for res in ex.map(_eval_7day_worker, eval_payloads):
            eval_results[res["brain"]] = res
    res_unc = eval_results["ComputeFirst"]
    res_ofo = eval_results["OpenG2G-OFO"]
    res_rl = eval_results["HetMCKP-SafeRL"]

    print("\n================ FULL-TIMELINE 3-WAY BLIND SCORECARD (21 locked-in metrics, IEEE 34-auto) ================", flush=True)
    print(format_scorecard_table([res_unc, res_ofo, res_rl]), flush=True)
    for r in (res_unc, res_ofo, res_rl):
        print(
            f"  [{r['brain']:15s}] "
            f"U={r['under_pu_s']:.1f} UV={r['undervoltage_h']:.2f}h O={r['over_pu_s']:.1f} OV={r['overvoltage_h']:.2f}h DR={r['dr_excess_kwh']:.3f}kWh | "
            f"On<=2s={r['online_within_2s']*100:.3f}% P99_TTFT={r['online_p99_ttft_ms']:.1f}ms P99_E2E={r['online_p99_completion_s']:.2f}s | "
            f"TrHi={r['training_high_mean_delay_min']:.2f}m P99={r['training_high_p99_delay_min']:.2f}m ({r['training_high_within_2h_rate']*100:.1f}%) "
            f"TrNo={r['training_normal_mean_delay_h']:.2f}h P99={r['training_normal_p99_delay_h']:.2f}h ({r['training_normal_within_24h_rate']*100:.1f}%) | "
            f"Off={r['offline_mean_delay_min']:.2f}m P99={r['offline_p99_delay_min']:.2f}m ({r['offline_within_1h_rate']*100:.1f}%) | "
            f"trans={r['transition_kwh']:.1f}kWh trP={r['training_pauses']} onCS={r['online_cold_starts']} ms={r['choose_ms_mean']:.2f}",
            flush=True,
        )
    if "online_batch_counts" in res_rl:
        print(f"  [HetMCKP-SafeRL Online Batch Choices]: {res_rl['online_batch_counts']}", flush=True)

    art_png = plot_7day_3way(res_unc, res_ofo, res_rl, OUT_ROOT)
    (OUT_ROOT / "eval_7day_normal_summary.json").write_text(
        json.dumps({"ComputeFirst": res_unc, "OpenG2G-OFO": res_ofo, "HetMCKP-SafeRL": res_rl}, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"\n[All Done] 7-day 3-way plot saved to {art_png} (total wall: {(time.time()-t_all)/60:.1f} min)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "train_eval"], default="train_eval")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "smoke":
        run_smoke()
    else:
        run_train_and_eval(epochs=args.epochs, updates_per_epoch=args.updates, workers=args.workers, seed=args.seed)


if __name__ == "__main__":
    main()
