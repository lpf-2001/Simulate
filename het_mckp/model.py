"""
Layer-5 Neural Network Architecture: `HetMCKPActor`, `PowerNet`, and `TwinSafeCritics`.

100% aligned with `docs/02_het_mckp_brain.html` and locked GitHub specification (`lpf-2001/Simulate`):
- Consumes ONLY raw `SimObservation` features + brain-internal 8-step grid memory window.
- Backbone: Global MLP + 8-step temporal encoder + 2-layer Pre-LN Set-Transformer over N tasks.
- Plan-A Heterogeneous Heads:
    * Online services (3 models):
        - Head 1 (Batch 4-way bypass): Linear(128 -> 4) -> B_probs [3, 4] for {8, 32, 64, 128}
        - Head 2 (Replica 5-way MCKP): Linear(128 -> 5) -> v_on [3, 5] for deltas {-2, -1, 0, +1, +2}
    * Offline inference jobs: Linear(128 -> 5) -> v_off [B, 5] for {OFF, 8, 32, 64, 128}
    * Distributed training jobs: Linear(128 -> 2) padded to 5 -> v_tr [A, 5] for {OFF, ON}
    * Global Power Budget head: h_global -> P_budget in [15.36, 120.0] kW
- Self-Supervised `PowerNet`: learns incremental kW per GPU-mode purely from real metered `P_pod`
  (ZERO lookup tables from simulator!).
- `TwinSafeCritics`: Twin Q_R (reward) + 4 Twin Q_c (grid, online, train, offline safety costs).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mckp_layer import het_mckp_solve

MAX_TASKS = 48        # Slots 0..2 = 3 online models; slots 3..47 = up to 45 visible offline/training jobs
N_ONLINE = 3
N_MODES = 5
N_BATCHES = 4
HIST_LEN = 8          # Brain's internal 8-tick (4-minute) memory of (P_pod, V_min, V_max)
D_GLOB_RAW = 17       # Raw global grid/DR/pool features + brain-internal max-wait cues (NO prev_p_budget latch!)
D_GLOB = D_GLOB_RAW + HIST_LEN * 3   # 17 + 24 = 41
D_TASK = 28           # Per-task raw features + online EMA rate counter for slots 0..2
N_COSTS = 5           # 0: grid, 1: online, 2: train, 3: offline, 4: churn
COST_NAMES = ("grid", "online", "train", "offline", "churn")

P_IDLE_BASE_KW = 15.36
P_MAX_KW = 120.0


class PowerNet(nn.Module):
    """
    Self-supervised per-GPU incremental power estimator trained ONLY from real metered `P_pod`.
    Predicts incremental kW per allocated GPU for:
      - online (4 batch levels: 8, 32, 64, 128)
      - offline (4 batch levels: 8, 32, 64, 128)
      - training (whole-node active mode)
    Plus a learned idle facility base offset around 15.36 kW.
    Zero simulator lookup tables required!
    """

    def __init__(self):
        super().__init__()
        # Unconstrained log-parameters -> strictly positive kW/GPU
        self.raw_on_kw_per_gpu = nn.Parameter(torch.full((N_ONLINE, N_BATCHES), -0.6))
        self.raw_off_kw_per_gpu = nn.Parameter(torch.full((N_BATCHES,), -0.6))
        self.raw_tr_kw_per_gpu = nn.Parameter(torch.tensor(-0.4))
        self.raw_trans_kw_per_gpu = nn.Parameter(torch.tensor(-1.8))  # checkpoint saving/resuming/loading ~0.15 kW/GPU
        self.raw_base_kw = nn.Parameter(torch.tensor(15.36))

    def on_kw_per_gpu(self) -> torch.Tensor:
        return F.softplus(self.raw_on_kw_per_gpu)  # [3, 4]

    def off_kw_per_gpu(self) -> torch.Tensor:
        return F.softplus(self.raw_off_kw_per_gpu)  # [4]

    def tr_kw_per_gpu(self) -> torch.Tensor:
        return F.softplus(self.raw_tr_kw_per_gpu)   # scalar

    def trans_kw_per_gpu(self) -> torch.Tensor:
        return F.softplus(self.raw_trans_kw_per_gpu)  # scalar

    def base_kw(self) -> torch.Tensor:
        return F.softplus(self.raw_base_kw)

    def mode_power_matrix(
        self,
        gpu_cost: torch.Tensor,     # [B, N, 5] exact GPU count of each task/mode
        task_kind: torch.Tensor,    # [B, N] long: 0=pad, 1=online, 2=offline, 3=training
        on_b_probs: torch.Tensor,   # [B, 3, 4] online batch probabilities from Head 1
    ) -> torch.Tensor:
        """Return self-learned incremental power matrix p_hat [B, N, 5] (kW) for Het-MCKP."""
        B, N, K = gpu_cost.shape
        device = gpu_cost.device
        p_hat = torch.zeros_like(gpu_cost)

        # Online slots 0..2: expected kW/GPU given Head-1 batch distribution B_probs [B, 3, 4]
        on_rate = torch.einsum("bmk,mk->bm", on_b_probs, self.on_kw_per_gpu())  # [B, 3]
        p_hat[:, :N_ONLINE, :] = gpu_cost[:, :N_ONLINE, :] * on_rate.unsqueeze(-1)

        # Offline tasks: mode 0=0 kW, modes 1..4 use off_kw_per_gpu[0..3] * g_req
        off_rates = torch.cat([torch.zeros(1, device=device), self.off_kw_per_gpu()], dim=0)  # [5]
        is_off = (task_kind == 2).unsqueeze(-1).float()
        p_hat = p_hat + is_off * gpu_cost * off_rates.view(1, 1, K)

        # Training tasks: mode 0=0 kW, mode 1 uses tr_kw_per_gpu * (4*n_req)
        is_tr = (task_kind == 3).unsqueeze(-1).float()
        p_hat = p_hat + is_tr * gpu_cost * self.tr_kw_per_gpu()

        return p_hat

    def predict_total_kw(
        self,
        active_on_gpus: torch.Tensor,   # [B, 3] ready online GPUs per model
        active_on_b_idx: torch.Tensor,  # [B, 3] long in 0..3
        active_off_gpus: torch.Tensor,  # [B, 4] running offline GPUs per batch 0..3
        active_tr_gpus: torch.Tensor,   # [B] running training GPUs
        active_trans_gpus: torch.Tensor | None = None,  # [B] saving/resuming/loading/draining GPUs
    ) -> torch.Tensor:
        """Predict total facility power P_pod (kW) for self-supervised Huber regression against real meter."""
        on_rates = self.on_kw_per_gpu()  # [3, 4]
        B = active_on_gpus.shape[0]
        idx_m = torch.arange(N_ONLINE, device=active_on_gpus.device).unsqueeze(0).expand(B, N_ONLINE)
        chosen_on_rate = on_rates[idx_m, active_on_b_idx]  # [B, 3]
        p_on = (active_on_gpus * chosen_on_rate).sum(dim=-1)
        p_off = (active_off_gpus * self.off_kw_per_gpu().unsqueeze(0)).sum(dim=-1)
        p_tr = active_tr_gpus * self.tr_kw_per_gpu()
        p_trans = (active_trans_gpus * self.trans_kw_per_gpu()) if active_trans_gpus is not None else 0.0
        return self.base_kw() + p_on + p_off + p_tr + p_trans


class _SetBlock(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        # Guard against all-padded rows
        all_pad = key_padding_mask.all(dim=-1, keepdim=True)
        safe_mask = torch.where(all_pad, torch.zeros_like(key_padding_mask), key_padding_mask)
        a, _ = self.attn(h, h, h, key_padding_mask=safe_mask, need_weights=False)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return x


class HetMCKPActor(nn.Module):
    """
    Layer-5 Actor implementing the exact Plan-A Dual-Head + Unified [N, 5] Het-MCKP architecture.
    """

    def __init__(self, d_model: int = 128):
        super().__init__()
        self.d_model = d_model

        # Stage 1: Global + 8-step memory encoder & Set-Transformer backbone
        self.glob_enc = nn.Sequential(
            nn.Linear(D_GLOB, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.task_enc = nn.Sequential(
            nn.Linear(D_TASK + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.set1 = _SetBlock(d_model, n_heads=4)
        self.set2 = _SetBlock(d_model, n_heads=4)
        self.out_ln = nn.LayerNorm(d_model)

        # Stage 2: Plan-A Heterogeneous Output Heads (Scale-Invariant Per-Node Utility Density!)
        #   Online Head 1 : (3, 4) model-level batch size bypass
        self.online_batch_head = nn.Linear(d_model, N_BATCHES)
        #   Online Head 2a: direct neural replica anchor r_base in [1, 24]
        self.online_anchor_head = nn.Linear(d_model, 1)
        #   Online Head 2b: per-4-GPU priority density + 5-way consolidation preference -> Het-MCKP
        self.online_gpu_head = nn.Linear(d_model, 1)
        self.online_rep_head = nn.Linear(d_model, N_MODES)
        #   Offline Head  : (B, 4) per-4-GPU density for {b8, b32, b64, b128} (OFF anchored at 0)
        self.offline_head = nn.Linear(d_model, N_BATCHES)
        #   Training Head : (A, 1) per-4-GPU density for {ON} (OFF anchored at 0)
        self.training_head = nn.Linear(d_model, 1)
        #   Global Power Budget Head: strictly from global grid/DR/urgency embedding `hg`
        #   (avoids `ht_pool` queued-task correlation bias & `prev_p_budget` autoregressive latching!)
        self.budget_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.budget_head[-1].bias, 0.5)
        nn.init.zeros_(self.online_batch_head.bias)
        nn.init.constant_(self.online_anchor_head.bias, -1.0)
        nn.init.constant_(self.online_gpu_head.bias, 1.5)  # Online naturally starts higher priority than batch
        # Learned neural switching-hysteresis parameters (100% end-to-end differentiable via IFT!):
        #   - stay_bonus_tr : utility inertia for running training jobs (also drives Stage-3b start/keep deadband!)
        #   - stay_bonus_on : mode inertia for keeping current online replica count (eliminates cold-start jitter)
        self.raw_stay_tr = nn.Parameter(torch.tensor(1.0))   # softplus(1.0) ~ 1.31 -> hyst_kw ~ 7.9 kW initial
        self.raw_stay_on = nn.Parameter(torch.tensor(0.8))   # softplus(0.8) ~ 1.17

    def stay_bonus_tr(self) -> torch.Tensor:
        return F.softplus(self.raw_stay_tr)

    def stay_bonus_on(self) -> torch.Tensor:
        return F.softplus(self.raw_stay_on)

    def hyst_margin_kw(self) -> torch.Tensor:
        # Coupled directly to IFT-trained `stay_bonus_tr` so c_churn gradients adapt the deadband end-to-end!
        return (6.0 * self.stay_bonus_tr()).clamp(min=4.0, max=18.0)

    def encode(
        self,
        glob_x: torch.Tensor,     # [B, D_GLOB]
        task_x: torch.Tensor,     # [B, N, D_TASK]
        task_valid: torch.Tensor, # [B, N] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = task_x.shape
        hg = self.glob_enc(glob_x)                                    # [B, D]
        hg_exp = hg.unsqueeze(1).expand(B, N, self.d_model)
        ht = self.task_enc(torch.cat([task_x, hg_exp], dim=-1))       # [B, N, D]
        pad_mask = ~task_valid
        ht = self.set1(ht, pad_mask)
        ht = self.set2(ht, pad_mask)
        ht = self.out_ln(ht)
        return hg, ht

    def raw_heads(
        self,
        glob_x: torch.Tensor,
        task_x: torch.Tensor,
        task_kind: torch.Tensor,  # [B, N] long: 0=pad, 1=online, 2=offline, 3=training
    ) -> dict[str, torch.Tensor]:
        """Compute per-node utility densities, online batch logits, anchor, and global power budget."""
        task_valid = task_kind > 0
        hg, ht = self.encode(glob_x, task_x, task_valid)

        # Online Head 1 (batch 4-way), Head 2a (direct replica anchor 1..24), Head 2b (positive density + mode pref)
        h_on = ht[:, :N_ONLINE, :]                                    # [B, 3, D]
        on_b_logits = 4.0 * torch.tanh(self.online_batch_head(h_on) / 3.0)  # [B, 3, 4]
        on_anchor = 1.0 + 23.0 * torch.sigmoid(self.online_anchor_head(h_on).squeeze(-1))  # [B, 3]
        # Strictly positive per-4-GPU utility densities:
        #   - P_budget controls TOTAL cluster power (binding under UV/DR to shed lowest-u tasks automatically!)
        #   - u_i > 0 controls RELATIVE priority ranking, making idle-GPU starvation deadlocks impossible!
        u_on_gpu = 1.5 + 4.5 * torch.sigmoid(self.online_gpu_head(h_on))    # [B, 3, 1] in (1.5, 6.0)
        u_on_mode = 2.5 * torch.tanh(self.online_rep_head(h_on) / 3.0)      # [B, 3, 5]

        # Offline & Training strictly positive per-4-GPU utility densities (OFF anchored cleanly at 0.0!)
        # Add learned neural running-inertia bonus (`stay_bonus_tr`) to currently running training jobs (`x[..., 13] == 1`)
        u_off = 0.4 + 5.2 * torch.sigmoid(self.offline_head(ht))            # [B, N, 4] in (0.4, 5.6)
        is_running = (task_x[:, :, 13] > 0.5).unsqueeze(-1).float()         # [B, N, 1] status=="running"
        u_tr = 0.3 + 5.2 * torch.sigmoid(self.training_head(ht)) + self.stay_bonus_tr() * is_running

        # Global Power Budget strictly from global grid/DR/urgency context `hg` (zero latch, zero n_tr bias!)
        raw_b = self.budget_head(hg).squeeze(-1)  # [B]
        p_budget = P_IDLE_BASE_KW + (P_MAX_KW - P_IDLE_BASE_KW) * torch.sigmoid(raw_b)
        # Hard physical DR contract cap (from raw `obs.active_cap_kw` & imminent `obs.announced_caps` <= 90s ahead)
        # upper-bounds Het-MCKP's power constraint — identical in spirit to the 128-GPU hardware constraint!
        has_dr_now = glob_x[:, 7] > 0.5
        dr_cap_now = (glob_x[:, 8] * 100.0 - 3.5).clamp(min=P_IDLE_BASE_KW + 1.0)
        has_dr_soon = (glob_x[:, 10] > 0.5) & (glob_x[:, 11] <= (90.0 / 3600.0))
        dr_cap_soon = (glob_x[:, 12] * 100.0 - 3.5).clamp(min=P_IDLE_BASE_KW + 1.0)
        p_budget = torch.where(has_dr_now, torch.minimum(p_budget, dr_cap_now), p_budget)
        p_budget = torch.where(has_dr_soon, torch.minimum(p_budget, dr_cap_soon), p_budget)
        return {
            "u_on_gpu": u_on_gpu,
            "u_on_mode": u_on_mode,
            "u_off": u_off,
            "u_tr": u_tr,
            "on_b_logits": on_b_logits,
            "p_budget": p_budget,
            "on_anchor": on_anchor,
        }

    def build_v_scores(
        self,
        heads: dict[str, torch.Tensor],
        task_kind: torch.Tensor,  # [B, N]
        gpu_cost: torch.Tensor,   # [B, N, 5]
        cur_on_gpus: torch.Tensor | None = None,  # [B, 3] current online GPUs for learned stay-mode inertia
    ) -> torch.Tensor:
        """
        Convert per-4-GPU utility densities into scale-invariant Het-MCKP mode scores `v_all [B, N, 5]`.
        Because `v_{i,m} = u_{i,m} * (gpu_cost_{i,m} / 4.0)`, 64-GPU training jobs, 4-GPU offline jobs,
        and online replicas compete on an EXACT equal per-GPU footing under knapsack dual prices!
        """
        g_scale = gpu_cost / 4.0  # [B, N, 5] in units of 4-GPU nodes
        v_all = torch.zeros_like(gpu_cost)

        # Online slots 0..2: per-node priority * node_count + 5-way consolidation preference + learned stay inertia
        on_stay = 0.0
        if cur_on_gpus is not None:
            is_cur_mode = (torch.abs(gpu_cost[:, :N_ONLINE, :] - cur_on_gpus.unsqueeze(-1)) < 0.5).float()
            on_stay = self.stay_bonus_on() * is_cur_mode
        v_all[:, :N_ONLINE, :] = heads["u_on_gpu"] * g_scale[:, :N_ONLINE, :] + heads["u_on_mode"] + on_stay

        # Offline slots: OFF = 0, active modes 1..4 = u_off * (g_req / 4.0)
        z_off = torch.zeros_like(gpu_cost[:, :, :1])
        v_off = torch.cat([z_off, heads["u_off"] * g_scale[:, :, 1:]], dim=-1)
        is_off = (task_kind == 2).unsqueeze(-1)
        v_all = torch.where(is_off, v_off, v_all)

        # Training slots: OFF = 0, ON = u_tr * (4*n_req / 4.0) = u_tr * n_req!
        z_tr_pad = torch.zeros_like(gpu_cost[:, :, 2:])
        v_tr = torch.cat([z_off, heads["u_tr"] * g_scale[:, :, 1:2], z_tr_pad], dim=-1)
        is_tr = (task_kind == 3).unsqueeze(-1)
        v_all = torch.where(is_tr, v_tr, v_all)
        return v_all

    def forward(
        self,
        glob_x: torch.Tensor,     # [B, D_GLOB]
        task_x: torch.Tensor,     # [B, N, D_TASK]
        task_kind: torch.Tensor,  # [B, N] long
        gpu_cost: torch.Tensor,   # [B, N, 5] exact GPU count per mode
        mode_mask: torch.Tensor,  # [B, N, 5] binary legality mask
        power_net: PowerNet,
        *,
        tau: float = 0.25,
        explore_std: float = 0.0,
        fixed_p_hat: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        heads = self.raw_heads(glob_x, task_x, task_kind)
        on_b_logits = heads["on_b_logits"]
        p_budget = heads["p_budget"]
        on_anchor = heads["on_anchor"]

        if explore_std > 0.0:
            heads = dict(heads)
            heads["u_on_mode"] = heads["u_on_mode"] + explore_std * torch.randn_like(heads["u_on_mode"])
            heads["u_off"] = heads["u_off"] + explore_std * torch.randn_like(heads["u_off"])
            heads["u_tr"] = heads["u_tr"] + explore_std * torch.randn_like(heads["u_tr"])
            on_b_logits = on_b_logits + explore_std * torch.randn_like(on_b_logits)
            p_budget = torch.clamp(p_budget + (explore_std * 24.0) * torch.randn_like(p_budget), P_IDLE_BASE_KW, P_MAX_KW)

        # Recover current online GPUs purely from raw task_x[:, :3, 8] * 64.0 for learned stay-mode inertia
        cur_on_gpus = task_x[:, :N_ONLINE, 8] * 64.0
        v_all = self.build_v_scores(heads, task_kind, gpu_cost, cur_on_gpus=cur_on_gpus)

        # Online Head 1: 4-way batch distribution (bypass 128-GPU knapsack; detached inside PowerNet!)
        on_b_probs = F.softmax(on_b_logits / max(tau, 0.20), dim=-1)  # [B, 3, 4]

        if fixed_p_hat is not None:
            p_hat = fixed_p_hat
        else:
            p_hat = power_net.mode_power_matrix(gpu_cost, task_kind, on_b_probs.detach())
        base_kw = power_net.base_kw().detach()

        # Stage 3: Unified [B, N, 5] Differentiable Het-MCKP with GPU <= 128 & IncPower <= P_budget - base
        A = torch.stack([gpu_cost, p_hat], dim=1)                     # [B, 2, N, 5]
        cap_gpu = torch.full_like(p_budget, 128.0)
        cap_inc_pow = torch.clamp(p_budget - base_kw, min=1.0)
        b_vec = torch.stack([cap_gpu, cap_inc_pow], dim=-1)           # [B, 2]

        y_probs = het_mckp_solve(v_all, A, b_vec, mode_mask, tau=tau) # [B, N, 5]
        return {
            "y_probs": y_probs,
            "on_b_probs": on_b_probs,
            "on_b_logits": on_b_logits,
            "on_anchor": on_anchor,
            "v_scores": v_all,
            "p_budget": p_budget,
            "p_hat": p_hat,
        }


class _SingleSafeCritic(nn.Module):
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.glob_enc = nn.Sequential(
            nn.Linear(D_GLOB + 1 + N_ONLINE * N_BATCHES, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.task_enc = nn.Sequential(
            nn.Linear(D_TASK + N_MODES, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.pool_q = nn.Linear(d_model, 1)
        self.head_r = nn.Sequential(nn.Linear(d_model * 2, 128), nn.GELU(), nn.Linear(128, 1))
        self.head_c = nn.Sequential(nn.Linear(d_model * 2, 128), nn.GELU(), nn.Linear(128, N_COSTS))

    def forward(
        self,
        glob_x: torch.Tensor,     # [B, D_GLOB]
        task_x: torch.Tensor,     # [B, N, D_TASK]
        task_valid: torch.Tensor, # [B, N] bool
        y_probs: torch.Tensor,    # [B, N, 5]
        on_b_probs: torch.Tensor, # [B, 3, 4]
        p_budget: torch.Tensor,   # [B]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = glob_x.shape[0]
        g_in = torch.cat(
            [glob_x, (p_budget / 120.0).unsqueeze(-1), on_b_probs.reshape(B, -1)],
            dim=-1,
        )
        hg = self.glob_enc(g_in)                                      # [B, D]
        ht = self.task_enc(torch.cat([task_x, y_probs], dim=-1))      # [B, N, D]

        logits = self.pool_q(ht).squeeze(-1)                          # [B, N]
        logits = torch.where(task_valid, logits, torch.tensor(-1e9, device=logits.device))
        w = F.softmax(logits, dim=-1).unsqueeze(-1)
        pooled = (ht * w).sum(dim=1)                                  # [B, D]

        feat = torch.cat([hg, pooled], dim=-1)
        qr = self.head_r(feat).squeeze(-1)                            # [B]
        qc = F.softplus(self.head_c(feat))                            # [B, 4] >= 0
        return qr, qc


class TwinSafeCritics(nn.Module):
    """Twin critics: min(Q1_R, Q2_R) for reward, max(Q1_c, Q2_c) for conservative safety costs."""

    def __init__(self, d_model: int = 128):
        super().__init__()
        self.q1 = _SingleSafeCritic(d_model)
        self.q2 = _SingleSafeCritic(d_model)

    def forward(self, glob_x, task_x, task_valid, y_probs, on_b_probs, p_budget):
        r1, c1 = self.q1(glob_x, task_x, task_valid, y_probs, on_b_probs, p_budget)
        r2, c2 = self.q2(glob_x, task_x, task_valid, y_probs, on_b_probs, p_budget)
        return r1, r2, c1, c2
