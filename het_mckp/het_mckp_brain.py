"""
Pluggable Layer-5 Brain: `HetMCKPSafeRLBrain` (inherits strictly from `sim_core.Brain`).

100% pure-physical contract compliance:
- Reads ONLY ultra-pure raw `SimObservation` (ZERO mode flag, ZERO Jacobian, ZERO priors,
  ZERO dwell hints, ZERO violation receipts).
- Maintains its OWN 8-tick grid memory ring buffer, arrival-rate delta, and running-tick
  bookkeeping internally inside the brain.
- Stage 1: Raw obs -> `(glob_x, task_x, task_kind, gpu_cost, mode_mask)`
- Stage 2+3: `HetMCKPActor` (Plan-A Dual Online Heads + Offline 5-way + Training 2-way +
  Global Power Budget + self-supervised `PowerNet` + Differentiable Het-MCKP with IFT)
- Stage 4: Differential Command Compiler -> ordered `list[TaskCommand]`
- Post-step: Pure-physical reward R_t + 4 SafeRL costs c_t^(1..4) computed ONLY from real
  observed grid voltages, DR cap, online TTFT/queue, and task states (ZERO `rejected_cmds`!).
"""
from __future__ import annotations

from collections import deque
import math
import numpy as np
import torch

from sim_core.brain import Brain, EpisodeMeta
from sim_core.environment import SimObservation
from sim_core.task import TaskCommand, VALID_BATCHES

from .model import (
    D_GLOB,
    D_TASK,
    HIST_LEN,
    MAX_TASKS,
    N_BATCHES,
    N_COSTS,
    N_MODES,
    N_ONLINE,
    HetMCKPActor,
    PowerNet,
)

ONLINE_ORDER = ("llama8b", "qwen32b", "llama70b")
ONLINE_CONSOL_SCALES = (0.70, 0.85, 1.00, 1.15, 1.35)
BATCH_TO_IDX = {8: 0, 32: 1, 64: 2, 128: 3}


def build_online_targets(anchor_r: float, cur_rep: int | None = None) -> tuple[list[int], list[float]]:
    """
    Convert neural replica anchor `anchor_r` (in [1, 24]) into 5 concrete physical replica
    consolidation levels `[0.70x, 0.85x, 1.00x, 1.15x, 1.35x]` (deduped, all >= 1).
    When `cur_rep` is provided, guarantees `cur_rep` is always included among the 5 candidate
    modes so learned `stay_bonus_on` cleanly suppresses ±1 rounding chatter!
    """
    base = max(1, min(24, int(round(anchor_r))))
    raw = [
        max(1, min(24, int(round(base * 0.70)))),
        max(1, min(24, int(round(base * 0.85)))),
        base,
        max(1, min(24, max(base + 1, int(round(base * 1.15))))),
        max(1, min(24, max(base + 2, int(round(base * 1.35))))),
    ]
    if cur_rep is not None:
        cr = max(1, min(24, int(cur_rep)))
        if cr not in raw:
            # Replace the closest non-anchor slot with cur_rep so stay-inertia always has an exact option
            rep_idx = min((0, 1, 3, 4), key=lambda i: abs(raw[i] - cr))
            raw[rep_idx] = cr
    chosen_for_tgt: dict[int, int] = {}
    for m_idx in (2, 1, 3, 0, 4):
        if raw[m_idx] not in chosen_for_tgt:
            chosen_for_tgt[raw[m_idx]] = m_idx
    mask = [1.0 if chosen_for_tgt[raw[m_idx]] == m_idx else 0.0 for m_idx in range(N_MODES)]
    return raw, mask
STATUS_TO_IDX = {
    "serving": 0,
    "queued": 1,
    "running": 2,
    "saving": 3,
    "paused": 4,
    "resuming": 5,
    "switching": 6,
}


def _count_free_whole_nodes(free_gpu_ids: tuple[int, ...], n_nodes: int = 32, gpus_per_node: int = 4) -> int:
    counts = [0] * n_nodes
    for g in free_gpu_ids:
        counts[g // gpus_per_node] += 1
    return sum(1 for c in counts if c == gpus_per_node)


def encode_raw_observation(
    obs: SimObservation,
    *,
    hist_ring: deque,
    rates_self: dict[str, float],
    rates_ema_self: dict[str, float],
    run_s_self: dict[str, float],
    last_cmd_s_self: dict[str, float],
    n_nodes: int = 32,
    gpus_per_node: int = 4,
) -> dict:
    """
    Encode ultra-pure raw `SimObservation` + brain-internal memory into fixed-shape tensors:
      - `glob_x`   : [D_GLOB]
      - `task_x`   : [MAX_TASKS, D_TASK]
      - `task_kind`: [MAX_TASKS] int64 (0=pad, 1=online, 2=offline, 3=training)
      - `gpu_cost` : [MAX_TASKS, 5] float32 (exact GPU count per task/mode!)
      - `mode_mask`: [MAX_TASKS, 5] float32 (binary structural legality mask!)
      - `slot_meta`: list of per-slot dicts needed ONLY by Stage-4 Command Compiler
    """
    t_now = float(obs.time_s)
    tod = (t_now % 86400.0) / 86400.0
    ang = 2.0 * math.pi * tod

    has_cap = 1.0 if obs.active_cap_kw is not None else 0.0
    cap_kw = float(obs.active_cap_kw) if obs.active_cap_kw is not None else 0.0
    cap_margin = (obs.pod_power_kw - cap_kw) / 50.0 if has_cap > 0.5 else 0.0

    # Raw DR notices: extract nearest upcoming start countdown purely inside the brain
    upcoming = [c for c in obs.announced_caps if c[0] > t_now]
    if upcoming:
        nxt = min(upcoming, key=lambda x: x[0])
        has_next_dr = 1.0
        nxt_cd = min(1.0, max(0.0, (nxt[0] - t_now) / 3600.0))
        nxt_cap = float(nxt[2]) / 100.0
    else:
        has_next_dr = 0.0
        nxt_cd = 1.0
        nxt_cap = 0.0

    free_gpus = len(obs.free_gpu_ids)
    free_nodes = _count_free_whole_nodes(obs.free_gpu_ids, n_nodes, gpus_per_node)

    # Brain-internal urgency summary computed strictly from raw `obs.tasks` + self-tracked run time
    max_tr_wait_h = 0.0
    max_hi_wait_h = 0.0
    max_off_wait_h = 0.0
    for t in obs.tasks:
        w_h = max(0.0, (t_now - t.arrival_s - run_s_self.get(t.task_id, 0.0)) / 3600.0)
        if t.kind == "training" and t.status != "running":
            if t.priority == "high":
                max_hi_wait_h = max(max_hi_wait_h, w_h)
            else:
                max_tr_wait_h = max(max_tr_wait_h, w_h)
        elif t.kind == "offline":
            max_off_wait_h = max(max_off_wait_h, w_h)

    g_raw = np.array(
        [
            math.sin(ang),
            math.cos(ang),
            obs.pod_power_kw / 100.0,
            (obs.min_pu - 0.95) * 20.0,
            (1.05 - obs.max_pu) * 20.0,
            1.0 if obs.min_pu < 0.95 else 0.0,
            1.0 if obs.max_pu > 1.05 else 0.0,
            has_cap,
            cap_kw / 100.0,
            cap_margin,
            has_next_dr,
            nxt_cd,
            nxt_cap,
            free_gpus / float(n_nodes * gpus_per_node),
            min(2.0, max_tr_wait_h / 24.0),
            min(2.0, max_hi_wait_h / 2.0),
            min(2.0, max_off_wait_h / 1.0),
        ],
        dtype=np.float32,
    )
    # Append brain-internal 8-step grid memory ring (P_pod, V_min, V_max)
    hist_arr = np.zeros((HIST_LEN, 3), dtype=np.float32)
    h_list = list(hist_ring)
    for idx in range(HIST_LEN):
        rec = h_list[idx] if idx < len(h_list) else (obs.pod_power_kw, obs.min_pu, obs.max_pu)
        hist_arr[idx, 0] = rec[0] / 100.0
        hist_arr[idx, 1] = (rec[1] - 0.95) * 20.0
        hist_arr[idx, 2] = (rec[2] - 1.05) * 20.0
    glob_x = np.concatenate([g_raw, hist_arr.reshape(-1)], axis=0)

    # Prepare task slots: slots 0..2 = 3 online models in canonical order; slots 3..47 = batch jobs
    task_x = np.zeros((MAX_TASKS, D_TASK), dtype=np.float32)
    task_kind = np.zeros((MAX_TASKS,), dtype=np.int64)
    gpu_cost = np.zeros((MAX_TASKS, N_MODES), dtype=np.float32)
    mode_mask = np.zeros((MAX_TASKS, N_MODES), dtype=np.float32)
    slot_meta: list[dict | None] = [None] * MAX_TASKS

    ov_by_model = {v.model: v for v in obs.online_views}
    tasks_by_id = {t.task_id: t for t in obs.tasks}

    # ---- Slots 0..2: Online services ----
    for slot_i, model in enumerate(ONLINE_ORDER):
        tid = f"online:{model}"
        t = tasks_by_id[tid]
        ov = ov_by_model[model]
        cur_rep = int(ov.ready + ov.loading)
        cur_b = int(ov.limit)
        b_idx = BATCH_TO_IDX.get(cur_b, 3)

        task_kind[slot_i] = 1
        x = task_x[slot_i]
        x[0] = 1.0                                      # kind=online
        x[3] = 1.0                                      # priority=tier0
        x[6] = 0.0                                      # required_nodes
        x[7] = float(t.required_gpus) / 8.0
        x[8] = float(len(t.gpu_ids)) / 64.0
        x[9] = float(cur_b) / 128.0
        x[10] = float(cur_rep) / 24.0
        x[11 + STATUS_TO_IDX["serving"]] = 1.0          # status one-hot [11..17]
        x[18] = min(2.0, (t_now - last_cmd_s_self.get(tid, -1e9)) / 60.0) if last_cmd_s_self.get(tid, -1e9) > -1e8 else 2.0
        # Online raw gateway counters [19..26]
        x[19] = float(ov.ready) / 24.0
        x[20] = float(ov.loading) / 8.0
        x[21] = float(ov.draining) / 8.0
        x[22] = math.log1p(ov.queued) / 6.0
        x[23] = math.log1p(ov.active) / 6.0
        x[24] = min(5.0, float(ov.oldest_wait_s)) / 2.0
        x[25] = min(40.0, float(rates_self.get(model, 0.0))) / 20.0
        x[26] = min(5.0, float(ov.recent_p95_ttft_s)) / 2.0
        x[27] = min(40.0, float(rates_ema_self.get(model, 0.0))) / 20.0  # Brain-internal 5-min EMA rate!

        # Default placeholder targets around cur_rep (overwritten by neural `on_anchor` during Actor act!)
        targets, m_flags = build_online_targets(max(1, cur_rep), cur_rep=cur_rep)
        for m_idx, tgt_r in enumerate(targets):
            gpu_cost[slot_i, m_idx] = float(tgt_r * t.required_gpus)
            mode_mask[slot_i, m_idx] = m_flags[m_idx]

        slot_meta[slot_i] = {
            "task_id": tid,
            "kind": "online",
            "model": model,
            "cur_rep": cur_rep,
            "cur_batch": cur_b,
            "cur_b_idx": b_idx,
            "targets": targets,
            "required_gpus": int(t.required_gpus),
            "status": "serving",
        }

    # ---- Slots 3..47: Active/waiting offline & training jobs (sorted by active/urgency) ----
    batch_tasks = [t for t in obs.tasks if t.kind in ("offline", "training")]
    # Prioritize running/transitioning tasks first, then high-priority / oldest-arrived waiting tasks
    batch_tasks.sort(
        key=lambda t: (
            0 if t.status in ("running", "saving", "resuming", "switching") else 1,
            0 if t.kind == "offline" else (1 if t.priority == "high" else 2),
            t.arrival_s,
            t.task_id,
        )
    )

    for offset, t in enumerate(batch_tasks[: MAX_TASKS - N_ONLINE]):
        slot_i = N_ONLINE + offset
        is_off = (t.kind == "offline")
        task_kind[slot_i] = 2 if is_off else 3
        x = task_x[slot_i]
        x[1 if is_off else 2] = 1.0
        x[4 if t.priority == "high" else 5] = 1.0
        x[6] = float(t.required_nodes) / 16.0
        x[7] = float(t.required_gpus) / 64.0
        x[8] = float(len(t.gpu_ids)) / 64.0
        x[9] = float(t.batch_size or 0) / 128.0
        x[10] = 0.0
        x[11 + STATUS_TO_IDX.get(t.status, 1)] = 1.0
        age_s = max(0.0, t_now - t.arrival_s)
        est_run = run_s_self.get(t.task_id, 0.0)
        est_wait = max(0.0, age_s - est_run)
        x[18] = min(2.0, (t_now - last_cmd_s_self.get(t.task_id, -1e9)) / 60.0) if last_cmd_s_self.get(t.task_id, -1e9) > -1e8 else 2.0
        x[19] = min(48.0, age_s / 3600.0) / 24.0
        x[20] = min(48.0, est_run / 3600.0) / 24.0
        x[21] = min(48.0, est_wait / 3600.0) / 24.0
        x[22] = min(2.0, est_wait / 3600.0) if is_off else 0.0  # Offline 60-min SLA urgency cue (self-computed from t_now - arrival_s!)
        x[23] = float(free_nodes >= t.required_nodes) if not is_off else float(free_gpus >= t.required_gpus)

        # Structural type legality ONLY (training 2 modes, offline 5 modes; NO hidden dwell cheat!)
        if is_off:
            gpu_cost[slot_i, 0] = 0.0
            gpu_cost[slot_i, 1:] = float(t.required_gpus)
            mode_mask[slot_i, :] = 1.0
        else:
            gpu_cost[slot_i, 0] = 0.0
            gpu_cost[slot_i, 1] = float(t.required_gpus)
            mode_mask[slot_i, 0] = 1.0
            mode_mask[slot_i, 1] = 1.0

        slot_meta[slot_i] = {
            "task_id": t.task_id,
            "kind": t.kind,
            "model": t.model,
            "priority": t.priority,
            "status": t.status,
            "cur_batch": int(t.batch_size) if t.batch_size is not None else None,
            "required_gpus": int(t.required_gpus),
            "required_nodes": int(t.required_nodes),
        }

    # Summarize currently active GPUs cleanly separated into READY/RUNNING vs TRANSITION (saving/resuming/loading/draining)
    # so self-supervised PowerNet NEVER confuses 150 W/GPU checkpointing with 650 W/GPU active training!
    act_on_gpus = np.zeros((N_ONLINE,), dtype=np.float32)
    act_on_b_idx = np.full((N_ONLINE,), 3, dtype=np.int64)
    act_trans_gpus = 0.0
    for si, model in enumerate(ONLINE_ORDER):
        ov = ov_by_model[model]
        act_on_gpus[si] = float(ov.ready * ov.gpus_per_replica)
        act_on_b_idx[si] = BATCH_TO_IDX.get(int(ov.limit), 3)
        act_trans_gpus += float((ov.loading + ov.draining) * ov.gpus_per_replica)

    act_off_gpus = np.zeros((N_BATCHES,), dtype=np.float32)
    act_tr_gpus = 0.0
    for t in obs.tasks:
        if t.kind == "offline" and len(t.gpu_ids) > 0:
            if t.status == "running":
                bi = BATCH_TO_IDX.get(int(t.batch_size or 128), 3)
                act_off_gpus[bi] += float(len(t.gpu_ids))
            else:
                act_trans_gpus += float(len(t.gpu_ids))
        elif t.kind == "training" and len(t.gpu_ids) > 0:
            if t.status == "running":
                act_tr_gpus += float(len(t.gpu_ids))
            else:
                act_trans_gpus += float(len(t.gpu_ids))

    return {
        "glob_x": glob_x,
        "task_x": task_x,
        "task_kind": task_kind,
        "gpu_cost": gpu_cost,
        "mode_mask": mode_mask,
        "slot_meta": slot_meta,
        "act_on_gpus": act_on_gpus,
        "act_on_b_idx": act_on_b_idx,
        "act_off_gpus": act_off_gpus,
        "act_tr_gpus": np.float32(act_tr_gpus),
        "act_trans_gpus": np.float32(act_trans_gpus),
    }


def compute_pure_physical_reward_and_costs(
    prev_obs: SimObservation,
    next_obs: SimObservation,
    dt_s: float = 30.0,
) -> tuple[float, np.ndarray]:
    """
    100% pure-physical step reward R_t and 5 SafeRL costs c_t^(1..5) — ZERO `rejected_cmds`!
    Costs: [0: grid, 1: online, 2: train, 3: offline, 4: churn/transition]
    Explicitly penalizes pure-physical checkpoint transitions (`saving`/`resuming`), online cold-starts
    (`loading`/`draining`), and newly triggered pauses observed strictly from raw `prev_obs -> next_obs`!
    """
    v_min = float(next_obs.min_pu)
    v_max = float(next_obs.max_pu)
    p_now = float(next_obs.pod_power_kw)
    p_prev = float(prev_obs.pod_power_kw)
    t_now = float(next_obs.time_s)

    uv_margin = max(0.0, 0.953 - v_min)
    ov_margin = max(0.0, v_max - 1.047)
    dr_ex = max(0.0, p_now - float(next_obs.active_cap_kw)) if next_obs.active_cap_kw is not None else 0.0
    ramp = abs(p_now - p_prev)

    # Pure-physical online latency, queue & batch-saturation pressure
    c_online = 0.0
    on_trans_gpus = 0.0
    for v in next_obs.online_views:
        cap_slots = max(1.0, float(v.ready) * float(v.limit))
        util_cap = float(v.active) / cap_slots
        c_online += (
            max(0.0, float(v.recent_p95_ttft_s) - 0.90)
            + 1.5 * max(0.0, float(v.oldest_wait_s) - 0.30)
            + 0.25 * math.log1p(v.queued)
            + 0.45 * max(0.0, util_cap - 0.85)
        )
        on_trans_gpus += float((v.loading + v.draining) * v.gpus_per_replica)

    # Pure-physical switching & checkpoint churn detected strictly from raw prev_obs -> next_obs states!
    prev_status = {t.task_id: t.status for t in prev_obs.tasks}
    prev_on_rep = {v.model: int(v.ready + v.loading) for v in prev_obs.online_views}
    on_rep_changes = sum(abs(int(v.ready + v.loading) - prev_on_rep.get(v.model, int(v.ready + v.loading))) for v in next_obs.online_views)
    tr_trans_gpus = 0.0
    n_new_pauses = 0
    for t in next_obs.tasks:
        ps = prev_status.get(t.task_id)
        if t.kind == "training":
            if t.status in ("saving", "resuming"):
                tr_trans_gpus += float(len(t.gpu_ids))
            if ps == "running" and t.status == "saving":
                n_new_pauses += 1
        elif t.kind == "offline":
            if ps == "running" and t.status == "paused":
                n_new_pauses += 1

    c_churn = min(3.0, 0.030 * tr_trans_gpus + 0.040 * on_trans_gpus + 0.45 * n_new_pauses + 0.15 * on_rep_changes)

    # Pure-physical age-aware training SLA constraint (ONLY charges hard cost c_train when a job
    # approaches its SLA: high-priority > 0.75h or normal > 12h, so normal flexible jobs < 12h
    # are free to shift away from UV peaks without causing lam_train to overpower lam_grid!)
    c_train = 0.0
    tr_wait_pen = 0.0
    for t in next_obs.tasks:
        if t.kind == "training" and t.status != "running":
            age_h = max(0.0, (t_now - t.arrival_s) / 3600.0)
            tr_wait_pen += (2.0 if t.priority == "high" else 0.35) * (dt_s / 3600.0)
            if t.priority == "high" and age_h > 0.75:
                c_train += (2.5 + 8.0 * (age_h - 0.75)) * (dt_s / 3600.0)
            elif t.priority != "high" and age_h > 12.0:
                c_train += (0.8 + 2.5 * (age_h - 12.0)) * (dt_s / 3600.0)

    # Pure-physical offline deadline pressure (approaching 60-min hard gate)
    c_offline = sum(
        max(0.0, (t_now - t.arrival_s) - 1200.0) / 3600.0
        for t in next_obs.tasks
        if t.kind == "offline"
    )

    batch_run_gpus = sum(
        len(t.gpu_ids) for t in next_obs.tasks if t.kind in ("offline", "training") and t.status == "running"
    )

    # Dense pure-physical reward (grid voltage + DR dominate UV ticks; throughput dominates safe ticks!)
    raw_reward = (
        -(110.0 * uv_margin + 65.0 * ov_margin)
        - 0.20 * dr_ex
        - 0.004 * ramp
        - 1.3 * min(c_online, 3.0)
        - 0.45 * min(tr_wait_pen, 1.5)
        - 1.0 * min(c_train, 2.0)
        - 1.5 * min(c_offline, 2.0)
        - 0.85 * c_churn
        + 0.65 * (batch_run_gpus / 128.0)
        - 0.05 * (p_now / 100.0)
    )
    reward = float(np.clip(raw_reward, -5.0, 2.0))

    # 5 pure-physical SafeRL constraint costs (calibrated to comparable per-step scales!)
    c_grid = min(
        2.0,
        3.0 * (max(0.0, 0.95 - v_min) * dt_s + max(0.0, v_max - 1.05) * dt_s) + 60.0 * dr_ex * (dt_s / 3600.0),
    )
    costs = np.array([c_grid, min(c_online, 3.0), min(c_train, 2.0), min(c_offline, 2.0), c_churn], dtype=np.float32)
    return reward, costs


def compile_modes_to_commands(
    chosen_modes: np.ndarray,      # [MAX_TASKS] int in 0..4
    chosen_on_b_idx: np.ndarray,   # [3] int in 0..3
    slot_meta: list[dict | None],
    y_probs: np.ndarray | None = None,
) -> list[TaskCommand]:
    """
    Stage-4 Differential Command Compiler:
    Converts discrete selected target modes into ordered `list[TaskCommand]` (no-ops omitted!).
    Order: [offline pause, online scale-down] -> [training pause] -> [online/offline set_batch]
           -> [online scale-up, offline/training start (sorted by descending actor confidence)].
    """
    off_pauses: list[TaskCommand] = []
    on_downs: list[TaskCommand] = []
    tr_pauses: list[TaskCommand] = []
    set_batches: list[TaskCommand] = []
    on_ups: list[TaskCommand] = []
    starts_scored: list[tuple[float, TaskCommand]] = []

    for si, meta in enumerate(slot_meta):
        if meta is None:
            continue
        m = int(chosen_modes[si])
        tid = meta["task_id"]
        kind = meta["kind"]
        conf = float(y_probs[si, m]) if y_probs is not None else 1.0

        if kind == "online":
            # Head 2: replica scale
            tgt_rep = int(meta["targets"][m])
            cur_rep = int(meta["cur_rep"])
            if tgt_rep < cur_rep:
                on_downs.append(TaskCommand(tid, action="scale_replicas", target_replicas=tgt_rep))
            elif tgt_rep > cur_rep:
                on_ups.append(TaskCommand(tid, action="scale_replicas", target_replicas=tgt_rep))

            # Head 1: model-level batch size (4-way bypass!)
            tgt_b = int(VALID_BATCHES[int(chosen_on_b_idx[si])])
            if tgt_b != int(meta["cur_batch"]):
                set_batches.append(TaskCommand(tid, action="set_batch", batch_size=tgt_b))

        elif kind == "offline":
            st = meta["status"]
            if m == 0:
                if st == "running":
                    off_pauses.append(TaskCommand(tid, action="pause"))
            else:
                tgt_b = int(VALID_BATCHES[m - 1])
                if st in ("queued", "paused"):
                    starts_scored.append((1.0 + conf, TaskCommand(tid, action="start", batch_size=tgt_b)))
                elif st == "running" and tgt_b != meta["cur_batch"]:
                    set_batches.append(TaskCommand(tid, action="set_batch", batch_size=tgt_b))

        elif kind == "training":
            st = meta["status"]
            if m == 0:
                if st == "running":
                    tr_pauses.append(TaskCommand(tid, action="pause"))
            elif m == 1:
                if st in ("queued", "paused"):
                    starts_scored.append((conf, TaskCommand(tid, action="start")))

    starts_scored.sort(key=lambda x: -x[0])
    starts = [c for _, c in starts_scored]
    return off_pauses + on_downs + tr_pauses + set_batches + on_ups + starts


def commands_to_target_modes(
    cmds: list[TaskCommand],
    slot_meta: list[dict | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Map an arbitrary teacher/exploratory command list back into `(target_modes [N], target_on_b_idx [3])`."""
    modes = np.zeros((MAX_TASKS,), dtype=np.int64)
    on_b_idx = np.full((N_ONLINE,), 3, dtype=np.int64)
    cmd_by_tid_act = {(c.task_id, c.action): c for c in cmds}

    for si, meta in enumerate(slot_meta):
        if meta is None:
            continue
        tid = meta["task_id"]
        kind = meta["kind"]
        if kind == "online":
            cur_rep = int(meta["cur_rep"])
            c_sc = cmd_by_tid_act.get((tid, "scale_replicas"))
            tgt_rep = int(c_sc.target_replicas) if (c_sc and c_sc.target_replicas is not None) else max(1, cur_rep)
            # Pick closest mode index among targets
            targets = meta["targets"]
            modes[si] = int(min(range(N_MODES), key=lambda k: (abs(targets[k] - tgt_rep), abs(k - 2))))
            c_b = cmd_by_tid_act.get((tid, "set_batch"))
            tgt_b = int(c_b.batch_size) if (c_b and c_b.batch_size in BATCH_TO_IDX) else int(meta["cur_batch"])
            on_b_idx[si] = BATCH_TO_IDX[tgt_b]
        elif kind == "offline":
            st = meta["status"]
            cur_b = int(meta["cur_batch"] or 128)
            if (tid, "pause") in cmd_by_tid_act:
                modes[si] = 0
            elif (tid, "start") in cmd_by_tid_act:
                c = cmd_by_tid_act[(tid, "start")]
                modes[si] = 1 + BATCH_TO_IDX.get(int(c.batch_size or 128), 3)
            elif (tid, "set_batch") in cmd_by_tid_act:
                c = cmd_by_tid_act[(tid, "set_batch")]
                modes[si] = 1 + BATCH_TO_IDX.get(int(c.batch_size or cur_b), 3)
            else:
                modes[si] = (1 + BATCH_TO_IDX.get(cur_b, 3)) if st in ("running", "switching", "resuming") else 0
        elif kind == "training":
            st = meta["status"]
            if (tid, "pause") in cmd_by_tid_act:
                modes[si] = 0
            elif (tid, "start") in cmd_by_tid_act:
                modes[si] = 1
            else:
                modes[si] = 1 if st in ("running", "resuming") else 0
    return modes, on_b_idx


class HetMCKPSafeRLBrain(Brain):
    """
    Production & Training Pluggable Brain for `HetMCKP-SafeRL`.
    Works identically in evaluation (deterministic `explore_std=0`) and live training rollouts!
    """

    name = "HetMCKP-SafeRL"

    def __init__(
        self,
        actor: HetMCKPActor,
        power_net: PowerNet,
        *,
        device: str = "cpu",
        tau: float = 0.20,
        explore_std: float = 0.0,
        sample_actions: bool = False,
        record_transitions: bool = False,
        teacher_brain: Brain | None = None,
        teacher_prob: float = 0.0,
        is_safe_demo: bool = False,
        batch_explore_prob: float = 0.0,
        seed: int = 0,
        name: str = "HetMCKP-SafeRL",
    ):
        self.name = name
        self.actor = actor
        self.power_net = power_net
        self.device = torch.device(device)
        self.tau = float(tau)
        self.explore_std = float(explore_std)
        self.sample_actions = bool(sample_actions)
        self.record_transitions = bool(record_transitions)
        self.teacher_brain = teacher_brain
        self.teacher_prob = float(teacher_prob)
        self.is_safe_demo = bool(is_safe_demo)
        self.batch_explore_prob = float(batch_explore_prob)
        self.rng = np.random.default_rng(seed)

        self.dt_s: float = 30.0
        self.n_nodes: int = 32
        self.gpus_per_node: int = 4
        self.hist_ring: deque = deque(maxlen=HIST_LEN)
        self._prev_arrived: dict[str, int] = {}
        self._rates_ema: dict[str, float] = {}
        self._prev_time_s: float | None = None
        self._run_s_self: dict[str, float] = {}
        self._last_cmd_s_self: dict[str, float] = {}
        self._prev_p_budget: float = 95.0
        self._anchor_ema: np.ndarray | None = None
        self._burst_left: int = 0
        self._burst_model: int = 0
        self._burst_batch: int = 128

        self._pending: dict | None = None
        self.transitions: list[dict] = []
        self.online_batch_counts: dict[int, int] = {b: 0 for b in VALID_BATCHES}

    def reset(self, meta: EpisodeMeta) -> None:
        super().reset(meta)
        self.dt_s = float(meta.dt_s)
        self.n_nodes = meta.n_nodes
        self.gpus_per_node = meta.gpus_per_node
        self.hist_ring.clear()
        self._prev_arrived.clear()
        self._rates_ema.clear()
        self._prev_time_s = None
        self._run_s_self.clear()
        self._last_cmd_s_self.clear()
        self._prev_p_budget = 95.0
        self._anchor_ema = None
        self._burst_left = 0
        self._burst_model = 0
        self._burst_batch = 128
        self._pending = None
        self.transitions.clear()
        self.online_batch_counts = {b: 0 for b in VALID_BATCHES}
        if self.teacher_brain is not None:
            self.teacher_brain.reset(meta)

    def _update_memory(self, obs: SimObservation) -> tuple[dict[str, float], dict[str, float]]:
        dt = max(obs.time_s - self._prev_time_s, 1.0) if self._prev_time_s is not None else self.dt_s
        rates: dict[str, float] = {}
        for v in obs.online_views:
            prev = self._prev_arrived.get(v.model, 0)
            r = max(0.0, (v.arrived - prev) / dt) if self._prev_time_s is not None else 0.0
            rates[v.model] = r
            self._prev_arrived[v.model] = v.arrived
            # Brain-internal 5-min EMA smoothing (alpha=0.18 at dt=30s) removes 30s Poisson arrival jitter!
            if v.model not in self._rates_ema or self._prev_time_s is None:
                self._rates_ema[v.model] = r
            else:
                self._rates_ema[v.model] = 0.82 * self._rates_ema[v.model] + 0.18 * r
            self.online_batch_counts[int(v.limit)] = self.online_batch_counts.get(int(v.limit), 0) + 1
        if self._prev_time_s is not None:
            for t in obs.tasks:
                if t.status == "running":
                    self._run_s_self[t.task_id] = self._run_s_self.get(t.task_id, 0.0) + dt
        self._prev_time_s = obs.time_s
        self.hist_ring.append((float(obs.pod_power_kw), float(obs.min_pu), float(obs.max_pu)))
        return rates, dict(self._rates_ema)

    def act(self, obs: SimObservation) -> list[TaskCommand]:
        rates, rates_ema = self._update_memory(obs)
        enc = encode_raw_observation(
            obs,
            hist_ring=self.hist_ring,
            rates_self=rates,
            rates_ema_self=rates_ema,
            run_s_self=self._run_s_self,
            last_cmd_s_self=self._last_cmd_s_self,
            n_nodes=self.n_nodes,
            gpus_per_node=self.gpus_per_node,
        )

        # Optional exploratory teacher rollout ONLY during initial historical warmstart!
        use_teacher = (self.teacher_brain is not None) and (self.rng.random() < self.teacher_prob)
        if use_teacher:
            cmds = list(self.teacher_brain.act(obs))
            # UNBIASED sustained 10-tick online batch exploration (NO calm-state selection bias!)
            # so Critics learn true causal TTFT/queue vs power tradeoffs across ALL load regimes!
            if self.batch_explore_prob > 0.0:
                if self._burst_left > 0:
                    self._burst_left -= 1
                    tid_b = f"online:{ONLINE_ORDER[self._burst_model]}"
                    cmds = [c for c in cmds if not (c.task_id == tid_b and c.action == "set_batch")]
                    cmds.append(TaskCommand(tid_b, action="set_batch", batch_size=self._burst_batch))
                elif self.rng.random() < self.batch_explore_prob:
                    self._burst_model = int(self.rng.integers(0, N_ONLINE))
                    self._burst_batch = int(VALID_BATCHES[int(self.rng.integers(0, N_BATCHES))])
                    self._burst_left = 9  # 10 consecutive ticks = 5 minutes sustained batch!
                    tid_b = f"online:{ONLINE_ORDER[self._burst_model]}"
                    cmds = [c for c in cmds if not (c.task_id == tid_b and c.action == "set_batch")]
                    cmds.append(TaskCommand(tid_b, action="set_batch", batch_size=self._burst_batch))

            # Record teacher's exact desired replica counts as dense anchor supervision `on_anchor_tgt`!
            cmd_map = {(c.task_id, c.action): c for c in cmds}
            on_anchor_tgt = np.ones((N_ONLINE,), dtype=np.float32)
            for si in range(N_ONLINE):
                meta = enc["slot_meta"][si]
                c_sc = cmd_map.get((meta["task_id"], "scale_replicas"))
                tgt_r = int(c_sc.target_replicas) if (c_sc and c_sc.target_replicas is not None) else max(1, int(meta["cur_rep"]))
                on_anchor_tgt[si] = float(tgt_r)
                tgts, m_flags = build_online_targets(tgt_r, cur_rep=int(meta["cur_rep"]))
                meta["targets"] = tgts
                for mi in range(N_MODES):
                    enc["gpu_cost"][si, mi] = float(tgts[mi] * meta["required_gpus"])
                    enc["mode_mask"][si, mi] = m_flags[mi]

            chosen_modes, chosen_on_b = commands_to_target_modes(cmds, enc["slot_meta"])
            y_act = np.zeros((MAX_TASKS, N_MODES), dtype=np.float32)
            for si, m_i in enumerate(chosen_modes):
                if enc["task_kind"][si] > 0:
                    y_act[si, m_i] = 1.0
            b_act = np.zeros((N_ONLINE, N_BATCHES), dtype=np.float32)
            for k in range(N_ONLINE):
                b_act[k, chosen_on_b[k]] = 1.0
            p_bud = float(np.clip(obs.pod_power_kw + (6.0 if obs.min_pu >= 0.955 else 0.0), 25.0, 120.0))
        else:
            with torch.no_grad():
                gx = torch.from_numpy(enc["glob_x"]).unsqueeze(0).to(self.device)
                tx = torch.from_numpy(enc["task_x"]).unsqueeze(0).to(self.device)
                tk = torch.from_numpy(enc["task_kind"]).unsqueeze(0).to(self.device)
                # First compute neural replica anchor `on_anchor` from raw obs with asymmetric EMA smoothing
                # (fast scale-up on queue/wait pressure, smooth scale-down to eliminate ±1 cold-start chatter!)
                heads = self.actor.raw_heads(gx, tx, tk)
                anc_raw = heads["on_anchor"][0].cpu().numpy().astype(np.float32)
                if self._anchor_ema is None:
                    anc_np = anc_raw.copy()
                else:
                    ov_map = {v.model: v for v in obs.online_views}
                    anc_np = np.empty_like(anc_raw)
                    for si, mdl in enumerate(ONLINE_ORDER):
                        ov = ov_map[mdl]
                        # Scale up immediately if latency/queue builds; smooth gently when calm!
                        if anc_raw[si] > self._anchor_ema[si] and (ov.queued > 0 or ov.oldest_wait_s > 0.25 or ov.recent_p95_ttft_s > 1.0):
                            anc_np[si] = anc_raw[si]
                        else:
                            anc_np[si] = 0.72 * self._anchor_ema[si] + 0.28 * anc_raw[si]
                self._anchor_ema = anc_np.copy()
                on_anchor_tgt = anc_np.astype(np.float32)
                for si in range(N_ONLINE):
                    meta = enc["slot_meta"][si]
                    tgts, m_flags = build_online_targets(float(anc_np[si]), cur_rep=int(meta["cur_rep"]))
                    meta["targets"] = tgts
                    for mi in range(N_MODES):
                        enc["gpu_cost"][si, mi] = float(tgts[mi] * meta["required_gpus"])
                        enc["mode_mask"][si, mi] = m_flags[mi]

                gc = torch.from_numpy(enc["gpu_cost"]).unsqueeze(0).to(self.device)
                mm = torch.from_numpy(enc["mode_mask"]).unsqueeze(0).to(self.device)
                out = self.actor(
                    gx, tx, tk, gc, mm, self.power_net,
                    tau=self.tau, explore_std=self.explore_std,
                )
                y_np = out["y_probs"][0].cpu().numpy()        # [MAX_TASKS, 5]
                b_np = out["on_b_probs"][0].cpu().numpy()     # [3, 4]
                v_np = out["v_scores"][0].cpu().numpy()       # [MAX_TASKS, 5]
                p_hat_np = out["p_hat"][0].cpu().numpy()      # [MAX_TASKS, 5]
                p_bud = float(out["p_budget"][0].cpu().item())
                base_kw = float(self.power_net.base_kw().item())
                hyst_kw = float(self.actor.hyst_margin_kw().item())

            # Stage 3b: Hysteresis-Aware Priority-Guided Discrete Knapsack Rounding
            #   1) Online slots 0..2 reserve their selected consolidation replicas first.
            #   2) In-flight checkpoint/transition tasks (`saving`/`resuming`/`switching`) keep their physical GPUs
            #      (prevents over-allocating GPUs on top of in-flight checkpointing!).
            #   3) Remaining batch tasks pack in descending Actor priority (`y_prob`, tie-broken by `v/gpu`),
            #      using the Actor's learned `hyst_kw` deadband (starting a paused/queued training job requires
            #      `rem_pow >= p_i + hyst_kw`, while keeping an already-running job requires `rem_pow >= p_i - 0.5*hyst_kw`)
            #      — mathematically eliminating `resuming -> instant pause -> saving` ping-pong loops!
            chosen_modes = np.zeros((MAX_TASKS,), dtype=np.int64)
            rem_gpu = float(self.n_nodes * self.gpus_per_node)
            rem_pow = max(1.0, p_bud - base_kw)

            for si in range(N_ONLINE):
                probs = y_np[si] * enc["mode_mask"][si]
                s_p = probs.sum()
                if s_p <= 1e-12:
                    valid_idx = np.flatnonzero(enc["mode_mask"][si] > 0.5)
                    m_on = int(valid_idx[0]) if len(valid_idx) else 2
                elif self.sample_actions:
                    m_on = int(self.rng.choice(N_MODES, p=probs / s_p))
                else:
                    m_on = int(np.argmax(probs))
                chosen_modes[si] = m_on
                rem_gpu -= float(enc["gpu_cost"][si, m_on])
                rem_pow -= float(p_hat_np[si, m_on])

            # Reserve GPUs & steady-state power of tasks currently in `resuming`/`switching` so a resuming
            # training job is never immediately paused on the tick it finishes checkpoint restore!
            # Non-preemptive packing tiers eliminate musical-chairs preemption between equal-tier normal training jobs:
            #   Tier 0: Online services + in-flight saving/resuming/switching tasks (already reserved above)
            #   Tier 1: Urgent offline & high-priority training jobs (running or waiting)
            #   Tier 2: Already-RUNNING normal training jobs (only paused if rem_gpu or rem_pow is exceeded!)
            #   Tier 3: QUEUED/PAUSED normal training jobs (packed into remaining rem_gpu & rem_pow - hyst_kw)
            trans_kw_rate = float(self.power_net.trans_kw_per_gpu().item())
            batch_cands: list[tuple[int, float, int, int]] = []
            for si in range(N_ONLINE, MAX_TASKS):
                tk_i = int(enc["task_kind"][si])
                meta = enc["slot_meta"][si]
                if tk_i == 0 or meta is None:
                    continue
                st = meta["status"]
                if st == "resuming":
                    m_res = 1 if tk_i == 3 else (1 + BATCH_TO_IDX.get(int(meta["cur_batch"] or 128), 3))
                    chosen_modes[si] = m_res
                    rem_gpu -= float(enc["gpu_cost"][si, m_res])
                    rem_pow -= float(p_hat_np[si, m_res])
                    continue
                if st == "saving":
                    chosen_modes[si] = 0
                    rem_gpu -= float(meta["required_gpus"])
                    rem_pow -= float(meta["required_gpus"]) * trans_kw_rate
                    continue
                if st == "switching":
                    m_sw = 1 + BATCH_TO_IDX.get(int(meta["cur_batch"] or 128), 3)
                    chosen_modes[si] = m_sw
                    rem_gpu -= float(enc["gpu_cost"][si, m_sw])
                    rem_pow -= float(p_hat_np[si, m_sw])
                    continue

                if tk_i == 3:
                    m_best = 1
                else:
                    act_p = y_np[si, 1:] * enc["mode_mask"][si, 1:]
                    m_best = 1 + int(np.argmax(act_p))
                g_i = max(float(enc["gpu_cost"][si, m_best]), 1.0)
                u_dens = float(v_np[si, m_best]) / g_i
                score = float(y_np[si, m_best]) + 0.05 * u_dens
                if self.sample_actions:
                    score += float(self.rng.normal(0.0, 0.08))

                is_urgent = (tk_i == 2) or (meta.get("priority") == "high")
                if is_urgent:
                    tier = 1
                elif st == "running":
                    tier = 2
                else:
                    tier = 3
                batch_cands.append((tier, -score, si, m_best))

            batch_cands.sort(key=lambda x: (x[0], x[1]))
            for _, _, si, m_best in batch_cands:
                meta = enc["slot_meta"][si]
                tk_i = int(enc["task_kind"][si])
                g_i = float(enc["gpu_cost"][si, m_best])
                p_i = float(p_hat_np[si, m_best])
                is_run = (meta["status"] == "running")
                if tk_i == 3:
                    # Learned hysteresis deadband on training start vs keep (zero grace during active/imminent DR!)
                    dr_imminent = (obs.active_cap_kw is not None) or any(
                        0.0 < (c[0] - obs.time_s) <= 90.0 for c in obs.announced_caps
                    )
                    keep_grace = 0.0 if dr_imminent else (0.5 * hyst_kw)
                    req_pow = (p_i - keep_grace) if is_run else (p_i + hyst_kw)
                else:
                    req_pow = p_i
                if g_i <= rem_gpu + 1e-6 and req_pow <= rem_pow + 1e-6:
                    chosen_modes[si] = m_best
                    rem_gpu -= g_i
                    rem_pow -= p_i
                elif tk_i == 2 and g_i <= rem_gpu + 1e-6:
                    for m_alt in (1, 2, 3):
                        p_alt = float(p_hat_np[si, m_alt])
                        if p_alt <= rem_pow + 1e-6:
                            chosen_modes[si] = m_alt
                            rem_gpu -= g_i
                            rem_pow -= p_alt
                            break

            chosen_on_b = np.zeros((N_ONLINE,), dtype=np.int64)
            for k in range(N_ONLINE):
                if self.sample_actions:
                    bp = b_np[k] / max(b_np[k].sum(), 1e-12)
                    chosen_on_b[k] = int(self.rng.choice(N_BATCHES, p=bp))
                else:
                    chosen_on_b[k] = int(np.argmax(b_np[k]))

            cmds = compile_modes_to_commands(chosen_modes, chosen_on_b, enc["slot_meta"], y_probs=y_np)
            # Record actually executed discrete modes in y_act for accurate Critic credit assignment!
            y_act = np.zeros((MAX_TASKS, N_MODES), dtype=np.float32)
            for si in range(MAX_TASKS):
                if enc["task_kind"][si] > 0:
                    y_act[si, int(chosen_modes[si])] = 1.0
            b_act = b_np.astype(np.float32)

        self._prev_p_budget = float(p_bud)

        for c in cmds:
            if c.action != "keep":
                self._last_cmd_s_self[c.task_id] = obs.time_s

        if self.record_transitions:
            self._pending = {
                "prev_obs": obs,
                "enc": enc,
                "y_act": y_act,
                "b_act": b_act,
                "p_bud": np.float32(p_bud),
                "chosen_modes": chosen_modes.astype(np.int64),
                "chosen_on_b": chosen_on_b.astype(np.int64),
                "on_anchor_tgt": on_anchor_tgt.astype(np.float32),
                "is_teacher": bool(use_teacher and self.is_safe_demo),
                "used_teacher_act": bool(use_teacher),
            }
        return cmds

    def on_step_end(self, next_obs: SimObservation, step_row: dict) -> None:
        if not self.record_transitions or self._pending is None:
            return
        pend = self._pending
        self._pending = None
        prev_obs = pend["prev_obs"]
        reward, costs = compute_pure_physical_reward_and_costs(prev_obs, next_obs, dt_s=self.dt_s)

        # For heuristic teacher steps, align `chosen_modes`, `y_act`, `bc_weight_mask`, and `p_bud`
        # with the TRUE physical intent:
        #   - If teacher tried `start` and it actually started -> positive label (`weight=6.0`)
        #   - If teacher tried `start` and sim_core skipped ONLY because GPUs were full -> MASK OUT (`weight=0.0`,
        #     so we NEVER falsely teach `queued -> OFF`!)
        #   - If teacher deliberately withheld `start` (grid stress) or sent `pause` -> `mode=0` (`weight=1.0`)
        chosen_modes = pend["chosen_modes"].copy()
        y_act = pend["y_act"].copy()
        bc_slot_w = (pend["enc"]["task_kind"] > 0).astype(np.float32)
        p_bud = float(pend["p_bud"])
        if pend.get("used_teacher_act", False):
            next_by_id = {t.task_id: t for t in next_obs.tasks}
            enc = pend["enc"]
            held_slots: list[int] = []
            for si in range(N_ONLINE, MAX_TASKS):
                meta = enc["slot_meta"][si]
                if meta is None:
                    continue
                if meta["status"] in ("queued", "paused"):
                    if chosen_modes[si] > 0:
                        nt = next_by_id.get(meta["task_id"])
                        if nt is not None and nt.status in ("queued", "paused"):
                            # GPU pool was full -> silently skipped; keep y_act OFF for critic, mask out from BC!
                            chosen_modes[si] = 0
                            y_act[si, :] = 0.0
                            y_act[si, 0] = 1.0
                            bc_slot_w[si] = 0.0
                        else:
                            # Actual START transition -> strong positive weight!
                            bc_slot_w[si] = 6.0
                    else:
                        held_slots.append(si)
                elif meta["status"] == "running":
                    bc_slot_w[si] = 2.0 if chosen_modes[si] > 0 else 6.0
            # Normalize held-back queued slots so 35 queued jobs on a UV tick sum to total weight <= 1.0!
            if held_slots:
                w_held = 1.0 / float(len(held_slots))
                for si in held_slots:
                    bc_slot_w[si] = w_held

            # Physical power budget target aligned with grid voltage, DR cap & urgent SLA protection:
            #   - Never artificially clamp below teacher's actual power when urgent/aged jobs are running (fixes OODa!)
            if next_obs.active_cap_kw is not None:
                p_bud = float(np.clip(float(next_obs.active_cap_kw) - 2.0, 22.0, 120.0))
            elif next_obs.min_pu >= 0.956:
                p_bud = 118.0
            elif next_obs.min_pu >= 0.953:
                p_bud = float(np.clip(next_obs.pod_power_kw + 2.0, 34.0, 88.0))
            else:
                p_bud = float(np.clip(next_obs.pod_power_kw, 28.0, 75.0))
            self._prev_p_budget = p_bud

        # Peek-encode next_obs using non-mutating copies of brain memory
        next_ring = deque(self.hist_ring, maxlen=HIST_LEN)
        next_ring.append((float(next_obs.pod_power_kw), float(next_obs.min_pu), float(next_obs.max_pu)))
        next_rates = {}
        next_ema = dict(self._rates_ema)
        for v in next_obs.online_views:
            prev = self._prev_arrived.get(v.model, 0)
            r = max(0.0, (v.arrived - prev) / self.dt_s)
            next_rates[v.model] = r
            next_ema[v.model] = 0.82 * next_ema.get(v.model, r) + 0.18 * r
        next_run = dict(self._run_s_self)
        for t in next_obs.tasks:
            if t.status == "running":
                next_run[t.task_id] = next_run.get(t.task_id, 0.0) + self.dt_s

        next_enc = encode_raw_observation(
            next_obs,
            hist_ring=next_ring,
            rates_self=next_rates,
            rates_ema_self=next_ema,
            run_s_self=next_run,
            last_cmd_s_self=self._last_cmd_s_self,
            n_nodes=self.n_nodes,
            gpus_per_node=self.gpus_per_node,
        )

        # Active hardware summary during the step that just produced `next_obs.pod_power_kw`
        self.transitions.append(
            {
                "glob_x": pend["enc"]["glob_x"],
                "task_x": pend["enc"]["task_x"],
                "task_kind": pend["enc"]["task_kind"],
                "gpu_cost": pend["enc"]["gpu_cost"],
                "mode_mask": pend["enc"]["mode_mask"],
                "y_act": y_act,
                "b_act": pend["b_act"],
                "p_bud": np.float32(p_bud),
                "chosen_modes": chosen_modes,
                "bc_slot_w": bc_slot_w,
                "chosen_on_b": pend["chosen_on_b"],
                "on_anchor_tgt": pend["on_anchor_tgt"],
                "is_teacher": pend["is_teacher"],
                "reward": np.float32(reward),
                "costs": costs,
                "next_glob_x": next_enc["glob_x"],
                "next_task_x": next_enc["task_x"],
                "next_task_kind": next_enc["task_kind"],
                "next_gpu_cost": next_enc["gpu_cost"],
                "next_mode_mask": next_enc["mode_mask"],
                # For self-supervised PowerNet Huber regression: ready/running vs transition GPUs!
                "pow_on_gpus": next_enc["act_on_gpus"],
                "pow_on_b_idx": next_enc["act_on_b_idx"],
                "pow_off_gpus": next_enc["act_off_gpus"],
                "pow_tr_gpus": next_enc["act_tr_gpus"],
                "pow_trans_gpus": next_enc["act_trans_gpus"],
                "pow_target_kw": np.float32(next_obs.pod_power_kw),
            }
        )
