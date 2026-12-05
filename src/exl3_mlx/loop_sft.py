"""SFT of the looped DeepSeek core in the looped-Qwen layout (LoopModel, lora_mode='stem'): the port of looped Qwen's
train_loop.py onto the boundary-20 STQ trainer. Rows come from tools/loop_data_build.py (cached boundary-20 entries).

Per optimizer step (looped-Qwen v2/v3 recipe, the defaults of SFTConfig):
  - rows_per_step rows (grad accumulation); each row is a retention row with probability ret_frac;
  - rows go through the model in layer-major micro-batches of rows_per_pass, each micro-batch at ONE depth
    T ~ sample_depth (T in {2..max_train_passes}, P(T=2) = t2_prob; v3 trained {2,3,4} and found T=3/4 gains);
    pass_tokens > 0 forms the micro-batches by a token budget instead (consecutive picks while their tokens sum to
    at most pass_tokens; a longer row goes alone): a pass costs a large fixed amount (every touched expert of layers
    21-39 is decoded once per pass, ~90 s on an M5 Max) plus ~25 ms/token, so short rows share a pass and the
    activation memory (~3 MB/token at T = 3) stays bounded by the budget;
  - supervised row: token-mean CE of the final pass on ids[loss_start:] (deep supervision off: v2/v3 default)
    + 0.5 * lam_kl * sparse top-k KL to the T=1 teacher on the last kl_window targets (v3 --kl-on-all: anchoring every
    supervised row kept looped Qwen's style and stopping calibration);
  - retention row: lam_kl * the same KL over its last kl_window positions, no CE;
  - optional lam_stop * the one-sided </think> guard on thinking rows (v3 Fix 1) and stop_ce_mask_below: no CE on the
    </think> target of a thinking row whose reasoning is shorter than that many tokens (v3: short traces taught early
    stopping);
  - a multi-turn row (tools/loop_data_build.py --source agent:...) carries loss_mask (1 on the assistant tokens) and
    think_spans: CE = the token mean over its supervised tokens (loss_mask / sum), the KL anchor on its last kl_window
    SUPERVISED positions (never on tool results or user text), and the </think> guard and stop_ce_mask_below per think
    span. Rows without loss_mask train exactly as before (row_objective);
  - the T=1 teacher is free: s_0 through the frozen coda (LoopModel.teacher_states);
  - AdamW: entry gates gs/gm at lr * gate_lr_mult without decay, entry mixer A/B at lr with wd, core/coda LoRA at
    lora_lr with wd; linear warmup + cosine to min_lr_ratio; clip 1.0 per group (LoRA vs loop never rescale each other).
    Adam moves a parameter by about its lr per step, so a zero-init gate can reach at most sum_t lr_t: at lr 1e-4 that
    is ~0.017 after 300 steps (tanh blends < 2 % of the looped state in) and the loop arm stays the control in all
    but name. gate_lr_mult (default 20) lifts that ceiling to ~0.33 / ~0.66 at 300 / 600 steps (review 2026-11-27).
Data order and depth draws derive from (seed, step), so a resumed run replays exactly; a resume with another config
or other training rows is refused.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import block as _block
from . import loop as LP
from . import stqtrain as T


@dataclass
class SFTConfig:
    steps: int = 600
    rows_per_step: int = 2
    rows_per_pass: int = 2
    pass_tokens: int = 0  # > 0: micro-batches by token budget instead of rows_per_pass (module doc)
    max_train_passes: int = 3
    t2_prob: float = 0.65
    ret_frac: float = 0.25
    lr: float = 1e-4
    gate_lr_mult: float = 20.0  # entry gates gs / gm train at lr * gate_lr_mult (see the module doc)
    entry_aux_lr_mult: float = 0.0  # > 0: decouple non-carry entry scalars (norm_s/norm_a/h_loop/gm) from gate_lr_mult
    lora_lr: float = 3e-5
    lora_b_lr_mult: float = 1.0  # LoRA+ multiplier on *.lora_b (1.0 = v1 default; 10.0 = R6 v2)
    router_lr: float = 0.0  # > 0: dedicated lr for router_bias / IterAdaLN / mHC deltas / tau_lora_scale / halt
    wd: float = 0.01
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.1
    clip: float = 1.0
    gate_clip: float = 0.0  # > 0: dedicated grad clip for gate/norm/router/adaln group (0.5 in R6)
    lam_kl: float = 0.2
    kl_on_all: bool = True
    kl_window: int = 256
    kl_topk: int = 128
    kl_stride: int = 0  # > 0: also anchor every kl_stride-th supervised position across the full trace
    lam_stop: float = 0.0
    stop_ce_mask_below: int = 0
    guard_eos: bool = False  # True: guard EOS as well as </think> inside thinking spans
    long_row_tokens: int = 0  # > 0: cap depth of micro-batches exceeding this token count
    long_row_max_passes: int = 2
    anchor_dropout: float = 0.0  # Phase B: probability of force_carry=True on supervised T >= 2 micro-batches
    scale: float = 2.0
    seed: int = 0
    control: bool = False  # the matched no-loop control: same core + coda LoRA, same data, trained at T = 1
    # R6 (v2) potency upgrades (all default OFF -> 100% v1 backwards-compatible)
    deep_sup_weights: tuple[float, ...] = ()
    diff_ce_gamma: float = 0.0
    sel_kl_high_ent_mult: float = 1.0
    sel_kl_ent_thresh: float = 1.0
    lam_router_div: float = 0.0
    router_div_target: float = 0.25
    lam_halt: float = 0.0
    halt_margin: float = 0.05
    s0_jitter_prob: float = 0.0
    s0_jitter_std: float = 0.015
    ema_decay: float = 0.0
    independent_cursors: bool = False
    depth_curriculum: str = ""
    # R6-53M 2025-2026 training upgrades (all default to v1/12m-compatible values)
    optimizer: str = "lora_plus"  # lora_plus | lora_muon
    muon_beta: float = 0.95
    famo: bool = False
    famo_lr: float = 0.025
    famo_gamma: float = 1e-3
    lam_rld: float = 0.0
    rld_floor: float = 0.05
    rld_ceiling: float = 0.50
    lam_redi: float = 0.0
    redi_clip: float = 10.0
    stage: str = "sft"  # sft | opdvr | rltt_sapo
    opdvr_lam: float = 1.0
    sapo_tau_pos: float = 1.0
    sapo_tau_neg: float = 1.05
    luffy_beta: float = 0.0
    dr_grpo_norm_len: float = 0.0  # > 0: constant length divisor for Dr.GRPO (eliminates length bias)
    rloo_shrinkage_kappa: float = 0.0  # > 0: leave-one-out shrinkage toward T=1 baseline in counterfactual_depth_advantages
    ema_warmup: bool = False  # True: ramp EMA decay min(ema_decay, (1+step)/(10+step)) to avoid init-weight bias
    recompute_old_logp: bool = False  # True: compute exact step-0 LoopModel old_logp for on-policy RLTT rows
    gora_probe_steps: int = 0
    phase_a_steps: int = 0
    phase_a_gate_lr_mult: float = 0.0

    def __post_init__(self):
        self.deep_sup_weights = parse_deep_sup_weights(self.deep_sup_weights)
        if self.optimizer not in ("lora_plus", "lora_muon"):
            raise ValueError(f"optimizer {self.optimizer!r}: one of ('lora_plus', 'lora_muon')")
        if self.stage not in ("sft", "opdvr", "rltt_sapo"):
            raise ValueError(f"stage {self.stage!r}: one of ('sft', 'opdvr', 'rltt_sapo')")


FAMO_TASKS = ("ce_t2", "ce_t3", "kl", "redi", "stop", "router_div", "halt", "rld")


class FAMO:
    """O(1) Fast Adaptive Multitask Optimization (FAMO) loss balancer over active loss terms."""

    def __init__(self, tasks=FAMO_TASKS, *, lr: float = 0.025, gamma: float = 1e-3,
                 min_mult: float = 0.25, max_mult: float = 3.0, eps: float = 1e-8):
        self.tasks = tuple(tasks)
        self.index = {t: i for i, t in enumerate(self.tasks)}
        self.logits = np.zeros((len(self.tasks),), dtype=np.float64)
        self.min_losses = np.zeros((len(self.tasks),), dtype=np.float64)
        self.prev_losses: dict[str, float] = {}
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.min_mult = float(min_mult)
        self.max_mult = float(max_mult)
        self.eps = float(eps)

    def weights(self, active=None) -> dict[str, float]:
        names = [t for t in (self.tasks if active is None else active) if t in self.index]
        if not names:
            return {}
        idx = np.asarray([self.index[t] for t in names], dtype=np.int64)
        z = self.logits[idx]
        z = z - np.max(z)
        p = np.exp(z)
        p = p / np.sum(p)
        mults = np.clip(p * float(len(names)), self.min_mult, self.max_mult)
        return {t: float(m) for t, m in zip(names, mults)}

    def update(self, curr_losses: dict[str, float]) -> dict[str, float]:
        active = [t for t, v in curr_losses.items()
                  if t in self.index and v is not None and math.isfinite(float(v)) and float(v) >= 0.0]
        both = [t for t in active if t in self.prev_losses]
        if len(both) >= 2:
            idx = np.asarray([self.index[t] for t in both], dtype=np.int64)
            z = self.logits[idx]
            z = z - np.max(z)
            p = np.exp(z)
            p = p / np.sum(p)
            prev_v = np.asarray([self.prev_losses[t] for t in both], dtype=np.float64)
            curr_v = np.asarray([float(curr_losses[t]) for t in both], dtype=np.float64)
            min_v = self.min_losses[idx]
            delta = np.log(np.maximum(prev_v - min_v, self.eps)) - np.log(np.maximum(curr_v - min_v, self.eps))
            d_logits = p * (delta - float(np.sum(p * delta)))
            self.logits[idx] = self.logits[idx] - self.lr * (d_logits + self.gamma * self.logits[idx])
            self.logits[idx] = np.clip(self.logits[idx], -5.0, 5.0)
        for t in active:
            v = float(curr_losses[t])
            self.prev_losses[t] = v
            i = self.index[t]
            if self.min_losses[i] == 0.0 or 0.9 * v < self.min_losses[i]:
                self.min_losses[i] = max(0.0, 0.9 * v) if v > 0.0 else 0.0
        return self.weights(active)

    def state_dict(self) -> dict:
        return {
            "tasks": list(self.tasks),
            "logits": self.logits.tolist(),
            "min_losses": self.min_losses.tolist(),
            "prev_losses": {k: float(v) for k, v in self.prev_losses.items()},
            "lr": self.lr,
            "gamma": self.gamma,
            "min_mult": self.min_mult,
            "max_mult": self.max_mult,
        }

    def load_state_dict(self, d: dict) -> None:
        if tuple(d.get("tasks", ())) != self.tasks:
            raise ValueError(f"FAMO tasks mismatch: {d.get('tasks')} != {self.tasks}")
        self.logits = np.asarray(d["logits"], dtype=np.float64)
        self.min_losses = np.asarray(d["min_losses"], dtype=np.float64)
        self.prev_losses = {str(k): float(v) for k, v in (d.get("prev_losses") or {}).items()}


def redi_token_loss(logits, target_ids, error_mask, *, clip_nll: float = 10.0):
    """Differentiable asymmetric negative REINFORCE / bounded unlikelihood loss on failing-trace error tokens.
    Strictly >= 0, vanishes smoothly as p(wrong_tok) -> 0, and bounded above by clip_nll."""
    lg = logits.astype(mx.float32)
    lse = mx.logsumexp(lg, axis=-1)
    lp = mx.take_along_axis(lg, target_ids[:, None], axis=-1)[:, 0] - lse
    max_p = 1.0 - math.exp(-max(1.0, float(clip_nll)))
    p_wrong = mx.minimum(mx.exp(lp), float(max_p))
    per_tok = -mx.log(mx.maximum(1.0 - p_wrong, 1e-7))
    m = error_mask.astype(mx.float32)
    denom = mx.maximum(mx.sum(m), 1.0)
    return mx.sum(per_tok * m) / denom


def _head_chunk(chunk: int | None) -> int:
    if chunk is not None:
        return max(1, int(chunk))
    return max(1, int(os.environ.get("EXL3_HEAD_CHUNK", "32")))


def redi_critical_token_loss(model, h, pre, ids, loss_start, error_mask, *, weight: float = 1.0,
                             clip_nll: float = 10.0, chunk: int | None = None):
    """Head-level REDI negative REINFORCE loss and exact (dh, dpre) on error-masked tokens."""
    chunk = _head_chunk(chunk)
    ids = [int(t) for t in ids]
    s = len(ids) - 1
    ls = int(loss_start)
    n = s - ls + 1
    em = np.asarray(error_mask, np.float32)
    if em.shape[0] == len(ids):
        em = em[ls:]
    if em.shape[0] != n:
        raise ValueError(f"REDI error_mask length {em.shape[0]} != target span {n} (or ids len {len(ids)})")
    active_sum = float(np.sum(em))
    if active_sum <= 0.0 or float(weight) <= 0.0:
        return mx.zeros_like(h), mx.zeros_like(pre), {"redi_mean": 0.0, "redi_tokens": 0.0}
    hidden = LP.final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    rows = hidden[ls - 1:s]
    tgt = np.asarray(ids[ls:], np.int32)
    parts, lv_parts = [], []
    use_async = LP._head_async()
    tot_loss_sync = 0.0
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        x = rows[c0:c1]
        t_c = mx.array(tgt[c0:c1])
        m_c = mx.array(em[c0:c1])

        def _f(xx, t_c=t_c, m_c=m_c):
            lg = LP._logits(xx, model.head)
            lse = mx.logsumexp(lg, axis=-1)
            lp = mx.take_along_axis(lg, t_c[:, None], axis=-1)[:, 0] - lse
            max_p = 1.0 - math.exp(-max(1.0, float(clip_nll)))
            p_wrong = mx.minimum(mx.exp(lp), float(max_p))
            per_tok = -mx.log(mx.maximum(1.0 - p_wrong, 1e-7))
            return mx.sum(per_tok * m_c) / float(active_sum)

        (lv,), (dx,) = mx.vjp(_f, [x], [mx.array(float(weight), dtype=mx.float32)])
        if use_async:
            mx.async_eval(lv, dx)
            if len(parts) >= 2:
                mx.eval(parts[-2])
            parts.append(dx)
            lv_parts.append(lv)
        else:
            mx.eval(lv, dx)
            parts.append(dx)
            tot_loss_sync += float(lv.item())
    if use_async:
        lv_tot = sum(lv_parts[1:], lv_parts[0]) if lv_parts else mx.array(0.0)
        mx.eval(*parts, lv_tot)
        tot_loss = float(lv_tot.item())
    else:
        tot_loss = tot_loss_sync
    drows = mx.concatenate(parts, axis=0).astype(hidden.dtype)
    dhidden = mx.concatenate([mx.zeros((ls - 1, *hidden.shape[1:]), dtype=hidden.dtype), drows], axis=0)
    _, (dh, dpre) = mx.vjp(lambda a, b: LP.final_collapse(a, b, model.norm, model.cfg["rms_norm_eps"]),
                           [h, pre], [dhidden])
    mx.eval(dh, dpre)
    return dh, dpre, {"redi_mean": tot_loss, "redi_tokens": active_sum}


def opdvr_cross_loop_loss(model, h, pre, ids, loss_start, *, teacher_idx, teacher_lp, rel=None,
                          token_w=None, weight: float = 1.0, chunk: int | None = None):
    """ReLU-gated per-token reverse-KL against sparse top-K T=3 / LoopCD teacher logprobs (Stage: OPDVR).
    Returns (dh, dpre, info)."""
    chunk = _head_chunk(chunk)
    ids = [int(t) for t in ids]
    s = len(ids) - 1
    ls = int(loss_start)
    n = s - ls + 1
    rel_arr = np.arange(n, dtype=np.int64) if rel is None else np.asarray(rel, dtype=np.int64)
    if len(rel_arr) == 0 or float(weight) <= 0.0:
        return mx.zeros_like(h), mx.zeros_like(pre), {"opdvr_mean": 0.0, "n": len(rel_arr)}
    pos_map = {int(p): j for j, p in enumerate(rel_arr)}
    t_idx = teacher_idx if isinstance(teacher_idx, mx.array) else mx.array(np.asarray(teacher_idx, np.int32))
    t_lp = teacher_lp if isinstance(teacher_lp, mx.array) else mx.array(np.asarray(teacher_lp, np.float32))
    tw = None if token_w is None else (token_w if isinstance(token_w, mx.array) else mx.array(np.asarray(token_w, np.float32)))
    denom = float(mx.sum(tw).item()) if tw is not None else float(len(rel_arr))
    denom = max(1.0, denom)
    hidden = LP.final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    rows = hidden[ls - 1:s]
    parts, lv_parts = [], []
    use_async = LP._head_async()
    tot_rkl_sync = 0.0
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        x = rows[c0:c1]
        jj = [pos_map[p] for p in range(c0, c1) if p in pos_map]
        if not jj:
            parts.append(mx.zeros_like(x))
            continue
        rr = mx.array([p - c0 for p in range(c0, c1) if p in pos_map], dtype=mx.int32)
        j_idx = mx.array(jj, dtype=mx.int32)

        def _f(xx, rr=rr, j_idx=j_idx):
            lg = LP._logits(xx, model.head)
            lse = mx.logsumexp(lg, axis=-1, keepdims=True)
            idx_c = t_idx[j_idx]
            lp_t = t_lp[j_idx].astype(mx.float32)
            lp_s = mx.take_along_axis(lg[rr], idx_c, axis=-1) - lse[rr]
            q_top = mx.exp(lp_s)
            rkl_top = mx.sum(q_top * (lp_s - lp_t), axis=-1)
            q_tail = mx.maximum(1.0 - mx.minimum(mx.sum(q_top, axis=-1), 1.0 - 1e-7), 1e-7)
            p_tail = mx.maximum(1.0 - mx.minimum(mx.sum(mx.exp(lp_t), axis=-1), 1.0 - 1e-7), 1e-7)
            rkl_tail = q_tail * (mx.log(q_tail) - mx.log(p_tail))
            per_tok = mx.maximum(rkl_top + rkl_tail, 0.0)
            if tw is not None:
                per_tok = per_tok * tw[j_idx]
            return mx.sum(per_tok) / float(denom)

        (lv,), (dx,) = mx.vjp(_f, [x], [mx.array(float(weight), dtype=mx.float32)])
        if use_async:
            mx.async_eval(lv, dx)
            if len(parts) >= 2:
                mx.eval(parts[-2])
            parts.append(dx)
            lv_parts.append(lv)
        else:
            mx.eval(lv, dx)
            parts.append(dx)
            tot_rkl_sync += float(lv.item())
    if use_async:
        lv_tot = sum(lv_parts[1:], lv_parts[0]) if lv_parts else mx.array(0.0)
        mx.eval(*parts, lv_tot)
        tot_rkl = float(lv_tot.item())
    else:
        tot_rkl = tot_rkl_sync
    drows = mx.concatenate(parts, axis=0).astype(hidden.dtype)
    dhidden = mx.concatenate([mx.zeros((ls - 1, *hidden.shape[1:]), dtype=hidden.dtype), drows], axis=0)
    _, (dh, dpre) = mx.vjp(lambda a, b: LP.final_collapse(a, b, model.norm, model.cfg["rms_norm_eps"]),
                           [h, pre], [dhidden])
    mx.eval(dh, dpre)
    return dh, dpre, {"opdvr_mean": tot_rkl, "n": len(rel_arr)}


def counterfactual_depth_advantages(rewards_loop, rewards_t1_mean, *, group_ids=None,
                                    shrinkage_kappa: float = 0.0):
    """Dr.GRPO counterfactual depth-lift advantages without std division.
    When shrinkage_kappa > 0 and group size G > 1, uses an unbiased leave-one-out shrinkage baseline:
        b_i = (sum_{j != i} r_j + kappa * r_t1_i) / (G - 1 + kappa),  adv_i = r_i - b_i
    so the measured T=1 baseline genuinely informs the advantage instead of cancelling out of group-mean centering."""
    rl = np.asarray(rewards_loop, dtype=np.float64)
    rt1 = np.asarray(rewards_t1_mean, dtype=np.float64)
    kappa = max(0.0, float(shrinkage_kappa))
    if group_ids is None:
        if len(rl) <= 1:
            return (rl - rt1).astype(np.float32)
        if kappa > 0.0:
            tot = float(np.sum(rl))
            g_n = len(rl)
            b = (tot - rl + kappa * rt1) / float(g_n - 1 + kappa)
            return (rl - b).astype(np.float32)
        r_eff = rl - rt1
        return (r_eff - np.mean(r_eff)).astype(np.float32)
    adv = np.zeros_like(rl, dtype=np.float64)
    gids = list(group_ids)
    for g in set(gids):
        idx = [i for i, x in enumerate(gids) if x == g]
        if len(idx) > 1:
            if kappa > 0.0:
                sub_r = rl[idx]
                sub_t1 = rt1[idx]
                tot = float(np.sum(sub_r))
                g_n = len(idx)
                b = (tot - sub_r + kappa * sub_t1) / float(g_n - 1 + kappa)
                adv[idx] = sub_r - b
            else:
                r_eff = rl[idx] - rt1[idx]
                adv[idx] = r_eff - float(np.mean(r_eff))
        else:
            adv[idx] = rl[idx] - rt1[idx]
    return adv.astype(np.float32)


def sapo_gate(log_ratio, advantage: float, *, tau_pos: float = 1.0, tau_neg: float = 1.05,
              luffy_beta: float = 0.0, off_policy: bool = False):
    """SAPO asymmetric smooth sigmoid gate with optional LUFFY off-policy ratio shaping.
    At rho = 1, d/drho [(4/tau) * sigmoid(tau * (rho - 1))] = 1.0."""
    rho = mx.exp(mx.clip(log_ratio.astype(mx.float32), -20.0, 20.0))
    if off_policy and float(luffy_beta) > 0.0:
        b = float(luffy_beta)
        rho = (1.0 + b) * rho / (rho + b)
    tau = float(tau_pos) if float(advantage) >= 0.0 else float(tau_neg)
    return (4.0 / tau) * mx.sigmoid(tau * (rho - 1.0))


def rltt_sapo_loss(model, h, pre, ids, loss_start, *, old_logp, advantage: float, mask=None,
                   tau_pos: float = 1.0, tau_neg: float = 1.05, luffy_beta: float = 0.0,
                   off_policy: bool = False, dr_grpo_norm_len: float | None = None,
                   weight: float = 1.0, chunk: int | None = None):
    """RLTT + SAPO + Dr.GRPO + LUFFY head loss and exact (dh, dpre)."""
    chunk = _head_chunk(chunk)
    ids = [int(t) for t in ids]
    s = len(ids) - 1
    ls = int(loss_start)
    n = s - ls + 1
    olp = np.asarray(old_logp, dtype=np.float32)
    if olp.shape[0] != n:
        raise ValueError(f"old_logp length {olp.shape[0]} != target span {n}")
    m_arr = np.ones((n,), dtype=np.float32) if mask is None else np.asarray(mask, dtype=np.float32)
    if m_arr.shape[0] == len(ids):
        m_arr = m_arr[ls:]
    denom = float(dr_grpo_norm_len) if dr_grpo_norm_len is not None else max(1.0, float(np.sum(m_arr)))
    if float(np.sum(m_arr)) <= 0.0 or float(weight) == 0.0 or float(advantage) == 0.0:
        return mx.zeros_like(h), mx.zeros_like(pre), {"rltt_sapo": 0.0, "advantage": float(advantage)}
    hidden = LP.final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    rows = hidden[ls - 1:s]
    tgt = np.asarray(ids[ls:], np.int32)
    adv_f = float(advantage)
    parts, lv_parts = [], []
    use_async = LP._head_async()
    tot_loss_sync = 0.0
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        x = rows[c0:c1]
        t_c = mx.array(tgt[c0:c1])
        o_c = mx.array(olp[c0:c1])
        m_c = mx.array(m_arr[c0:c1])

        def _f(xx, t_c=t_c, o_c=o_c, m_c=m_c):
            lg = LP._logits(xx, model.head)
            lse = mx.logsumexp(lg, axis=-1)
            lp = mx.take_along_axis(lg, t_c[:, None], axis=-1)[:, 0] - lse
            gate = sapo_gate(lp - o_c, adv_f, tau_pos=tau_pos, tau_neg=tau_neg,
                             luffy_beta=luffy_beta, off_policy=off_policy)
            return -mx.sum(adv_f * gate * m_c) / float(denom)

        (lv,), (dx,) = mx.vjp(_f, [x], [mx.array(float(weight), dtype=mx.float32)])
        if use_async:
            mx.async_eval(lv, dx)
            if len(parts) >= 2:
                mx.eval(parts[-2])
            parts.append(dx)
            lv_parts.append(lv)
        else:
            mx.eval(lv, dx)
            parts.append(dx)
            tot_loss_sync += float(lv.item())
    if use_async:
        lv_tot = sum(lv_parts[1:], lv_parts[0]) if lv_parts else mx.array(0.0)
        mx.eval(*parts, lv_tot)
        tot_loss = float(lv_tot.item())
    else:
        tot_loss = tot_loss_sync
    drows = mx.concatenate(parts, axis=0).astype(hidden.dtype)
    dhidden = mx.concatenate([mx.zeros((ls - 1, *hidden.shape[1:]), dtype=hidden.dtype), drows], axis=0)
    _, (dh, dpre) = mx.vjp(lambda a, b: LP.final_collapse(a, b, model.norm, model.cfg["rms_norm_eps"]),
                           [h, pre], [dhidden])
    mx.eval(dh, dpre)
    return dh, dpre, {"rltt_sapo": tot_loss, "advantage": adv_f}


def _layer_lora_params_per_rank(weights, L, sites, *, is_core, pass_split_b, bora_blocks, passes):
    """Exact number of stem LoRA/BoRA parameters per unit rank on layer L."""
    W = weights[L]
    n_b = (int(passes) - 1) if (is_core and pass_split_b) else 1
    b_blk = int(bora_blocks)
    sig_per_r = (b_blk * b_blk * n_b) if b_blk > 1 else 0
    total = 0
    for s in sites:
        if s == "wo_a":
            din, dout = W.wo_a[0].m.shape
            total += len(W.wo_a) * (din + dout)
        else:
            din, dout = getattr(W, s).m.shape
            total += din + n_b * dout + sig_per_r
    return total


def gora_allocate_ranks(model, rows, *, probe_steps: int = 4, scale: float = 2.0,
                        min_rank: int = 4, max_rank: int = 64, rank_step: int = 4,
                        budget_params: int | None = None, alpha: float = 0.5,
                        depth: int | None = None):
    """Pre-step-0 GoRA gradient-sensitivity rank allocator.
    Runs `probe_steps` forward+backward probes over `rows`, scores each adapted core+coda layer by Frobenius
    gradient sensitivity ||dL/dB||_F, and allocates per-layer ranks in [min_rank, max_rank] (multiples of
    `rank_step`) under a fixed stem-LoRA parameter budget. Returns (ranks_dict, scores_dict)."""
    if not rows:
        raise ValueError("gora_allocate_ranks requires at least one probe row")
    spec = model.spec
    adapted = tuple(model.core) + tuple(spec.active_coda(model.coda))
    sites = spec.effective_targets
    cost_per_r = {
        L: _layer_lora_params_per_rank(
            model.weights, L, sites,
            is_core=(L in model.core), pass_split_b=spec.pass_split_b,
            bora_blocks=spec.bora_blocks, passes=spec.passes,
        )
        for L in adapted
    }
    if budget_params is None:
        budget_params = sum(cost_per_r[L] * spec.rank_for_layer(L) for L in adapted)

    keep_loop, keep_passes = model.loop, model.passes
    probe_loop = model.new_loop() if keep_loop is None else keep_loop
    none = {L: {} for L in model.layers}
    scores = {L: 0.0 for L in adapted}
    try:
        model.set_loop(probe_loop)
        model.passes = int(depth) if depth is not None else int(spec.passes)
        n_steps = max(1, int(probe_steps))
        for step_i in range(n_steps):
            r = rows[step_i % len(rows)]
            ids, ls = r["input_ids"], int(r["loss_start"])
            n_tok = len(ids) - ls
            ce_w = np.full(n_tok, 1.0 / max(1, n_tok), np.float32)

            def _probe_head(i, h, pre, _t):
                dh, dpre, _ = LP.head_ce_kl(model, h, pre, ids, ls, ce_w=ce_w)
                return dh, dpre, {}

            (_, info), = model.rows_grads_fn([r], none, scale, _probe_head, teacher=False)
            lg = info["loop_grads"]
            for k, g_arr in lg.items():
                if not k.endswith(".lora_b"):
                    continue
                if ".ffn.gate." in k or ".indexer." in k:
                    continue
                parts = k.split(".")
                if len(parts) >= 4 and parts[2] == "blocks" and parts[3].isdigit():
                    L = int(parts[3])
                    if L in scores:
                        scores[L] += float(np.linalg.norm(g_arr))
    finally:
        model.passes = keep_passes
        if keep_loop is not None:
            model.set_loop(keep_loop)

    mean_scores = {L: scores[L] / float(max(1, int(probe_steps))) for L in adapted}
    # Guard against all-zero sensitivity (e.g. v1 tanh at zero init) -> uniform scores
    if sum(mean_scores.values()) <= 1e-12:
        weights_l = {L: 1.0 for L in adapted}
    else:
        eps_s = max(mean_scores.values()) * 1e-3 + 1e-12
        weights_l = {L: (mean_scores[L] + eps_s) ** float(alpha) for L in adapted}

    step_r = max(1, int(rank_step))
    lo_r = max(step_r, int(math.ceil(min_rank / step_r)) * step_r)
    hi_r = max(lo_r, int(max_rank // step_r) * step_r)
    denom_w = sum(weights_l[L] * cost_per_r[L] for L in adapted)
    ranks = {}
    for L in adapted:
        raw_r = (float(budget_params) * weights_l[L]) / max(denom_w, 1e-12)
        q_r = int(round(raw_r / step_r)) * step_r
        ranks[L] = max(lo_r, min(hi_r, q_r))

    # Greedy step adjustment to stay as close to budget_params as possible
    def _tot(rm):
        return sum(cost_per_r[L] * rm[L] for L in adapted)

    for _ in range(len(adapted) * 16):
        cur = _tot(ranks)
        diff = int(budget_params) - cur
        if diff >= step_r * min(cost_per_r.values()):
            cands = [L for L in adapted if ranks[L] + step_r <= hi_r
                     and abs(cur + step_r * cost_per_r[L] - budget_params) < abs(diff)]
            if not cands:
                break
            best = max(cands, key=lambda L: weights_l[L] / max(ranks[L], 1))
            ranks[best] += step_r
        elif diff <= -step_r * min(cost_per_r.values()):
            cands = [L for L in adapted if ranks[L] - step_r >= lo_r
                     and abs(cur - step_r * cost_per_r[L] - budget_params) < abs(diff)]
            if not cands:
                break
            worst = min(cands, key=lambda L: weights_l[L] / max(ranks[L], 1))
            ranks[worst] -= step_r
        else:
            break
    return ranks, mean_scores


R6_DEPTH_CURRICULUM = "0:2=0.5,3=0.5;150:2=0.25,3=0.75;600:2=0.2,3=0.65,4=0.15"


def parse_deep_sup_weights(raw):
    if not raw:
        return ()
    if isinstance(raw, str):
        vals = tuple(float(x.strip()) for x in raw.split(",") if x.strip())
    else:
        vals = tuple(float(x) for x in raw)
    if any(w < 0.0 or not math.isfinite(w) for w in vals) or (vals and sum(vals) <= 0.0):
        raise ValueError(f"invalid deep_sup_weights {raw!r}")
    return vals


def deep_sup_schedule(weights, depth):
    """Map adapted passes p = 1..depth-1 -> CE weights."""
    depth = int(depth)
    if depth <= 1:
        return {}
    if not weights or depth == 2:
        return {depth - 1: 1.0}
    n_adapt = depth - 1
    if len(weights) == n_adapt:
        return {p: float(weights[p - 1]) for p in range(1, depth)}
    if len(weights) < n_adapt:
        w_final = float(weights[-1])
        w_rest = float(sum(weights[:-1])) if len(weights) > 1 else max(0.0, 1.0 - w_final)
        each = w_rest / float(n_adapt - 1)
        out = {p: each for p in range(1, depth - 1)}
        out[depth - 1] = w_final
        return out
    tail = [float(x) for x in weights[-n_adapt:]]
    tot = sum(tail)
    scale = float(sum(weights)) / tot if tot > 0 else 1.0
    return {p: tail[p - 1] * scale for p in range(1, depth)}


def parse_depth_curriculum(raw):
    """Parse depth curriculum ('r6' or '0:2=0.5,3=0.5;150:2=0.25,3=0.75;...') -> [(start_step, [(depth, prob)])]."""
    if not raw:
        return []
    s = R6_DEPTH_CURRICULUM if str(raw).strip().lower() == "r6" else str(raw).strip()
    stages = []
    for chunk in s.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(f"depth_curriculum stage {chunk!r} must have 'step:d=p,...' format")
        st_str, dist_str = chunk.split(":", 1)
        start = int(st_str.strip())
        pairs = []
        for item in dist_str.split(","):
            item = item.strip()
            if not item:
                continue
            d_str, p_str = item.split("=", 1)
            d, p = int(d_str.strip()), float(p_str.strip())
            if d < 2 or p < 0.0:
                raise ValueError(f"invalid depth_curriculum entry {item!r}")
            pairs.append((d, p))
        tot = sum(p for _, p in pairs)
        if tot <= 0.0:
            raise ValueError(f"depth_curriculum stage {chunk!r} has zero probability mass")
        stages.append((start, [(d, p / tot) for d, p in pairs]))
    stages.sort(key=lambda x: x[0])
    return stages


def sample_depth_curriculum(rng, step, curriculum):
    active = curriculum[0][1]
    for start, dist in curriculum:
        if step >= start:
            active = dist
        else:
            break
    r = rng.random()
    acc = 0.0
    for d, p in active:
        acc += p
        if r < acc:
            return int(d)
    return int(active[-1][0])


def pass_groups(picks, rows_per_pass, pass_tokens=0):
    """The step's micro-batches, in pick order: rows_per_pass rows each, or (pass_tokens > 0) consecutive rows while
    their tokens sum to at most pass_tokens (a row over the budget alone)."""
    if pass_tokens <= 0:
        return [picks[i:i + rows_per_pass] for i in range(0, len(picks), rows_per_pass)]
    groups, cur, n = [], [], 0
    for r in picks:
        t = len(r["input_ids"]) - 1
        if cur and n + t > pass_tokens:
            groups.append(cur)
            cur, n = [], 0
        cur.append(r)
        n += t
    return groups + [cur] if cur else groups


def sample_depth(rng, max_train_passes, t2_prob):
    """looped-Qwen v3 train_loop.sample_depth."""
    if max_train_passes <= 2:
        return 2
    r = rng.random()
    p2 = max(0.20, min(0.90, float(t2_prob)))
    if max_train_passes == 3:
        return 2 if r < p2 else 3
    p3 = p2 + 0.70 * (1.0 - p2)
    if max_train_passes == 4:
        return 2 if r < p2 else (3 if r < p3 else 4)
    return 2 if r < p2 else (3 if r < p3 else rng.randint(4, max_train_passes))


def param_group_of(k: str) -> str:
    """Four independent gradient-clipping groups so carry-gate scalars (gs/tau_gs_delta/pre_beta) are never
    throttled by router/norm/halt gradients or entry projections, and entry projections never mix with core/coda LoRA."""
    if k.startswith("loop.entry.") and k.rsplit(".", 1)[-1] in ("gs", "tau_gs_delta", "pre_beta"):
        return "gate_gs"
    if LP.is_no_wd_key(k):
        return "gate_other"
    if k.startswith("loop.entry."):
        return "entry_proj"
    return "lora"


def lr_groups(cfg, mult, lora_mult=None, *, step=None):
    entry_mult = mult
    if lora_mult is None:
        lora_mult = entry_mult
    in_phase_a = int(cfg.phase_a_steps) > 0 and step is not None and int(step) < int(cfg.phase_a_steps)
    gate_mult = (float(cfg.phase_a_gate_lr_mult) if (in_phase_a and float(cfg.phase_a_gate_lr_mult) > 0.0)
                 else float(cfg.gate_lr_mult))

    def lr_of(k):
        is_body = k.startswith("loop.core.") or k.startswith("loop.coda.")
        if in_phase_a and is_body:
            return 0.0
        m_val = lora_mult if is_body else entry_mult
        if LP.is_gate_key(k):
            if float(cfg.entry_aux_lr_mult) > 0.0 and param_group_of(k) != "gate_gs":
                return cfg.lr * float(cfg.entry_aux_lr_mult) * m_val
            return cfg.lr * gate_mult * m_val
        if LP.is_router_or_adaln_key(k):
            base = cfg.router_lr if cfg.router_lr > 0 else (cfg.lr if k.startswith("loop.halt.") else cfg.lora_lr)
            return base * m_val
        if k.startswith("loop.entry."):
            return cfg.lr * m_val
        if LP.is_lora_b_key(k):
            return cfg.lora_lr * cfg.lora_b_lr_mult * m_val
        return cfg.lora_lr * m_val

    def wd_of(k):
        if in_phase_a and (k.startswith("loop.core.") or k.startswith("loop.coda.")):
            return 0.0
        return 0.0 if LP.is_no_wd_key(k) else cfg.wd

    return lr_of, wd_of


def gate_budget(cfg, steps_done):
    """sum of the gate lr over the first `steps_done` optimizer steps: the most an Adam-trained zero-init gate can have
    moved. gs_mean_abs / gate_budget near 1 = the gate pushed one way every step; near 0 = it is not being used."""
    def mult(s):  # the gate multiplier lr_groups applies at step s
        in_a = s < int(cfg.phase_a_steps) and float(cfg.phase_a_gate_lr_mult) > 0.0
        return float(cfg.phase_a_gate_lr_mult) if in_a else float(cfg.gate_lr_mult)

    return sum(LP.cosine_lr(s, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio) * mult(s) for s in range(steps_done)) \
        * cfg.lr


def rows_digest(sup, ret):
    """sha256 of the training rows (ids, loss start, kind, </think> position, and a multi-turn row's loss mask and
    think spans) in order: a resume must see the same. A row without loss_mask hashes as it always did."""
    h = hashlib.sha256()
    for tag, rows in (("sup", sup), ("ret", ret)):
        for r in rows:
            rec = [tag, [int(x) for x in r["input_ids"]], int(r["loss_start"]), r.get("kind", "sup"),
                   r.get("think_end")]
            if r.get("loss_mask") is not None:
                rec += [[int(x) for x in r["loss_mask"]], [[int(a), int(b)] for a, b in r.get("think_spans") or []]]
            h.update(json.dumps(rec).encode())
    return h.hexdigest()


def check_row(r):
    """A multi-turn row's mask and spans must fit its ids: mask zero before loss_start, some supervised token after,
    every think span inside the supervised span with its </think> before the end."""
    m = r.get("loss_mask")
    if m is None:
        return
    ids, ls = r["input_ids"], int(r["loss_start"])
    if len(m) != len(ids) or not 1 <= ls < len(ids) or any(m[:ls]) or not any(m[ls:]):
        raise ValueError(f"row {r.get('id')}: loss_mask does not fit input_ids / loss_start")
    for a, b in r.get("think_spans") or []:
        if not ls <= int(a) <= int(b) < len(ids):
            raise ValueError(f"row {r.get('id')}: think span {[a, b]} outside [{ls}, {len(ids)})")


def row_objective(r, cfg):
    """One row's head objective over the targets ids[loss_start:] (relative positions 0..n-1): CE weights, the KL
    positions (the last kl_window of all of them, or of the supervised ones for a masked row), the think spans
    (start, </think> index, reasoning tokens) and the </think>-guard mask (targets inside a think block)."""
    ids, ls = r["input_ids"], int(r["loss_start"])
    n = len(ids) - ls
    sup = (r.get("kind", "sup") == "sup") and (not bool(r.get("redi_only", False)))
    mask = r.get("loss_mask")
    if mask is None:
        ce_w = np.full(n, (1.0 / n) if sup else 0.0, np.float32)
        te = r.get("think_end")
        spans = [] if te is None else [(ls, int(te), int(r.get("think_tokens", 0)))]
        rel = np.arange(max(0, n - cfg.kl_window), n)
        if int(cfg.kl_stride) > 0:
            rel = np.union1d(np.arange(0, n, int(cfg.kl_stride)), rel)
        n_sup = n
    else:
        m = np.asarray(mask[ls:], np.float64)
        n_sup = int(m.sum())
        ce_w = (m / n_sup).astype(np.float32) if sup else np.zeros(n, np.float32)
        spans = [(int(a), int(b), int(b) - int(a)) for a, b in r.get("think_spans") or []]
        cand = np.flatnonzero(m)
        rel = cand[max(0, len(cand) - cfg.kl_window):]
        if int(cfg.kl_stride) > 0:
            rel = np.union1d(cand[::int(cfg.kl_stride)], rel)
    if sup and cfg.stop_ce_mask_below:
        for _, e, k in spans:
            if k < cfg.stop_ce_mask_below:
                ce_w[e - ls] = 0.0
    stop_mask = np.zeros(n, bool)
    for a, e, _ in spans:
        stop_mask[a - ls:e - ls] = True
    return {"ls": ls, "n": n, "sup": sup, "ce_w": ce_w, "rel": rel, "spans": spans, "stop_mask": stop_mask,
            "n_sup": n_sup}


class LoopSFT:
    """The training loop over an in-memory LoopModel (stem mode) and row lists (dicts with entry, input_ids,
    loss_start, kind, mode, think_end, think_tokens)."""

    def __init__(self, model, sup_rows, ret_rows, cfg, out, *, log=print):
        if not model.stem:
            raise ValueError("loop SFT trains the stem layout (lora_mode='stem')")
        if not sup_rows:
            raise ValueError("no supervised rows")
        self.m, self.sup, self.ret, self.cfg, self.out, self.log = model, list(sup_rows), list(ret_rows), cfg, \
            Path(out), log
        for r in self.sup + self.ret:
            check_row(r)
        self.none = {L: {} for L in model.layers}
        model.control = bool(cfg.control)
        if model.loop is None:
            model.set_loop(model.new_loop())
        init_t = LP.loop_to_tensors(model.loop)
        self.opt = T.new_opt(init_t)
        self.ema = {k: v.copy() for k, v in init_t.items()} if float(cfg.ema_decay) > 0.0 else None
        self.famo = FAMO(lr=cfg.famo_lr, gamma=cfg.famo_gamma) if cfg.famo else None
        self.step = 0
        self.stop_id = getattr(model, "stop_id", None)
        self.eos_id = getattr(model, "eos_id", None)
        if int(cfg.long_row_tokens) > 0 and not cfg.control and int(cfg.long_row_max_passes) < 2:
            raise ValueError("long_row_max_passes must be >= 2 (T = 1 trains nothing in stem mode)")
        if cfg.guard_eos and (self.eos_id is None or self.stop_id is None or float(cfg.lam_stop) <= 0.0):
            raise ValueError("guard_eos needs lam_stop > 0 and the model's stop_id and eos_id")
        if not (0.0 <= float(cfg.anchor_dropout) <= 1.0):
            raise ValueError(f"anchor_dropout {cfg.anchor_dropout} must be in [0, 1]")
        self.rows_digest = rows_digest(self.sup, self.ret)
        self._curriculum = parse_depth_curriculum(cfg.depth_curriculum)
        self._cursor_cache = {0: (0, 0)}  # step -> (sup_cursor, ret_cursor) for independent_cursors

    # ---- data order (deterministic in (seed, step))
    def _perm(self, n, epoch, salt):
        return np.random.default_rng([self.cfg.seed, salt, epoch]).permutation(n)

    def _cursors_at(self, step):
        if step in self._cursor_cache:
            return self._cursor_cache[step]
        s0 = max(k for k in self._cursor_cache if k <= step)
        sc, rc = self._cursor_cache[s0]
        for s in range(s0, step):
            rng = random.Random(self.cfg.seed * 1_000_003 + s)
            for _ in range(self.cfg.rows_per_step):
                if bool(self.ret) and rng.random() < self.cfg.ret_frac:
                    rc += 1
                else:
                    sc += 1
            self._cursor_cache[s + 1] = (sc, rc)
        return sc, rc

    def plan(self, step):
        """[(row, depth)] for optimizer step `step`: replayable from the seed alone."""
        rng = random.Random(self.cfg.seed * 1_000_003 + step)
        picks = []
        if self.cfg.independent_cursors:
            sc, rc = self._cursors_at(step)
            for _ in range(self.cfg.rows_per_step):
                use_ret = bool(self.ret) and rng.random() < self.cfg.ret_frac
                if use_ret:
                    pool, salt, k = self.ret, 2, rc
                    rc += 1
                else:
                    pool, salt, k = self.sup, 1, sc
                    sc += 1
                perm = self._perm(len(pool), k // len(pool), salt)
                picks.append(pool[int(perm[k % len(pool)])])
            self._cursor_cache[step + 1] = (sc, rc)
        else:
            for j in range(self.cfg.rows_per_step):
                use_ret = bool(self.ret) and rng.random() < self.cfg.ret_frac
                pool, salt = (self.ret, 2) if use_ret else (self.sup, 1)
                k = step * self.cfg.rows_per_step + j
                perm = self._perm(len(pool), k // len(pool), salt)
                picks.append(pool[int(perm[k % len(pool)])])
        groups = pass_groups(picks, self.cfg.rows_per_pass, self.cfg.pass_tokens)
        if self.cfg.control:
            return [(g, 1) for g in groups]
        out = []
        for g in groups:
            if self._curriculum:
                d = sample_depth_curriculum(rng, step, self._curriculum)
            else:
                d = sample_depth(rng, self.cfg.max_train_passes, self.cfg.t2_prob)
            if (int(self.cfg.long_row_tokens) > 0
                    and sum(len(r["input_ids"]) - 1 for r in g) > int(self.cfg.long_row_tokens)):
                d = min(d, int(self.cfg.long_row_max_passes))
            out.append((g, d))
        return out

    # ---- objective
    def _has_v2_head_opts(self):
        cfg = self.cfg
        return (
            float(cfg.diff_ce_gamma) > 0.0
            or float(cfg.sel_kl_high_ent_mult) != 1.0
            or float(cfg.lam_halt) > 0.0
            or bool(cfg.deep_sup_weights)
            or float(cfg.lam_redi) > 0.0
            or bool(cfg.famo)
            or cfg.stage != "sft"
        )

    def _compute_opdvr_teachers(self, rows):
        """Resolve per-row (rel, idx, lp) from precomputed fields or deeper T=max(3, spec.passes) forward.
        Retention rows (kind='ret') are skipped so they receive pure T=1 KL / stop-guard replay."""
        cfg, m = self.cfg, self.m
        out = [None] * len(rows)
        need = []
        for i, r in enumerate(rows):
            if r.get("kind", "sup") == "ret":
                continue
            if r.get("teacher_topk_idx") is not None and r.get("teacher_topk_lp") is not None:
                o = row_objective(r, cfg)
                rel = np.asarray(r.get("teacher_topk_rel", o["rel"]), np.int64)
                out[i] = (rel, r["teacher_topk_idx"], r["teacher_topk_lp"])
            else:
                need.append(i)
        if need:
            keep_p = m.passes
            try:
                m.passes = max(3, int(m.spec.passes))
                sub = [rows[i] for i in need]
                th, tp = m.final_states(sub, self.none, cfg.scale)
                for j, i in enumerate(need):
                    r = rows[i]
                    o = row_objective(r, cfg)
                    rel = o["rel"]
                    idx, lp, _ = LP.teacher_topk(m, th[j], tp[j], rel + o["ls"] - 1, k=cfg.kl_topk)
                    out[i] = (rel, idx, lp)
            finally:
                m.passes = keep_p
        return out

    def _head(self, rows, metrics, *, depth=None, famo_w=None, opdvr_teachers=None, advantages=None):
        cfg, m = self.cfg, self.m
        eff_depth = int(depth if depth is not None else m.passes)
        v2_head = self._has_v2_head_opts()
        ds_sched = deep_sup_schedule(cfg.deep_sup_weights, eff_depth)
        w_final = ds_sched.get(eff_depth - 1, 1.0) if not cfg.control else 1.0
        fw = famo_w or {}

        def head_fn(i, h, pre, teacher):
            r = rows[i]
            o = row_objective(r, cfg)
            ids, ls, n, sup = r["input_ids"], o["ls"], o["n"], o["sup"]

            if cfg.stage == "opdvr":
                if not sup or opdvr_teachers is None or opdvr_teachers[i] is None:
                    dh, dpre = mx.zeros_like(h), mx.zeros_like(pre)
                    oinfo = {"opdvr_mean": 0.0, "n": 0}
                else:
                    rel_t, idx_t, lp_t = opdvr_teachers[i]
                    dh, dpre, oinfo = opdvr_cross_loop_loss(
                        m, h, pre, ids, ls, teacher_idx=idx_t, teacher_lp=lp_t, rel=rel_t,
                        token_w=r.get("opdvr_token_w"), weight=float(cfg.opdvr_lam),
                    )
                kl_mean, stop_mean = 0.0, 0.0
                thinks = bool(o["spans"])
                guard = cfg.lam_stop > 0 and thinks and self.stop_id is not None and teacher is not None
                want_kl = cfg.lam_kl > 0 and teacher is not None
                if want_kl or guard:
                    rel = o["rel"]
                    pos = np.arange(n) if guard else rel
                    idx, lp, ex = LP.teacher_topk(
                        m, teacher[0], teacher[1], pos + ls - 1, k=cfg.kl_topk,
                        extra_ids=(self.stop_id,) if guard else (),
                    )
                    kl = None
                    if want_kl:
                        sel = mx.array(np.searchsorted(pos, rel).astype(np.int32))
                        kl = {"rel": rel, "idx": idx[sel], "lp": lp[sel], "w": cfg.lam_kl * (0.5 if sup else 1.0)}
                    stop = {"id": self.stop_id, "mask": o["stop_mask"], "ref": ex[:, 0], "w": cfg.lam_stop} if guard else None
                    dh_k, dp_k, kinfo = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=np.zeros(n, np.float32), kl=kl, stop=stop)
                    dh, dpre = dh + dh_k, dpre + dp_k
                    kl_mean = kinfo["kl_mean"]
                    stop_mean = kinfo["stop_mean"]
                metrics.append({"kind": r.get("kind", "sup"), "ce": oinfo["opdvr_mean"], "opdvr": oinfo["opdvr_mean"],
                                "kl": kl_mean, "stop": stop_mean, "tokens": len(ids) - 1, "sup_tokens": o["n_sup"],
                                "depth": eff_depth})
                return dh, dpre, {}

            if cfg.stage == "rltt_sapo":
                if not sup:
                    dh, dpre = mx.zeros_like(h), mx.zeros_like(pre)
                    rinfo = {"rltt_sapo": 0.0, "advantage": 0.0}
                    adv = 0.0
                else:
                    adv = float(advantages[i]) if advantages is not None else float(r.get("advantage", 0.0))
                    off_p = bool(r.get("off_policy", False))
                    olp = r.get("old_logp")
                    if olp is None and off_p:
                        olp = np.zeros(n, dtype=np.float32)
                    elif olp is None and teacher is not None:
                        t_ids = np.asarray(ids[ls:], np.int32)
                        _, _, _, nll_0, _ = LP.teacher_stats(
                            m, teacher[0], teacher[1], np.arange(n) + ls - 1,
                            target_ids=t_ids, want_topk=False, want_entropy=False,
                        )
                        olp = -nll_0
                    elif olp is None:
                        olp = np.zeros(n, dtype=np.float32)
                    mask = r.get("loss_mask")
                    norm_len = float(cfg.dr_grpo_norm_len) if float(cfg.dr_grpo_norm_len) > 0.0 else None
                    dh, dpre, rinfo = rltt_sapo_loss(
                        m, h, pre, ids, ls, old_logp=olp, advantage=adv, mask=mask,
                        tau_pos=cfg.sapo_tau_pos, tau_neg=cfg.sapo_tau_neg,
                        luffy_beta=cfg.luffy_beta, off_policy=off_p,
                        dr_grpo_norm_len=norm_len,
                        weight=float(w_final),
                    )
                kl_mean, stop_mean = 0.0, 0.0
                thinks = bool(o["spans"])
                guard = cfg.lam_stop > 0 and thinks and self.stop_id is not None and teacher is not None
                want_kl = cfg.lam_kl > 0 and teacher is not None
                if want_kl or guard:
                    rel = o["rel"]
                    gids = (self.stop_id, self.eos_id) if cfg.guard_eos else (self.stop_id,)
                    pos = np.arange(n) if guard else rel
                    idx, lp, ex = LP.teacher_topk(
                        m, teacher[0], teacher[1], pos + ls - 1, k=cfg.kl_topk,
                        extra_ids=gids if guard else (),
                    )
                    kl = None
                    if want_kl:
                        sel = mx.array(np.searchsorted(pos, rel).astype(np.int32))
                        kl = {"rel": rel, "idx": idx[sel], "lp": lp[sel], "w": cfg.lam_kl}
                    if guard and cfg.guard_eos:
                        stop = {"ids": list(gids), "mask": o["stop_mask"], "ref": ex, "w": cfg.lam_stop}
                    elif guard:
                        stop = {"id": self.stop_id, "mask": o["stop_mask"], "ref": ex[:, 0], "w": cfg.lam_stop}
                    else:
                        stop = None
                    dh_k, dp_k, kinfo = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=np.zeros(n, np.float32), kl=kl, stop=stop)
                    dh, dpre = dh + dh_k, dpre + dp_k
                    kl_mean = kinfo["kl_mean"]
                    stop_mean = kinfo["stop_mean"]
                metrics.append({"kind": r.get("kind", "sup"), "ce": rinfo["rltt_sapo"],
                                "rltt_sapo": rinfo["rltt_sapo"], "advantage": adv,
                                "kl": kl_mean, "stop": stop_mean, "tokens": len(ids) - 1, "sup_tokens": o["n_sup"],
                                "depth": eff_depth})
                return dh, dpre, {}

            w_kl = cfg.lam_kl * (0.5 if sup else 1.0) * fw.get("kl", 1.0)
            want_kl = w_kl > 0 and (not sup or cfg.kl_on_all)
            thinks = bool(o["spans"])
            guard = cfg.lam_stop > 0 and thinks and self.stop_id is not None
            kl = stop = None

            if not v2_head:
                if want_kl or (cfg.lam_stop > 0 and thinks):
                    rel = o["rel"]
                    gids = (self.stop_id, self.eos_id) if cfg.guard_eos else (self.stop_id,)
                    pos = np.arange(n) if guard else rel
                    idx, lp, ex = LP.teacher_topk(m, teacher[0], teacher[1], pos + ls - 1, k=cfg.kl_topk,
                                                  extra_ids=gids if guard else ())
                    if want_kl:
                        sel = mx.array(np.searchsorted(pos, rel).astype(np.int32))
                        kl = {"rel": rel, "idx": idx[sel], "lp": lp[sel], "w": w_kl}
                    if guard and cfg.guard_eos:
                        stop = {"ids": list(gids), "mask": o["stop_mask"], "ref": ex, "w": cfg.lam_stop}
                    elif guard:
                        stop = {"id": self.stop_id, "mask": o["stop_mask"], "ref": ex[:, 0], "w": cfg.lam_stop}
                dh, dpre, info = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=o["ce_w"], kl=kl, stop=stop)
                metrics.append({"kind": r.get("kind", "sup"), "ce": info["ce_sum"], "kl": info["kl_mean"],
                                "stop": info["stop_mean"], "tokens": len(ids) - 1, "sup_tokens": o["n_sup"]})
                return dh, dpre, {}

            want_diff_ce = sup and float(cfg.diff_ce_gamma) > 0.0
            want_halt = (
                sup and float(cfg.lam_halt) > 0.0 and not cfg.control
                and m.loop is not None and "halt" in m.loop and getattr(m, "_last_s0", None) is not None
            )
            want_ent = want_kl and float(cfg.sel_kl_high_ent_mult) != 1.0
            need_full = guard or want_diff_ce or want_halt
            nll_0 = None
            if want_kl or need_full:
                rel = o["rel"]
                gids = (self.stop_id, self.eos_id) if cfg.guard_eos else (self.stop_id,)
                pos = np.arange(n) if need_full else rel
                t_ids = np.asarray(ids[ls:], np.int32)[pos] if (want_diff_ce or want_halt) else None
                idx, lp, ex, nll_0, ent_0 = LP.teacher_stats(
                    m, teacher[0], teacher[1], pos + ls - 1,
                    k=cfg.kl_topk, extra_ids=gids if guard else (),
                    target_ids=t_ids, want_topk=want_kl, want_entropy=want_ent,
                )
                if want_kl:
                    sel_np = np.searchsorted(pos, rel).astype(np.int32)
                    sel = mx.array(sel_np)
                    kl = {"rel": rel, "idx": idx[sel], "lp": lp[sel], "w": w_kl}
                    if want_ent and ent_0 is not None:
                        ent_rel = ent_0[sel_np]
                        tok_w = np.where(ent_rel > float(cfg.sel_kl_ent_thresh),
                                         float(cfg.sel_kl_high_ent_mult), 1.0).astype(np.float32)
                        kl["token_w"] = mx.array(tok_w)
                if guard and cfg.guard_eos:
                    stop = {"ids": list(gids), "mask": o["stop_mask"], "ref": ex,
                            "w": cfg.lam_stop * fw.get("stop", 1.0)}
                elif guard:
                    stop = {"id": self.stop_id, "mask": o["stop_mask"], "ref": ex[:, 0],
                            "w": cfg.lam_stop * fw.get("stop", 1.0)}

            ce_w = o["ce_w"].copy()
            if want_diff_ce and nll_0 is not None:
                active = ce_w > 0
                if active.any():
                    dw = 1.0 + float(cfg.diff_ce_gamma) * np.clip(nll_0[active], 0.0, 4.0)
                    dw = dw / max(float(np.mean(dw)), 1e-8)
                    ce_w[active] = (ce_w[active] * dw).astype(np.float32)
            ce_famo_mult = fw.get("ce_t2" if eff_depth <= 2 else "ce_t3", 1.0)
            ce_scale = float(w_final) * float(ce_famo_mult)
            if ce_scale != 1.0:
                ce_w = (ce_w * np.float32(ce_scale)).astype(np.float32)

            dh, dpre, info = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=ce_w, kl=kl, stop=stop)
            redi_loss = None
            err_mask = r.get("error_mask")
            if err_mask is None:
                err_mask = r.get("redi_mask")
            if float(cfg.lam_redi) > 0.0 and err_mask is not None:
                dh_r, dp_r, r_info = redi_critical_token_loss(
                    m, h, pre, ids, ls, err_mask,
                    weight=float(cfg.lam_redi) * fw.get("redi", 1.0), clip_nll=cfg.redi_clip,
                )
                dh = dh + dh_r
                dpre = dpre + dp_r
                redi_loss = r_info["redi_mean"]
            out_info = {}
            halt_loss = 0.0
            if want_halt and nll_0 is not None:
                active_mask = (o["ce_w"] > 0).astype(np.float32)
                halt_loss, d_pw, d_pb = LP.halt_probe_loss_and_grads(
                    m._last_s0[0][i], m.loop["halt"], ls, n, active_mask, nll_0, info["nll"],
                    lam_halt=cfg.lam_halt * fw.get("halt", 1.0), margin=cfg.halt_margin,
                )
                out_info["halt_grads"] = {"proj_w": d_pw, "proj_b": d_pb}
            ce_report = info["ce_sum"] / ce_scale if ce_scale > 0 else info["ce_sum"]
            met = {"kind": r.get("kind", "sup"), "ce": ce_report, "kl": info["kl_mean"],
                   "stop": info["stop_mean"], "tokens": len(ids) - 1, "sup_tokens": o["n_sup"],
                   "depth": eff_depth}
            if want_halt:
                met["halt"] = halt_loss
            if redi_loss is not None:
                met["redi"] = redi_loss
            metrics.append(met)
            return dh, dpre, out_info
        return head_fn

    def _inter_head(self, rows, depth, *, famo_w=None, advantages=None):
        cfg, m = self.cfg, self.m
        # Intermediate passes lack per-pass teacher / old_logp, so skip deep supervision in OPDVR and RLTT+SAPO.
        if not cfg.deep_sup_weights or depth < 3 or cfg.control or cfg.stage in ("opdvr", "rltt_sapo"):
            return None
        ds_sched = deep_sup_schedule(cfg.deep_sup_weights, depth)
        fw = famo_w or {}

        def inter_head_fn(i, p_idx, h, pre):
            w_p = float(ds_sched.get(p_idx, 0.0))
            r = rows[i]
            o = row_objective(r, cfg)
            ce_mult = fw.get("ce_t2" if p_idx <= 1 else "ce_t3", 1.0)
            ce_w = (o["ce_w"] * np.float32(w_p * ce_mult)).astype(np.float32)
            dh, dpre, _ = LP.head_ce_kl(m, h, pre, r["input_ids"], o["ls"], ce_w=ce_w)
            return dh, dpre, {}

        return inter_head_fn

    def need_teacher(self):
        return (
            self.cfg.lam_kl > 0
            or self.cfg.lam_stop > 0
            or float(self.cfg.diff_ce_gamma) > 0.0
            or float(self.cfg.lam_halt) > 0.0
            or self.cfg.stage == "rltt_sapo"
        )

    # ---- one optimizer step
    def train_step(self):
        cfg, m = self.cfg, self.m
        t0 = time.perf_counter()
        prof0 = dict(_block.PROF)
        qmm_calls0 = int(_block.STATS.get("qmm_host_calls", 0))
        t_head_acc = [0.0]
        t_rows_grads_acc = 0.0
        t_opdvr_teacher_acc = 0.0
        acc, metrics, depths, rdivs, rlds = None, [], [], [], []
        famo_w = self.famo.weights() if self.famo is not None else {}
        m.lam_router_div = float(cfg.lam_router_div) * famo_w.get("router_div", 1.0)
        m.router_div_target = float(cfg.router_div_target)
        m.lam_rld = float(cfg.lam_rld) * famo_w.get("rld", 1.0)
        m.rld_floor = float(cfg.rld_floor)
        m.rld_ceiling = float(cfg.rld_ceiling)
        lora_frozen = bool(int(cfg.phase_a_steps) > 0 and self.step < int(cfg.phase_a_steps) and not cfg.control)
        drop_rng = random.Random(int(cfg.seed) * 2_000_033 + self.step)
        carries = []
        try:
            for g_idx, (rows, depth) in enumerate(self.plan(self.step)):
                if cfg.stage == "opdvr":
                    top0 = time.perf_counter()
                    opdvr_teachers = self._compute_opdvr_teachers(rows)
                    t_opdvr_teacher_acc += time.perf_counter() - top0
                else:
                    opdvr_teachers = None
                advantages = None
                if cfg.stage == "rltt_sapo":
                    if all(r.get("advantage") is not None for r in rows):
                        advantages = np.asarray([float(r["advantage"]) for r in rows], dtype=np.float32)
                    elif any("reward" in r for r in rows):
                        gids = [r.get("group_id") for r in rows] if any("group_id" in r for r in rows) else None
                        advantages = counterfactual_depth_advantages(
                            [float(r.get("reward", 0.0)) for r in rows],
                            [float(r.get("reward_t1_mean", 0.0)) for r in rows],
                            group_ids=gids,
                            shrinkage_kappa=cfg.rloo_shrinkage_kappa,
                        )
                    else:
                        advantages = np.asarray([float(r.get("advantage", 0.0)) for r in rows], dtype=np.float32)
                m.passes = depth
                depths.append(depth)
                if float(cfg.s0_jitter_prob) > 0.0 and float(cfg.s0_jitter_std) > 0.0 and not cfg.control:
                    m.s0_jitter = (float(cfg.s0_jitter_prob), float(cfg.s0_jitter_std),
                                   int(cfg.seed) * 1_000_003 + self.step * 997 + g_idx)
                else:
                    m.s0_jitter = None
                raw_head = self._head(rows, metrics, depth=depth, famo_w=famo_w,
                                      opdvr_teachers=opdvr_teachers, advantages=advantages)
                raw_inter = self._inter_head(rows, depth, famo_w=famo_w, advantages=advantages)

                def _timed_head(i, h, pre, teacher, _fn=raw_head):
                    th0 = time.perf_counter()
                    out = _fn(i, h, pre, teacher)
                    t_head_acc[0] += time.perf_counter() - th0
                    return out

                _timed_inter = None
                if raw_inter is not None:
                    def _timed_inter(i, p_idx, h, pre, _fn=raw_inter):
                        th0 = time.perf_counter()
                        out = _fn(i, p_idx, h, pre)
                        t_head_acc[0] += time.perf_counter() - th0
                        return out

                has_sup = any(r.get("kind", "sup") == "sup" for r in rows)
                fc = bool((not lora_frozen) and (not cfg.control) and depth >= 2 and has_sup
                          and float(cfg.anchor_dropout) > 0.0 and drop_rng.random() < float(cfg.anchor_dropout))
                carries.append(fc)
                trg0 = time.perf_counter()
                res = m.rows_grads_fn(
                    rows, self.none, cfg.scale,
                    _timed_head,
                    teacher=self.need_teacher(),
                    inter_head_fn=_timed_inter,
                    force_carry=fc,
                )
                t_rows_grads_acc += time.perf_counter() - trg0
                for _, info in res:
                    if info["route_flips_recompute"]:
                        raise RuntimeError("router replay mismatch on recompute")
                    g = info["loop_grads"]
                    acc = g if acc is None else {k: (acc[k] + g[k]).astype(np.float32) for k in acc}
                    if "router_div" in info:
                        rdivs.append(info["router_div"])
                    if "rld" in info:
                        rlds.append(info["rld"])
        finally:
            m.s0_jitter = None
            m.lam_router_div = 0.0
            m.lam_rld = 0.0
        t_opt0 = time.perf_counter()
        entry_mult = LP.cosine_lr(self.step, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio)
        if lora_frozen:
            lora_mult = 0.0
        elif int(cfg.phase_a_steps) > 0 and not cfg.control:
            lora_mult = LP.cosine_lr(
                self.step - int(cfg.phase_a_steps), max(1, cfg.steps - int(cfg.phase_a_steps)),
                cfg.warmup_frac, cfg.min_lr_ratio,
            )
        else:
            lora_mult = entry_mult
        lr_of, wd_of = lr_groups(cfg, entry_mult, lora_mult, step=self.step)
        params = LP.loop_to_tensors(m.loop)
        frozen_of = (lambda k: k.startswith("loop.core.") or k.startswith("loop.coda.")) if lora_frozen else None
        step_of = (
            lambda k, t: max(1, t - int(cfg.phase_a_steps))
            if (int(cfg.phase_a_steps) > 0 and not cfg.control
                and (k.startswith("loop.core.") or k.startswith("loop.coda.")))
            else t
        )
        sq = {"gate_gs": 0.0, "gate_other": 0.0, "entry_proj": 0.0, "lora": 0.0}
        for k, v in acc.items():
            if frozen_of is not None and frozen_of(k):
                continue
            sq[param_group_of(k)] += float(np.sum((v / cfg.rows_per_step) ** 2))
        clip_of = (
            (lambda gk: cfg.gate_clip if gk in ("gate_gs", "gate_other") else cfg.clip)
            if float(cfg.gate_clip) > 0.0 else None
        )
        if cfg.optimizer == "lora_muon":
            new, self.opt, st = LP.step_lora_muon(
                params, acc, cfg.rows_per_step, self.opt, lr_of=lr_of,
                group_of=param_group_of, wd_of=wd_of, frozen_of=frozen_of, step_of=step_of,
                clip=cfg.clip, clip_of=clip_of, muon_beta=cfg.muon_beta,
            )
        else:
            new, self.opt, st = LP.clip_and_adam_groups(
                params, acc, cfg.rows_per_step, self.opt, lr_of=lr_of,
                group_of=param_group_of, wd_of=wd_of, frozen_of=frozen_of, step_of=step_of,
                clip=cfg.clip, clip_of=clip_of,
            )
        if self.ema is not None:
            d_val = float(cfg.ema_decay)
            if cfg.ema_warmup:
                eff_step = max(0, self.step - int(cfg.phase_a_steps))
                d_val = min(d_val, (1.0 + eff_step) / (10.0 + eff_step))
            d = np.float32(d_val)
            one_m_d = np.float32(1.0) - d
            for k in new:
                self.ema[k] = (d * self.ema[k] + one_m_d * new[k]).astype(np.float32)
        m.set_loop(LP.tensors_to_loop(new, m.spec))
        m.passes = 1 if cfg.control else m.spec.passes
        self.step += 1
        t_opt_s = time.perf_counter() - t_opt0
        prof_delta = {
            k: round(float(_block.PROF[k] - prof0.get(k, 0.0)), 4)
            for k in _block.PROF
            if _block.PROF[k] - prof0.get(k, 0.0) > 1e-6
        }
        prof_delta["t_backbone_fwd_bwd"] = round(max(0.0, float(t_rows_grads_acc - t_head_acc[0])), 4)
        prof_delta["t_head"] = round(float(t_head_acc[0]), 4)
        prof_delta["t_opdvr_teacher"] = round(float(t_opdvr_teacher_acc), 4)
        prof_delta["t_rows_grads"] = round(float(t_rows_grads_acc), 4)
        prof_delta["t_optimizer"] = round(float(t_opt_s), 4)
        prof_delta["qmm_host_calls"] = int(_block.STATS.get("qmm_host_calls", 0)) - qmm_calls0
        sup = [x for x in metrics if x["kind"] == "sup"]
        rec = {"event": "step", "step": self.step, "depths": depths, "force_carry": any(carries),
               "lora_frozen": lora_frozen, "lr_mult": entry_mult, "lora_lr_mult": lora_mult,
               "ce": float(np.mean([x["ce"] for x in sup])) if sup else None,
               "kl": float(np.mean([x["kl"] for x in metrics])), "stop": float(np.mean([x["stop"] for x in metrics])),
               "rows": len(metrics), "ret_rows": len(metrics) - len(sup), "tokens": sum(x["tokens"] for x in metrics),
               "grad_norm": st["grad_norm"],
               "grad_norm_gate_gs": math.sqrt(sq["gate_gs"]),
               "grad_norm_gate_other": math.sqrt(sq["gate_other"]),
               "grad_norm_entry_proj": math.sqrt(sq["entry_proj"]),
               "grad_norm_entry": math.sqrt(sq["gate_gs"] + sq["entry_proj"]),
               "grad_norm_lora": math.sqrt(sq["lora"]),
               "clip_scales": st.get("group_clip_scales"),
               "t_step_s": time.perf_counter() - t0,
               "peak_gb": mx.get_peak_memory() / 1e9, "entry": LP.entry_stats(m.loop), "prof": prof_delta}
        if rdivs:
            rec["router_div"] = float(np.mean(rdivs))
        if rlds:
            rec["rld"] = float(np.mean(rlds))
        halts = [x["halt"] for x in metrics if "halt" in x]
        if halts:
            rec["halt"] = float(np.mean(halts))
        redis = [x["redi"] for x in metrics if "redi" in x]
        if redis:
            rec["redi"] = float(np.mean(redis))
        opdvrs = [x["opdvr"] for x in metrics if "opdvr" in x]
        if opdvrs:
            rec["opdvr"] = float(np.mean(opdvrs))
        sapos = [x["rltt_sapo"] for x in metrics if "rltt_sapo" in x]
        if sapos:
            rec["rltt_sapo"] = float(np.mean(sapos))
        if self.famo is not None:
            curr_famo = {}
            ce_t2 = [x["ce"] for x in sup if x.get("depth", 2) <= 2]
            ce_t3 = [x["ce"] for x in sup if x.get("depth", 2) >= 3]
            if ce_t2:
                curr_famo["ce_t2"] = float(np.mean(ce_t2))
            if ce_t3:
                curr_famo["ce_t3"] = float(np.mean(ce_t3))
            if cfg.lam_kl > 0:
                curr_famo["kl"] = rec["kl"]
            if redis:
                curr_famo["redi"] = rec["redi"]
            if cfg.lam_stop > 0:
                curr_famo["stop"] = rec["stop"]
            if rdivs:
                curr_famo["router_div"] = rec["router_div"]
            if halts:
                curr_famo["halt"] = rec["halt"]
            if rlds:
                curr_famo["rld"] = rec["rld"]
            rec["famo_weights"] = self.famo.update(curr_famo)
        budget = gate_budget(cfg, self.step)
        rec["gate_budget"] = budget
        for e in rec["entry"].values():
            e["gs_budget_frac"] = e["gs_mean_abs"] / budget if budget > 0 else None
        return rec

    # ---- checkpoints
    def save(self, extra=None):
        d = self.out / "ckpt" / f"step-{self.step:06d}"
        d.mkdir(parents=True, exist_ok=False)
        LP.save_loop(d / "loop", self.m.spec, self.m.loop, training={"step": self.step, "cfg": asdict(self.cfg)})
        if self.ema is not None:
            LP.save_loop(
                d / "loop_ema", self.m.spec, LP.tensors_to_loop(self.ema, self.m.spec),
                training={"step": self.step, "cfg": asdict(self.cfg), "ema": True, "ema_decay": self.cfg.ema_decay},
            )
        opt_t = {f"m.{k}": v for k, v in self.opt["m"].items()} | {f"v.{k}": v for k, v in self.opt["v"].items()}
        if self.opt.get("muon_m"):
            opt_t.update({f"muon_m.{k}": v for k, v in self.opt["muon_m"].items()})
        osha = T.save_tensors(opt_t, d / "optimizer.safetensors")
        state_obj = {
            "step": self.step, "adam_t": self.opt["t"], "optimizer_sha256": osha,
            "cfg": asdict(self.cfg), "rows_digest": self.rows_digest,
            **({"has_ema": True} if self.ema is not None else {}),
            **({"famo": self.famo.state_dict()} if self.famo is not None else {}),
            **(extra or {}),
        }
        (d / "state.json").write_text(json.dumps(state_obj, indent=1) + "\n")
        return d

    def load(self, ckpt):
        d = Path(ckpt)
        st = json.loads((d / "state.json").read_text())
        if T.file_sha256(d / "optimizer.safetensors") != st["optimizer_sha256"]:
            raise ValueError(f"{d}: optimizer sha256 mismatch")
        spec, loop = LP.load_loop(d / "loop")
        if spec != self.m.spec:
            raise ValueError(f"{d}: loop spec {spec} != {self.m.spec}")
        saved, now = st.get("cfg") or {}, asdict(self.cfg)
        saved = {**{k: v for k, v in asdict(SFTConfig()).items() if k not in saved}, **saved}  # fields added later
        for d_cfg in (saved, now):
            if "deep_sup_weights" in d_cfg:
                d_cfg["deep_sup_weights"] = parse_deep_sup_weights(d_cfg["deep_sup_weights"])
        diff = {k: (saved.get(k), now.get(k)) for k in sorted(set(saved) | set(now)) if saved.get(k) != now.get(k)}
        if diff:  # e.g. the control resumed without --control would silently train a hybrid
            raise ValueError(f"{d}: resume config differs from the checkpoint's (saved, now): {diff}")
        if st.get("rows_digest") != self.rows_digest:
            raise ValueError(f"{d}: resume rows differ from the checkpoint's (rows_digest {st.get('rows_digest')} != "
                             f"{self.rows_digest}): same rows files, --val-rows and order are required")
        self.m.set_loop(loop)
        ot = T.load_tensors(d / "optimizer.safetensors")
        keys = set(LP.loop_to_tensors(loop))
        self.opt = {"t": int(st["adam_t"]), "m": {k: ot[f"m.{k}"] for k in keys}, "v": {k: ot[f"v.{k}"] for k in keys}}
        muon_m = {k[len("muon_m."):]: v for k, v in ot.items() if k.startswith("muon_m.")}
        if muon_m:
            self.opt["muon_m"] = muon_m
        if float(self.cfg.ema_decay) > 0.0:
            if (d / "loop_ema" / "loop_config.json").is_file():
                _, ema_loop = LP.load_loop(d / "loop_ema")
                self.ema = LP.loop_to_tensors(ema_loop)
            else:
                self.ema = LP.loop_to_tensors(loop)
        if self.famo is not None and "famo" in st:
            self.famo.load_state_dict(st["famo"])
        self.step = int(st["step"])
        return st

    def run(self, until, *, ckpt_every=100, on_step=None):
        while self.step < until:
            rec = self.train_step()
            self.log(rec)
            # checkpoint BEFORE on_step (val / probe val, up to ~45 min): benchmarks can start on it at once, and a crash
            # or stop during the val never loses the step's weights (the val does not change them)
            if self.step % ckpt_every == 0 or self.step == until:
                self.log({"event": "ckpt", "step": self.step, "dir": str(self.save())})
            if on_step:
                on_step(rec)


def precompute_old_logp(model, rows, *, passes, scale=2.0, batch=2, batch_tokens=0, only_missing=False,
                        require_rollout_passes=False, parity_out=None):
    """Compute exact per-token log p(y_t | x, y_{<t}) under the current LoopModel weights for RLTT+SAPO.
    On-policy supervised rows are evaluated at each row's exact ``rollout_passes`` depth (when
    ``require_rollout_passes=True``, raises ValueError if missing so T=2 rollouts are never silently
    recomputed at T=3). When rows already carry captured serving ``old_logp``, records Spark-vs-MLX
    parity diagnostics into ``parity_out`` before updating; off-policy LUFFY rows get zeros."""
    none = {L: {} for L in model.layers}
    keep = model.passes
    by_depth = {}
    count = 0
    for r in rows:
        if r.get("kind", "sup") == "ret":
            continue
        if only_missing and r.get("old_logp") is not None:
            continue
        n = len(r["input_ids"]) - int(r["loss_start"])
        if bool(r.get("off_policy", False)):
            r["old_logp"] = np.zeros(n, dtype=np.float32)
            count += 1
            continue
        rp = r.get("rollout_passes")
        if rp is None:
            if require_rollout_passes:
                raise ValueError(
                    f"on-policy RLTT row {r.get('id')!r} missing rollout_passes; refusing to assume passes={passes}"
                )
            d = int(passes)
        else:
            d = int(rp)
        by_depth.setdefault(d, []).append(r)
    if not by_depth:
        if parity_out is not None:
            parity_out.update({"depths_used": {}, "compared_rows": 0})
        return count
    diffs = []
    compared_rows = 0
    try:
        for d, group_rows in by_depth.items():
            model.passes = d
            for grp in pass_groups(group_rows, batch, batch_tokens):
                for r, lp in zip(grp, model.logprobs_batched(grp, none, scale)):
                    new_lp = np.asarray(lp, dtype=np.float32)
                    prev_lp = r.get("old_logp")
                    if prev_lp is not None and len(prev_lp) == len(new_lp):
                        diffs.append(np.abs(new_lp - np.asarray(prev_lp, dtype=np.float32)))
                        compared_rows += 1
                    r["old_logp"] = new_lp
                    count += 1
    finally:
        model.passes = keep
    if parity_out is not None:
        parity_out["depths_used"] = {int(k): len(v) for k, v in sorted(by_depth.items())}
        parity_out["compared_rows"] = int(compared_rows)
        if diffs:
            cat = np.concatenate(diffs)
            parity_out["mean_abs_diff"] = round(float(np.mean(cat)), 6)
            parity_out["p95_abs_diff"] = round(float(np.percentile(cat, 95)), 6)
            parity_out["max_abs_diff"] = round(float(np.max(cat)), 6)
    return count


def _mean_nll_from_lps(grp, lps):
    vals = []
    for r, lp in zip(grp, lps):
        lp = np.asarray(lp, np.float64)
        if r.get("loss_mask") is not None:  # multi-turn: the supervised (assistant) tokens only
            lp = lp[np.asarray(r["loss_mask"][int(r["loss_start"]):], bool)]
        vals.append(float(-np.mean(lp)))
    return vals


def val_nll(model, rows, depths, scale=2.0, batch=2, *, zero_gates=False, batch_tokens=0, ablate=None,
            prefixes=None):
    """Mean supervised NLL (a masked row: over its loss_mask tokens) of held-out rows at each depth (T = 1 is the stock
    model in stem mode). When `prefixes` (a list of per-group dicts from model.eval_prefix_group) is supplied in stem
    non-control mode, skips recomputing the frozen L20/prelude/pass-0 prefix across arms (bitwise exact)."""
    out, none = {}, {L: {} for L in model.layers}
    keep, keep_loop = model.passes, model.loop
    if zero_gates:
        ablate = LP.zero_loop
    if ablate is not None:
        model.set_loop(ablate(keep_loop))
    groups = pass_groups(rows, batch, batch_tokens)
    use_prefix = (
        prefixes is not None
        and len(prefixes) == len(groups)
        and getattr(model, "stem", False)
        and not getattr(model, "control", False)
    )
    try:
        for t in depths:
            model.passes = t
            vals = []
            for gi, grp in enumerate(groups):
                lps = (
                    model.logprobs_from_prefix(grp, prefixes[gi], scale)
                    if use_prefix
                    else model.logprobs_batched(grp, none, scale)
                )
                vals.extend(_mean_nll_from_lps(grp, lps))
            out[int(t)] = float(np.mean(vals)) if vals else None
    finally:
        model.passes = keep
        if ablate is not None:
            model.set_loop(keep_loop)
    return out


def val_nll_all_arms(model, rows, depths, scale=2.0, batch=2, *, batch_tokens=0, control=False,
                     t1_cache=None):
    """Evaluate all val arms (depths, gates0, anchor_only) sharing the exact frozen prefix **group-outer,
    arms-inner** so only one group's prefix lives in VRAM at a time. Caches checkpoint-independent T=1
    stock NLL in ``t1_cache`` keyed by ``(input_ids, loss_start, loss_mask, scale)``."""
    if control or not getattr(model, "stem", False):
        nll = val_nll(model, rows, depths, scale, batch, batch_tokens=batch_tokens)
        return nll, None, None
    groups = pass_groups(rows, batch, batch_tokens)
    row_key = None
    if t1_cache is not None:
        sig = [
            [
                [int(x) for x in r["input_ids"]],
                int(r["loss_start"]),
                [int(x) for x in r["loss_mask"]] if r.get("loss_mask") is not None else None,
            ]
            for r in rows
        ]
        row_key = hashlib.sha256(json.dumps({"scale": float(scale), "rows": sig}).encode()).hexdigest()[:24]

    run_depths = list(depths)
    nll = {}
    if 1 in run_depths and t1_cache is not None and row_key in t1_cache:
        nll[1] = t1_cache[row_key]
        run_depths = [t for t in run_depths if t != 1]

    loop_ts = [t for t in depths if t >= 2]
    vals_by_depth = {int(t): [] for t in run_depths}
    g0_vals, anc_vals = [], []
    keep, keep_loop = model.passes, model.loop
    zero_loop = LP.zero_loop(keep_loop) if loop_ts else None
    anc_loop = LP.anchor_only_loop(keep_loop) if loop_ts else None
    try:
        for grp in groups:
            pfx = model.eval_prefix_group(grp, scale)
            for t in run_depths:
                model.set_loop(keep_loop)
                model.passes = int(t)
                vals_by_depth[int(t)].extend(_mean_nll_from_lps(grp, model.logprobs_from_prefix(grp, pfx, scale)))
            if loop_ts:
                model.passes = 2
                model.set_loop(zero_loop)
                g0_vals.extend(_mean_nll_from_lps(grp, model.logprobs_from_prefix(grp, pfx, scale)))
                model.set_loop(anc_loop)
                anc_vals.extend(_mean_nll_from_lps(grp, model.logprobs_from_prefix(grp, pfx, scale)))
            del pfx
    finally:
        model.passes = keep
        model.set_loop(keep_loop)

    for t in run_depths:
        nll[int(t)] = float(np.mean(vals_by_depth[int(t)])) if vals_by_depth[int(t)] else None
    if 1 in nll and t1_cache is not None and row_key is not None:
        t1_cache[row_key] = nll[1]
    g0 = float(np.mean(g0_vals)) if (loop_ts and g0_vals) else None
    anc = {2: float(np.mean(anc_vals)) if anc_vals else None} if loop_ts else None
    return nll, g0, anc


def estimate(times, steps):
    """The estimation-postmortem rule: project from the p90 of real step times, plus 15 %."""
    t = np.asarray(times, np.float64)
    p50, p90 = float(np.percentile(t, 50)), float(np.percentile(t, 90))
    return {"p50_s": p50, "p90_s": p90, "projected_h": math.ceil(steps * p90 * 1.15 / 360) / 10}
