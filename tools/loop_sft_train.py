#!/usr/bin/env python3
"""Looped DeepSeek SFT (looped-Qwen layout) on cached boundary-20 entries: docs/LOOP_SFT.md.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-sft -- python tools/loop_sft_train.py \
      --pack <pack view> --entries <roots> --rows loopdata/rows.jsonl --core 24-31 --max-train-passes 3 \
      --steps 600 --out runs/loop-sft [--time-steps 10] [--resume runs/loop-sft/ckpt/step-000100]

The file name ends in ..._train.py; tools/run_guard.sh matches 'r0_train.py', so wrap it with your own guard or rename.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
sys.path.insert(0, str(TREE / "tools"))
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as S  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402

THINK_END_ID = 128822  # '</think>' in the DeepSeek-V4.1 tokenizer (loop_data_build checks it)
EOS_ID = 1  # '<｜end▁of▁sentence｜>' in the DeepSeek-V4.1 tokenizer


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entries", required=True, help="boundary-20 entry root(s), comma-separated")
    ap.add_argument("--rows", action="append", required=True, help="rows.jsonl from tools/loop_data_build.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default=None, choices=("12m", "41m", "53m"),
                    help="R6 v2 architecture preset ('12m', '41m', '53m'); individual flags override preset defaults")
    ap.add_argument("--core", default=None, help="inclusive core span inside 21-39 (default: 24-35 for preset, else 24-31)")
    ap.add_argument("--max-train-passes", type=int, default=3)
    ap.add_argument("--t2-prob", type=float, default=0.65)
    ap.add_argument("--ret-frac", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--rows-per-step", type=int, default=2)
    ap.add_argument("--rows-per-pass", type=int, default=2)
    ap.add_argument("--pass-tokens", type=int, default=0,
                    help="> 0: micro-batch rows by this token budget instead of --rows-per-pass (one pass has a large "
                         "fixed cost; activation memory grows ~3 MB/token at T = 3)")
    ap.add_argument("--lr", type=float, default=1e-4, help="entry mixers A/B (the gates use lr * --gate-lr-mult)")
    ap.add_argument("--gate-lr-mult", type=float, default=20.0,
                    help="entry gates gs/gm train at lr * this; Adam caps a zero-init gate at sum(lr_t), so at 1x the "
                         "gate cannot pass ~0.017 in 300 steps (docs/LOOP_SFT.md)")
    ap.add_argument("--entry-aux-lr-mult", type=float, default=0.0,
                    help="> 0: LR mult for non-carry entry scalars (norm_s, norm_a, h_loop, gm) so high --gate-lr-mult "
                         "applies only to gs/tau_gs_delta/pre_beta")
    ap.add_argument("--lora-lr", type=float, default=3e-5, help="core / coda LoRA")
    ap.add_argument("--lora-b-lr-mult", type=float, default=1.0,
                    help="LoRA+ LR multiplier on *.lora_b (1.0 = v1 default; 10.0 = R6 v2)")
    ap.add_argument("--router-lr", type=float, default=0.0,
                    help="> 0: dedicated LR for router_bias, IterAdaLN, mHC deltas, tau_lora_scale, halt")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--gate-clip", type=float, default=0.0,
                    help="> 0: dedicated grad clip for gate/norm/router/adaln group (0.5 in R6)")
    ap.add_argument("--optimizer", default=None, choices=("lora_muon", "lora_plus"),
                    help="optimizer (default: lora_muon for v2, lora_plus for v1)")
    ap.add_argument("--muon-beta", type=float, default=0.95, help="Nesterov momentum beta for LoRA-Muon / Muon")
    ap.add_argument("--famo", action="store_true", help="enable O(1) FAMO adaptive loss balancer")
    ap.add_argument("--famo-lr", type=float, default=0.025)
    ap.add_argument("--famo-gamma", type=float, default=1e-3)
    ap.add_argument("--gora-probe-steps", type=int, default=0,
                    help="> 0: run pre-step-0 GoRA gradient-sensitivity rank allocation before training")
    ap.add_argument("--stage", default="sft", choices=("sft", "opdvr", "rltt_sapo"),
                    help="training stage: sft | opdvr (cross-loop reverse-KL) | rltt_sapo (RLTT + SAPO + Dr.GRPO)")
    ap.add_argument("--opdvr-lam", type=float, default=1.0)
    ap.add_argument("--sapo-tau-pos", type=float, default=1.0)
    ap.add_argument("--sapo-tau-neg", type=float, default=1.05)
    ap.add_argument("--luffy-beta", type=float, default=0.0)
    ap.add_argument("--dr-grpo-norm-len", type=float, default=0.0,
                    help="> 0: constant Dr.GRPO normalization length (e.g. 4096) to eliminate sequence-length bias")
    ap.add_argument("--rloo-shrinkage-kappa", type=float, default=0.0,
                    help="> 0: leave-one-out shrinkage weight toward reward_t1_mean in counterfactual advantages")
    ap.add_argument("--ema-warmup", action="store_true",
                    help="ramp EMA decay min(ema_decay, (1+step)/(10+step)) to eliminate init-weight lag")
    ap.add_argument("--recompute-old-logp", action="store_true",
                    help="in stage=rltt_sapo, compute exact step-0 LoopModel old_logp for on-policy rows")
    ap.add_argument("--lam-rld", type=float, default=0.0,
                    help="> 0: Recurrent Loop Dynamics (RLD) soft floor/ceiling weight on inter-pass update ratio")
    ap.add_argument("--rld-floor", type=float, default=0.05)
    ap.add_argument("--rld-ceiling", type=float, default=0.50)
    ap.add_argument("--lam-redi", type=float, default=0.0,
                    help="> 0: REDI critical-token negative REINFORCE weight on error-masked failing traces")
    ap.add_argument("--redi-clip", type=float, default=10.0)
    ap.add_argument("--lam-kl", type=float, default=0.2)
    ap.add_argument("--no-kl-on-all", action="store_true", help="KL only on retention rows (looped-Qwen v2 default)")
    ap.add_argument("--kl-window", type=int, default=256)
    ap.add_argument("--kl-topk", type=int, default=128)
    ap.add_argument("--kl-stride", type=int, default=0,
                    help="> 0: also anchor every N-th supervised position to T=1 KL across the full trace")
    ap.add_argument("--lam-stop", type=float, default=0.0, help="one-sided </think> guard on thinking rows (v3 Fix 1)")
    ap.add_argument("--stop-ce-mask-below", type=int, default=0,
                    help="no CE on </think> of a thinking row with fewer reasoning tokens than this")
    ap.add_argument("--stop-id", type=int, default=THINK_END_ID)
    ap.add_argument("--eos-id", type=int, default=EOS_ID)
    ap.add_argument("--guard-eos", action="store_true",
                    help="guard EOS as well as </think> inside thinking spans (needs --lam-stop > 0)")
    ap.add_argument("--long-row-tokens", type=int, default=0,
                    help="> 0: cap depth of micro-batches exceeding this token count")
    ap.add_argument("--long-row-max-passes", type=int, default=2)
    ap.add_argument("--anchor-dropout", type=float, default=0.0,
                    help="Phase B: probability of force_carry=True on supervised T >= 2 micro-batches")
    ap.add_argument("--lora-rank", type=int, default=None)
    ap.add_argument("--lora-ranks", default=None,
                    help="per-layer LoRA ranks, e.g. '24-31:8,32-39:24' (overrides --lora-rank on listed layers)")
    ap.add_argument("--targets", default=None,
                    help="comma-separated LoRA target subset, e.g. 'wq_a,wkv,wo_b,shexp_w1,shexp_w3'")
    ap.add_argument("--entry-rank", type=int, default=None)
    ap.add_argument("--loop-version", type=int, default=None, choices=(1, 2),
                    help="1 = v1 tanh WorkspaceEntry; 2 = R6 sushi-dsv41-loop-v2 RLT WorkspaceEntryV2")
    ap.add_argument("--entry-gate-mode", default=None, choices=("tanh", "rlt"),
                    help="override entry gate mode (default: rlt for v2, tanh for v1)")
    ap.add_argument("--entry-gs-bias", type=float, default=LP.DEFAULT_RLT_GS_BIAS,
                    help="RLT sigmoid bias on gs (default -3.0)")
    ap.add_argument("--sinkhorn-iters", type=int, default=LP.DEFAULT_SINKHORN_ITERS,
                    help="Birkhoff Sinkhorn-Knopp iterations on h_loop (default 10)")
    ap.add_argument("--entry-swiglu", action="store_true", default=None,
                    help="enable SwiGLU mixer (entry.p{q}.a_up) in WorkspaceEntryV2")
    ap.add_argument("--entry-ortho-inj", action="store_true", default=None,
                    help="enable orthogonal state injection (s_orth, unit anchor) in WorkspaceEntryV2")
    ap.add_argument("--bora-blocks", type=int, default=None,
                    help="> 1: enable BoRA block-diagonal mixing (bora_sigma [b, b, r]) on stem LoRA sites")
    ap.add_argument("--pass-split-b", action="store_true", default=None,
                    help="enable pass-split B_p (HydraLoRA) on core stem LoRA/BoRA sites")
    ap.add_argument("--router-pass-split-b", action="store_true", default=None,
                    help="enable pass-split B_p on core MoE router_lora")
    ap.add_argument("--loop-mlp-dim", type=int, default=None,
                    help="> 0: enable Pass-1+ LoopSwiGLU side-branch (blocks.{L}.loop_mlp.*) on core layers")
    ap.add_argument("--use-q-temp", action="store_true", default=None,
                    help="enable per-pass Q-temperature (blocks.{L}.attn.p{q}.q_temp) on core layers")
    ap.add_argument("--use-layerscale-p", action="store_true", default=None,
                    help="enable per-pass LayerScale_p (blocks.{L}.p{q}.layerscale) on core layers")
    ap.add_argument("--freeze-coda-layers", default="",
                    help="comma-separated coda layer IDs to keep completely frozen, e.g. '38,39' (coda=L36-37 only)")
    ap.add_argument("--phase-a-steps", type=int, default=0,
                    help="> 0: Phase A entry-only warmup steps (freeze core/coda LoRA while opening entry gates)")
    ap.add_argument("--phase-a-gate-lr-mult", type=float, default=0.0,
                    help="> 0: override --gate-lr-mult during Phase A entry-only warmup")
    ap.add_argument("--router-bias", action="store_true", default=None,
                    help="enable zero-init MoE router bias adaptation on core & coda")
    ap.add_argument("--shared-router-bias", action="store_true",
                    help="share one router_bias across core passes instead of per-pass p{q}.router_bias")
    ap.add_argument("--router-lora-rank", type=int, default=None,
                    help="> 0: enable core MoE router LoRA (blocks.{L}.ffn.gate.lora_{a,b})")
    ap.add_argument("--router-lora-scale", type=float, default=1.0)
    ap.add_argument("--iter-adaln", action="store_true", default=None,
                    help="enable multiplicative IterAdaLN delta_weight on attn_norm and ffn_norm")
    ap.add_argument("--mhc-deltas", action="store_true", default=None,
                    help="enable per-layer mHC base/scale deltas")
    ap.add_argument("--indexer-lora-rank", type=int, default=None,
                    help="> 0: enable indexer.weights_proj LoRA on core index-source layers")
    ap.add_argument("--tau-lora-scale", action="store_true", default=None,
                    help="enable core horizon scale blocks.{L}.tau_lora_scale [2]")
    ap.add_argument("--halt-probe", action="store_true", default=None,
                    help="enable joint HaltProbe (halt.proj_w [D,1] + halt.proj_b [1])")
    ap.add_argument("--deep-sup-weights", default="",
                    help="comma-separated progressive deep supervision weights, e.g. '0.25,0.75' for T=3")
    ap.add_argument("--diff-ce-gamma", type=float, default=0.0,
                    help="> 0: Pass-0 difficulty-weighted CE (1 + gamma * clip(nll_0, 0, 4), normalized to mean 1)")
    ap.add_argument("--sel-kl-high-ent-mult", type=float, default=1.0,
                    help="< 1.0: selective entropy-weighted KL multiplier on high-entropy tokens (0.1 in R6)")
    ap.add_argument("--sel-kl-ent-thresh", type=float, default=1.0,
                    help="teacher entropy threshold (nats) separating low-entropy from high-entropy KL tokens")
    ap.add_argument("--lam-router-div", type=float, default=0.0,
                    help="> 0: cross-pass routing complementarity regularizer weight (0.02 in R6)")
    ap.add_argument("--router-div-target", type=float, default=0.25,
                    help="cosine overlap target below which router divergence penalty is zero")
    ap.add_argument("--lam-halt", type=float, default=0.0,
                    help="> 0: joint HaltProbe BCE loss weight (0.1 in R6)")
    ap.add_argument("--halt-margin", type=float, default=0.05,
                    help="NLL reduction threshold (nll_0 - nll_T > margin) defining positive HaltProbe targets")
    ap.add_argument("--s0-jitter-prob", type=float, default=0.0,
                    help="probability of injecting relative RMS Gaussian jitter into s_0 before Pass 1 (0.25 in R6)")
    ap.add_argument("--s0-jitter-std", type=float, default=0.015,
                    help="relative RMS std of stochastic s_0 activation jitter")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="> 0: track EMA weights saved to ckpt/step-N/loop_ema (0.985 in R6)")
    ap.add_argument("--independent-cursors", action="store_true",
                    help="advance sup and ret row cursors independently without skipping")
    ap.add_argument("--depth-curriculum", default="",
                    help="staged depth curriculum ('r6' or '0:2=0.5,3=0.5;150:2=0.25,3=0.75;600:2=0.2,3=0.65,4=0.15')")
    ap.add_argument("--scale", type=float, default=2.0, help="LoRA alpha / rank")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--control", action="store_true",
                    help="the matched no-loop control: the same core + coda LoRA and data, trained and used at T = 1")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--val-rows", type=int, default=32, help="supervised rows held out for val NLL by depth")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--probe-val-every", type=int, default=0,
                    help="> 0: also log a cheap 'probe_val' (loop gain on --probe-val-rows of the val rows) every N steps "
                         "between full vals - an early read; the full val stays the pre-registered measurement")
    ap.add_argument("--probe-val-rows", type=int, default=8)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-from", default=None,
                    help="warm-start weights + LoopSpec (e.g. GoRA ranks) from a loop dir or ckpt/step-XXXXXX dir "
                         "at step 0 with a fresh optimizer (for stage transitions: sft -> opdvr -> rltt_sapo)")
    ap.add_argument("--init-ema", action="store_true",
                    help="when --init-from points to a ckpt/step-XXXXXX dir, load loop_ema instead of loop")
    ap.add_argument("--opdvr-npz", action="append", default=[],
                    help="optional .npz shard(s) holding precomputed OPDVR teacher_topk_idx / teacher_topk_lp / old_logp "
                         "keyed by row['shard_key']")
    ap.add_argument("--time-steps", type=int, default=0, help="run N real steps, write timing.json and the projection")
    ap.add_argument("--low-mem", action="store_true", help="keep_ffn_side=False (recompute the FFN side)")
    ap.add_argument("--fast-spec-batch", action="store_true",
                    help="batch frozen spec layer L20 across sub-batch rows (exact, saves 4x L20 host copies)")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=8)
    ap.add_argument("--no-power-check", action="store_true")
    ap.add_argument("--allow-undecontaminated", action="store_true",
                    help="train on rows files without a passing tools/loop_decontam.py receipt (recorded in run.json; "
                         "never for runs whose benchmark scores are reported)")
    return ap.parse_args(argv)


def probe_rows(val, n):
    """n val rows spread evenly over the val list (the val file is stratified by source, in order), never by outcome."""
    if n <= 0 or not val:
        return []
    step = max(1, len(val) // n)
    return val[::step][:n]


def resolve_loop_dir(path, *, prefer_ema=False):
    """Resolve either a direct loop dir (loop_config.json) or a ckpt/step-XXXXXX dir."""
    p = Path(path)
    if (p / "loop_config.json").is_file():
        return p
    if prefer_ema and (p / "loop_ema" / "loop_config.json").is_file():
        return p / "loop_ema"
    if (p / "loop" / "loop_config.json").is_file():
        return p / "loop"
    raise FileNotFoundError(f"no loop_config.json found under {p}")


def load_rows(paths, idx, opdvr_npz=()):
    shard_maps = [np.load(Path(np_path)) for np_path in opdvr_npz]
    rows, missing = [], 0
    for p in paths:
        for line in Path(p).read_text().split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            key = T.tokens_hex(r["input_ids"][:-1])
            if key not in idx:
                missing += 1
                continue
            r["entry"] = idx[key]
            skey = r.get("shard_key")
            if skey and shard_maps:
                for sm in shard_maps:
                    if f"{skey}_topk_ids" in sm and f"{skey}_topk_logprobs" in sm:
                        r["teacher_topk_idx"] = np.asarray(sm[f"{skey}_topk_ids"], dtype=np.int32)
                        r["teacher_topk_lp"] = np.asarray(sm[f"{skey}_topk_logprobs"], dtype=np.float32)
                        if f"{skey}_topk_rel" in sm:
                            r["teacher_topk_rel"] = np.asarray(sm[f"{skey}_topk_rel"], dtype=np.int64)
                    if f"{skey}_old_logp" in sm:
                        r["old_logp"] = np.asarray(sm[f"{skey}_old_logp"], dtype=np.float32)
            rows.append(r)
    return rows, missing


def split_val(sup, val_rows, stage="sft"):
    """(val, train, counts) from the supervised rows, in file order.
    - Validation is the first val_rows rows that are not REDI rows: the rule scripts/pod_offline_omega_sweep.sh uses.
    - Every other row of a validation prompt is held out of training: its _redi sibling, a second sample of the same
      prompt and, in an RL stage, that prompt's rollouts and LUFFY demo.
    - An RL stage also drops supervised rows with no advantage and no reward. They would train as KL-only rows and
      thin out the RL draws: that is what the rest of a Stage 1 rows file does when passed for its validation rows."""
    def prompt(r):
        return str(r.get("src_id") or r.get("id")).removesuffix("_redi")

    val = [r for r in sup if not r.get("redi_only")][:val_rows]
    held = {prompt(r) for r in val}
    train = [r for r in sup if prompt(r) not in held]
    counts = {"val": len(val), "held_out_siblings": len(sup) - len(val) - len(train), "dropped_unscored": 0}
    if stage == "rltt_sapo":
        scored = [r for r in train if r.get("advantage") is not None or "reward" in r]
        counts["dropped_unscored"], train = len(train) - len(scored), scored
    return val, train, dict(counts, train=len(train))


def build_spec_from_args(a):
    """Build LoopSpec from CLI args, expanding --preset defaults and applying any explicit overrides."""
    core_str = a.core if a.core is not None else ("24-35" if a.preset is not None else "24-31")
    lo, hi = (int(x) for x in core_str.split("-"))
    kw = LP.preset_spec_kwargs(a.preset) if a.preset is not None else {
        "loop_version": 1,
        "entry_rank": 64,
        "lora_rank": 16,
        "router_bias": False,
        "per_pass_router_bias": True,
        "router_lora_rank": 0,
        "iter_adaln": False,
        "mhc_deltas": False,
        "indexer_lora_rank": 0,
        "tau_lora_scale": False,
        "halt_probe": False,
        "entry_swiglu": False,
        "entry_ortho_inj": False,
        "bora_blocks": 1,
        "pass_split_b": False,
        "router_pass_split_b": False,
        "loop_mlp_dim": 0,
        "use_q_temp": False,
        "use_layerscale_p": False,
    }
    overrides = {
        "entry_rank": a.entry_rank,
        "lora_rank": a.lora_rank,
        "loop_version": a.loop_version,
        "entry_gate_mode": a.entry_gate_mode,
        "targets": a.targets,
        "lora_ranks": a.lora_ranks,
        "router_bias": a.router_bias,
        "router_lora_rank": a.router_lora_rank,
        "iter_adaln": a.iter_adaln,
        "mhc_deltas": a.mhc_deltas,
        "indexer_lora_rank": a.indexer_lora_rank,
        "tau_lora_scale": a.tau_lora_scale,
        "halt_probe": a.halt_probe,
        "entry_swiglu": a.entry_swiglu,
        "entry_ortho_inj": a.entry_ortho_inj,
        "bora_blocks": a.bora_blocks,
        "pass_split_b": a.pass_split_b,
        "router_pass_split_b": a.router_pass_split_b,
        "loop_mlp_dim": a.loop_mlp_dim,
        "use_q_temp": a.use_q_temp,
        "use_layerscale_p": a.use_layerscale_p,
    }
    for k, v in overrides.items():
        if v is not None:
            kw[k] = v
    if a.shared_router_bias:
        kw["per_pass_router_bias"] = False
    kw["entry_gs_bias"] = a.entry_gs_bias
    kw["sinkhorn_iters"] = a.sinkhorn_iters
    kw["router_lora_scale"] = a.router_lora_scale
    if a.freeze_coda_layers:
        kw["freeze_coda_layers"] = a.freeze_coda_layers
    return LP.LoopSpec(lo, hi + 1, passes=a.max_train_passes, lora_mode="stem", seed=a.seed + 4242, **kw)


def build_cfg(a, spec):
    """Build SFTConfig from CLI args and resolved LoopSpec (shared with tools/loop_speed_ab.py)."""
    opt_name = a.optimizer if a.optimizer is not None else ("lora_muon" if spec.is_v2 else "lora_plus")
    return S.SFTConfig(
        steps=a.steps, rows_per_step=a.rows_per_step, rows_per_pass=a.rows_per_pass,
        pass_tokens=a.pass_tokens, max_train_passes=a.max_train_passes, t2_prob=a.t2_prob,
        ret_frac=a.ret_frac, lr=a.lr, gate_lr_mult=a.gate_lr_mult,
        entry_aux_lr_mult=a.entry_aux_lr_mult,
        lora_lr=a.lora_lr, lora_b_lr_mult=a.lora_b_lr_mult, router_lr=a.router_lr,
        wd=a.wd, warmup_frac=a.warmup_frac, min_lr_ratio=a.min_lr_ratio, clip=a.clip, gate_clip=a.gate_clip,
        lam_kl=a.lam_kl, kl_on_all=not a.no_kl_on_all, kl_window=a.kl_window, kl_topk=a.kl_topk,
        kl_stride=a.kl_stride, lam_stop=a.lam_stop, stop_ce_mask_below=a.stop_ce_mask_below,
        guard_eos=a.guard_eos, long_row_tokens=a.long_row_tokens, long_row_max_passes=a.long_row_max_passes,
        anchor_dropout=a.anchor_dropout, scale=a.scale, seed=a.seed,
        control=a.control, deep_sup_weights=a.deep_sup_weights, diff_ce_gamma=a.diff_ce_gamma,
        sel_kl_high_ent_mult=a.sel_kl_high_ent_mult, sel_kl_ent_thresh=a.sel_kl_ent_thresh,
        lam_router_div=a.lam_router_div, router_div_target=a.router_div_target,
        lam_halt=a.lam_halt, halt_margin=a.halt_margin,
        s0_jitter_prob=a.s0_jitter_prob, s0_jitter_std=a.s0_jitter_std,
        ema_decay=a.ema_decay, independent_cursors=a.independent_cursors,
        depth_curriculum=a.depth_curriculum,
        optimizer=opt_name, muon_beta=a.muon_beta,
        famo=a.famo, famo_lr=a.famo_lr, famo_gamma=a.famo_gamma,
        lam_rld=a.lam_rld, rld_floor=a.rld_floor, rld_ceiling=a.rld_ceiling,
        lam_redi=a.lam_redi, redi_clip=a.redi_clip,
        stage=a.stage, opdvr_lam=a.opdvr_lam,
        sapo_tau_pos=a.sapo_tau_pos, sapo_tau_neg=a.sapo_tau_neg,
        luffy_beta=a.luffy_beta, dr_grpo_norm_len=a.dr_grpo_norm_len,
        rloo_shrinkage_kappa=a.rloo_shrinkage_kappa, ema_warmup=a.ema_warmup,
        recompute_old_logp=a.recompute_old_logp, gora_probe_steps=a.gora_probe_steps,
        phase_a_steps=a.phase_a_steps, phase_a_gate_lr_mult=a.phase_a_gate_lr_mult,
    )


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=bool(a.resume))
    logf = (out / "log.jsonl").open("a")

    def log(rec):
        rec = dict(rec, t=time.strftime("%Y-%m-%d %H:%M:%S"))
        logf.write(json.dumps(rec, default=float) + "\n")
        logf.flush()
        print(json.dumps(rec, default=float), flush=True)

    power = None
    if not a.no_power_check:
        import power as power  # noqa: PLW0127
        why = power.preflight()
        if why:
            raise SystemExit(f"power preflight refuses: {why}")
    if a.resume and a.init_from:
        raise SystemExit("pass at most one of --resume and --init-from")
    mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    init_loop = None
    init_dir = None
    if a.init_from:
        init_dir = resolve_loop_dir(a.init_from, prefer_ema=a.init_ema)
        spec, init_loop = LP.load_loop(init_dir)
    elif a.resume:
        resume_loop_dir = resolve_loop_dir(a.resume, prefer_ema=False)
        spec, _ = LP.load_loop(resume_loop_dir)
    else:
        spec = build_spec_from_args(a)
    t0 = time.perf_counter()
    import loop_decontam
    unclean = [why for why in (loop_decontam.check_receipt(p) for p in a.rows) if why]
    if unclean and not a.allow_undecontaminated:
        raise SystemExit("refusing to train on rows without a passing decontamination receipt (the benchmarks are "
                         "how this run is evaluated):\n  " + "\n  ".join(unclean))
    idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    rows, missing = load_rows(a.rows, idx, opdvr_npz=a.opdvr_npz)
    if missing:
        raise SystemExit(f"{missing} rows have no cached boundary-20 entry: run the producer on rows.npz first")
    sup = [r for r in rows if r.get("kind", "sup") == "sup"]
    ret = [r for r in rows if r.get("kind") == "ret"]
    val, sup, split = split_val(sup, a.val_rows, a.stage)
    log({"event": "split", **split})
    model = S_model(a, spec)
    if init_loop is not None:
        model.set_loop(init_loop)
        log({"event": "init_from", "from": str(init_dir), "ema": bool(a.init_ema)})
    elif a.gora_probe_steps > 0 and not a.resume:
        gora_ranks, gora_scores = S.gora_allocate_ranks(
            model, sup[:max(1, a.gora_probe_steps)],
            probe_steps=a.gora_probe_steps, scale=a.scale,
        )
        spec_d = spec.to_json()
        spec_d["lora_ranks"] = gora_ranks
        spec = LP.LoopSpec.from_json(spec_d)
        model._init_loop(spec)
        model.set_loop(model.new_loop())
        log({"event": "gora", "ranks": gora_ranks, "scores": gora_scores})
    cfg = build_cfg(a, spec)
    if a.stage == "rltt_sapo" and a.recompute_old_logp:
        olp_cache = out / "old_logp_step0.npz"
        if a.resume and olp_cache.is_file():
            sm = np.load(olp_cache)
            loaded_n = 0
            for idx_r, r in enumerate(sup):
                k = f"r_{idx_r}"
                if k in sm:
                    r["old_logp"] = np.asarray(sm[k], dtype=np.float32)
                    loaded_n += 1
            log({"event": "recompute_old_logp", "cached": True, "rows": loaded_n})
        else:
            t_olp = time.perf_counter()
            olp_parity = {}
            n_olp = S.precompute_old_logp(
                model, sup, passes=a.max_train_passes, scale=a.scale,
                batch=a.rows_per_pass, batch_tokens=a.pass_tokens,
                require_rollout_passes=(int(a.max_train_passes) > 2),
                parity_out=olp_parity,
            )
            np.savez(
                olp_cache,
                **{f"r_{idx_r}": np.asarray(r["old_logp"], dtype=np.float32)
                   for idx_r, r in enumerate(sup) if r.get("old_logp") is not None},
            )
            log({"event": "recompute_old_logp", "cached": False, "rows": n_olp,
                 "t_s": time.perf_counter() - t_olp, "parity": olp_parity})
    tr = S.LoopSFT(model, sup, ret, cfg, out, log=log)
    if a.resume:
        tr.load(a.resume)
        log({"event": "resume", "step": tr.step, "from": a.resume,
             "note": "step lines after this marker supersede earlier lines with the same step"})
    meta = {"args": vars(a), "spec": spec.to_json(), "cfg": S.asdict(cfg), "rows": {"sup": len(sup), "ret": len(ret),
            "val": len(val), "think": sum(r.get("mode") == "think" for r in sup)},
            "rows_sha256": [T.file_sha256(p) for p in a.rows], "decontam_unclean": unclean,
            "prelude": list(model.prelude),
            "core": list(model.core), "coda": list(model.coda),
            "trainable": int(sum(v.size for v in LP.loop_to_tensors(model.loop).values())),
            "t_load_s": time.perf_counter() - t0}
    try:
        import benchlib
        meta["env"] = benchlib.environment(TREE)
    except Exception as e:  # noqa: BLE001
        meta["env"] = {"error": str(e)}
    (out / ("run.json" if not a.resume else f"run.resume-{tr.step:06d}.json")).write_text(
        json.dumps(meta, indent=1, default=str))
    log({"event": "start", "step": tr.step, **meta["rows"], "trainable": meta["trainable"]})
    depths = list(range(1, a.max_train_passes + 1))
    if a.time_steps:
        times = []
        for _ in range(a.time_steps):
            rec = tr.train_step()
            log(rec)
            times.append(rec["t_step_s"])
        est = S.estimate(times[1:] or times, a.steps)  # the first step carries the compile / cache warm-up
        est.update(steps=a.steps, rows_per_step=a.rows_per_step, peak_gb=mx.get_peak_memory() / 1e9)
        (out / "timing.json").write_text(json.dumps(est, indent=1) + "\n")
        log({"event": "timing", **est})
        return
    probe = probe_rows(val, a.probe_val_rows) if a.probe_val_every > 0 else []
    val_t1_cache = {}

    def val_rec(step, rows=None, event="val", full_init=False):
        return val_record(
            model, val if rows is None else rows, depths, a.scale, a.pass_tokens, a.control, step, event,
            full_init=full_init, t1_cache=val_t1_cache,
        )

    if val and tr.step == 0:
        # A v2 entry is not the identity at init (its gate starts at sigmoid(entry_gs_bias), 0.047 by default), so
        # T >= 2 at step 0 is not the stock model: measure it, every later T >= 2 number is read against it.
        log(val_rec(0, full_init=bool(init_loop is not None) or spec.is_v2))

    def on_step(rec):
        if power is not None:
            power.recharge_pause(log)
            why = power.midrun()
            if why:
                d = out / "ckpt" / f"step-{tr.step:06d}"
                if not (d / "state.json").exists():  # a checkpoint step already saved it before on_step
                    d = tr.save({"power_stop": why})
                log({"event": "power_stop", "step": tr.step, "reason": why, "ckpt": str(d)})
                raise SystemExit(f"power stop: {why}")
        if val and tr.step % a.val_every == 0:
            log(val_rec(tr.step))
        elif probe and tr.step % a.probe_val_every == 0:
            log(val_rec(tr.step, probe, "probe_val"))

    tr.run(a.steps, ckpt_every=a.ckpt_every, on_step=on_step)
    log({"event": "end", "step": tr.step})


def val_record(model, rows, depths, scale, pass_tokens, control, step, event="val", full_init=False,
               t1_cache=None):
    """One val / probe-val log record.
    - Step 0 (the model at init): T = 1 only. Every depth is the stock model bit for bit at init (zero gates, B = 0
      LoRA; tests/test_loop.py), so the deeper columns cost ~40 min of a full val and say nothing; T = 1 is the identity
      check (equal to the pilot's step-0 T = 1 on the same val). When full_init=True (--init-from warm-start or v2),
      run all depths to capture the pre-stage baseline.
    - Shares the exact frozen L20/prelude/pass-0 prefix across all arms and caches the constant T=1 stock NLL."""
    t0 = time.perf_counter()
    init = step == 0 and event == "val" and not full_init
    run = [1] if init else depths
    nll, g0, anc = S.val_nll_all_arms(
        model, rows, run, scale, batch_tokens=pass_tokens, control=control, t1_cache=t1_cache,
    )
    rec = {"event": event, "step": step, "rows": len(rows), "nll_by_T": nll}
    loop_ts = [t for t in run if t >= 2]
    if not control and loop_ts and g0 is not None and anc is not None:
        rec["nll_by_T_gates0"] = {t: g0 for t in loop_ts}
        rec["loop_gain_by_T"] = {t: g0 - rec["nll_by_T"][t] for t in loop_ts}
        rec["nll_by_T_anchor"] = anc
        rec["loop_state_gain_by_T"] = {2: anc[2] - rec["nll_by_T"][2]}
    rec["t_val_s"] = time.perf_counter() - t0
    return rec


def S_model(a, spec):
    m = LP.LoopModel(a.pack, spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    m.keep_ffn_side = not a.low_mem
    m.keep_attn_side = (not a.low_mem) and (os.environ.get("EXL3_KEEP_ATTN_SIDE", "0") == "1")
    m.fast_spec_batch = bool(getattr(a, "fast_spec_batch", False))
    m.stop_id = a.stop_id
    m.eos_id = a.eos_id
    m.set_loop(m.new_loop())
    return m


if __name__ == "__main__":
    main()
