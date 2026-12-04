#!/usr/bin/env python3
"""In-process exactness & throughput A/B harness for MLX-CUDA loop training speedups (Phase 1).

Loads the model, boundary-20 entries, rows, and warm-start checkpoint ONCE, then evaluates each
speed variant on the exact same step (`tr.step = --start-step`, N steps) using `loop_sft_train.build_cfg`:
  variants: off, off_repeat (determinism check), head1024, qmm8192, spec_batch, concat_rows, combined.

Acceptance rule (exactness discipline):
  - If `off == off_repeat` byte-for-byte on every parameter & EMA tensor, each variant must match `off`
    byte-for-byte to be marked EXACT_PASS.
  - Otherwise (or if tiny GEMM tile-order FP drift occurs), reports exact `max_rel_l2`, `|d_ce|`,
    `|d_grad_norm|/grad_norm`, `peak_gb`, `t_step_s`, speedup, and per-step `prof` breakdown so the
    caller can verify `max_rel_l2 < 1e-6` before adopting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "tools"))

from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as S  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
import loop_sft_train as LST  # noqa: E402


DEFAULT_VARIANTS = (
    ("off", {"head_chunk": "256", "head_async": "0", "qmm_chunk": "2048", "concat_rows": "0", "spec_batch": False}),
    ("off_repeat", {"head_chunk": "256", "head_async": "0", "qmm_chunk": "2048", "concat_rows": "0", "spec_batch": False}),
    ("head_async", {"head_chunk": "256", "head_async": "1", "qmm_chunk": "2048", "concat_rows": "0", "spec_batch": False}),
    ("head1024", {"head_chunk": "1024", "head_async": "1", "qmm_chunk": "2048", "concat_rows": "0", "spec_batch": False}),
    ("qmm8192", {"head_chunk": "256", "head_async": "0", "qmm_chunk": "8192", "concat_rows": "0", "spec_batch": False}),
    ("spec_batch", {"head_chunk": "256", "head_async": "0", "qmm_chunk": "2048", "concat_rows": "0", "spec_batch": True}),
    ("concat_rows", {"head_chunk": "256", "head_async": "0", "qmm_chunk": "2048", "concat_rows": "1", "spec_batch": False}),
    ("combined", {"head_chunk": "1024", "head_async": "1", "qmm_chunk": "8192", "concat_rows": "1", "spec_batch": True}),
)
FAST_DEFAULT_NAMES = ("off", "off_repeat", "combined")


def sha_tensors(tensors: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(tensors):
        a = np.ascontiguousarray(tensors[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:24]


def max_rel_l2(ref: dict[str, np.ndarray], got: dict[str, np.ndarray]) -> float:
    worst = 0.0
    for k in sorted(ref):
        r = np.asarray(ref[k], dtype=np.float64)
        g = np.asarray(got[k], dtype=np.float64)
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(g))):
            return float("inf")
        nr = float(np.linalg.norm(r))
        nd = float(np.linalg.norm(g - r))
        if not (np.isfinite(nr) and np.isfinite(nd)):
            return float("inf")
        rel = 0.0 if (nr == 0.0 and nd == 0.0) else (float("inf") if nr == 0.0 else nd / nr)
        if rel > worst:
            worst = rel
    return worst


def max_rel_update_l2(
    init_t: dict[str, np.ndarray], ref: dict[str, np.ndarray], got: dict[str, np.ndarray]
) -> float:
    """Relative L2 error normalized by the actual parameter update norm ``||theta - theta_init||``."""
    worst = 0.0
    for k in sorted(ref):
        b = np.asarray(init_t[k], dtype=np.float64)
        dr = np.asarray(ref[k], dtype=np.float64) - b
        dg = np.asarray(got[k], dtype=np.float64) - b
        if not (np.all(np.isfinite(dr)) and np.all(np.isfinite(dg))):
            return float("inf")
        nr = float(np.linalg.norm(dr))
        nd = float(np.linalg.norm(dg - dr))
        if not (np.isfinite(nr) and np.isfinite(nd)):
            return float("inf")
        rel = 0.0 if (nr == 0.0 and nd == 0.0) else (float("inf") if nr == 0.0 else nd / nr)
        if rel > worst:
            worst = rel
    return worst


def clone_tensors(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.copy() for k, v in tensors.items()}


def main(argv=None) -> int:
    # Split harness-specific flags from loop_sft_train flags via parse_known_args
    hp = argparse.ArgumentParser(add_help=False)
    hp.add_argument("--ab-steps", type=int, default=2, help="optimizer steps per variant (default: 2)")
    hp.add_argument(
        "--ab-start-step",
        type=int,
        default=-1,
        help="starting tr.step; -1 picks max(phase_a_steps, min(20, max(1, cfg.steps // 4))), cfg.steps unchanged",
    )
    hp.add_argument("--ab-out-json", type=Path, required=True, help="path to write A/B results JSON")
    hp.add_argument(
        "--ab-variants",
        default=",".join(FAST_DEFAULT_NAMES),
        help="comma-separated variant names to run (default: off,off_repeat,combined; bisect if needed)",
    )
    hp.add_argument("--ab-skip-val-check", action="store_true", help="skip WP5 val_nll_all_arms parity sub-check")
    ha, rest = hp.parse_known_args(argv)

    # Parse exact stage flags via loop_sft_train.parse_args
    a = LST.parse_args(rest)
    mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)

    if not a.init_from:
        raise SystemExit("--init-from is required for loop_speed_ab.py")
    init_dir = LST.resolve_loop_dir(a.init_from, prefer_ema=a.init_ema)
    spec, init_loop = LP.load_loop(init_dir)
    init_tensors = clone_tensors(LP.loop_to_tensors(init_loop))

    idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    rows, missing = LST.load_rows(a.rows, idx, opdvr_npz=a.opdvr_npz)
    if missing:
        raise SystemExit(f"{missing} rows missing boundary-20 entries")
    sup = [r for r in rows if r.get("kind", "sup") == "sup"]
    ret = [r for r in rows if r.get("kind") == "ret"]
    val = sup[:a.val_rows]
    sup = sup[a.val_rows:]

    t_load0 = time.perf_counter()
    model = LST.S_model(a, spec)
    t_load_s = time.perf_counter() - t_load0
    cfg = LST.build_cfg(a, spec)
    start_step = (
        max(int(cfg.phase_a_steps), min(20, max(1, int(cfg.steps) // 4)))  # Phase A zeroes the LoRA gradients
        if int(ha.ab_start_step) < 0
        else int(ha.ab_start_step)
    )
    if start_step + int(ha.ab_steps) > int(cfg.steps):
        raise SystemExit(
            f"--ab-start-step ({start_step}) + --ab-steps ({ha.ab_steps}) exceeds cfg.steps ({cfg.steps}); "
            f"refusing to mutate cfg.steps"
        )

    want_names = [x.strip() for x in ha.ab_variants.split(",") if x.strip()]
    if not want_names or want_names[0] != "off":
        raise SystemExit("--ab-variants must start with 'off': every other variant is compared against it")
    vmap = dict(DEFAULT_VARIANTS)
    results = {}
    ref_loop = ref_ema = ref_rec = None
    warm_ref_time_s = None
    deterministic = None

    with tempfile.TemporaryDirectory(prefix="loop_speed_ab_") as tmpdir:
        for name in want_names:
            if name not in vmap:
                raise SystemExit(f"unknown variant {name!r}; known: {sorted(vmap)}")
            vcfg = vmap[name]
            os.environ["EXL3_HEAD_CHUNK"] = str(vcfg["head_chunk"])
            os.environ["EXL3_HEAD_ASYNC"] = str(vcfg["head_async"])
            os.environ["EXL3_QMM_TOKEN_CHUNK"] = str(vcfg["qmm_chunk"])
            os.environ["EXL3_QMM_CONCAT_ROWS"] = str(vcfg["concat_rows"])
            model.fast_spec_batch = bool(vcfg["spec_batch"])
            model.set_loop(LP.tensors_to_loop(clone_tensors(init_tensors), spec))
            mx.reset_peak_memory()

            tr = S.LoopSFT(model, sup, ret, cfg, Path(tmpdir) / name, log=lambda r: None)
            tr.step = start_step
            step_recs = []
            for _ in range(int(ha.ab_steps)):
                step_recs.append(tr.train_step())

            final_loop = clone_tensors(LP.loop_to_tensors(model.loop))
            final_ema = clone_tensors(tr.ema) if tr.ema is not None else {}
            loop_sha = sha_tensors(final_loop)
            ema_sha = sha_tensors(final_ema) if final_ema else None
            mean_t = float(np.mean([r["t_step_s"] for r in step_recs]))
            peak_gb = max(float(r["peak_gb"]) for r in step_recs)

            entry = {
                "variant": name,
                "toggles": vcfg,
                "mean_t_step_s": round(mean_t, 3),
                "step_times_s": [round(float(r["t_step_s"]), 3) for r in step_recs],
                "peak_gb": round(peak_gb, 3),
                "ce": [r.get("ce") for r in step_recs],
                "kl": [r.get("kl") for r in step_recs],
                "grad_norm": [r.get("grad_norm") for r in step_recs],
                "lr_mult": [r.get("lr_mult") for r in step_recs],
                "prof": [r.get("prof") for r in step_recs],
                "loop_sha": loop_sha,
                "ema_sha": ema_sha,
            }

            if name == "off":
                ref_loop, ref_ema, ref_rec = final_loop, final_ema, step_recs
                warm_ref_time_s = mean_t
                entry["status"] = "REF_COLD"
            else:
                byte_exact = (loop_sha == results["off"]["loop_sha"]) and (ema_sha == results["off"]["ema_sha"])
                rel_loop = max_rel_l2(ref_loop, final_loop)
                rel_ema = max_rel_l2(ref_ema, final_ema) if final_ema else 0.0
                rel_upd_loop = max_rel_update_l2(init_tensors, ref_loop, final_loop)
                rel_upd_ema = max_rel_update_l2(init_tensors, ref_ema, final_ema) if final_ema else 0.0
                d_ce = max(
                    abs(float(a_r.get("ce") or 0.0) - float(b_r.get("ce") or 0.0))
                    for a_r, b_r in zip(ref_rec, step_recs)
                )
                d_gn = max(
                    abs(float(a_r["grad_norm"]) - float(b_r["grad_norm"])) / max(abs(float(a_r["grad_norm"])), 1e-12)
                    for a_r, b_r in zip(ref_rec, step_recs)
                )
                entry["byte_exact"] = byte_exact
                entry["max_rel_l2_loop"] = rel_loop
                entry["max_rel_l2_ema"] = rel_ema
                entry["max_rel_update_l2_loop"] = rel_upd_loop
                entry["max_rel_update_l2_ema"] = rel_upd_ema
                entry["max_abs_d_ce"] = d_ce
                entry["max_rel_d_grad_norm"] = d_gn
                if name == "off_repeat":
                    warm_ref_time_s = mean_t
                    deterministic = byte_exact
                    entry["status"] = "DETERMINISTIC" if byte_exact else "NONDETERMINISTIC"
                    entry["speedup_vs_warm_ref"] = 1.0
                else:
                    entry["speedup_vs_warm_ref"] = round(warm_ref_time_s / max(mean_t, 1e-6), 3) if warm_ref_time_s else None
                    mem_ok = peak_gb <= 138.0
                    if byte_exact and mem_ok:
                        entry["status"] = "EXACT_PASS"
                    elif (
                        rel_loop < 1e-6
                        and rel_ema < 1e-6
                        and rel_upd_loop < 1e-4
                        and rel_upd_ema < 1e-4
                        and d_ce < 1e-5
                        and d_gn < 1e-5
                        and mem_ok
                    ):
                        entry["status"] = "NEAR_EXACT_REVIEW"
                    else:
                        entry["status"] = "FAIL"

            results[name] = entry
            print(json.dumps(entry, default=float), flush=True)

    # WP5 validation prefix-sharing parity & timing check
    val_check = None
    if not ha.ab_skip_val_check and val and getattr(model, "stem", False) and not cfg.control:
        val_sub = val[: min(len(val), 8)]
        depths = list(range(1, int(a.max_train_passes) + 1))
        model.set_loop(LP.tensors_to_loop(clone_tensors(init_tensors), spec))
        os.environ["EXL3_HEAD_CHUNK"] = "256"
        os.environ["EXL3_HEAD_ASYNC"] = "0"
        t_v0 = time.perf_counter()
        nll_ref = S.val_nll(model, val_sub, depths, scale=a.scale, batch=a.rows_per_pass, batch_tokens=a.pass_tokens)
        g0_ref = S.val_nll(model, val_sub, [2], scale=a.scale, batch=a.rows_per_pass,
                           zero_gates=True, batch_tokens=a.pass_tokens)[2]
        anc_ref = S.val_nll(model, val_sub, [2], scale=a.scale, batch=a.rows_per_pass,
                            ablate=LP.anchor_only_loop, batch_tokens=a.pass_tokens)[2]
        t_val_ref = time.perf_counter() - t_v0

        t1_cache = {}
        t_v1 = time.perf_counter()
        nll_fast, g0_fast, anc_fast = S.val_nll_all_arms(
            model, val_sub, depths, scale=a.scale, batch=a.rows_per_pass,
            batch_tokens=a.pass_tokens, t1_cache=t1_cache,
        )
        t_val_fast = time.perf_counter() - t_v1
        diffs = [abs(float(nll_ref[d]) - float(nll_fast[d])) for d in depths] + [
            abs(float(g0_ref) - float(g0_fast)),
            abs(float(anc_ref) - float(anc_fast[2])),
        ]
        max_diff = max(diffs)
        val_check = {
            "n_rows": len(val_sub),
            "depths": depths,
            "t_ref_s": round(t_val_ref, 3),
            "t_fast_s": round(t_val_fast, 3),
            "speedup": round(t_val_ref / max(t_val_fast, 1e-6), 3),
            "max_abs_diff": max_diff,
            "status": "EXACT_PASS" if max_diff < 1e-12 else ("NEAR_EXACT_REVIEW" if max_diff < 1e-6 else "FAIL"),
        }
        print(json.dumps({"event": "val_prefix_check", **val_check}), flush=True)

    summary = {
        "init_from": str(init_dir),
        "stage": cfg.stage,
        "cfg_steps": int(cfg.steps),
        "start_step": start_step,
        "steps_per_variant": int(ha.ab_steps),
        "t_load_s": round(t_load_s, 2),
        "deterministic": deterministic,
        "variants": results,
        "val_prefix_check": val_check,
    }
    ha.ab_out_json.parent.mkdir(parents=True, exist_ok=True)
    ha.ab_out_json.write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"=== WROTE A/B RESULTS TO {ha.ab_out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
