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
    ("off", {"head_chunk": "256", "qmm_chunk": "2048", "concat_rows": "0", "spec_batch": False}),
    ("off_repeat", {"head_chunk": "256", "qmm_chunk": "2048", "concat_rows": "0", "spec_batch": False}),
    ("head1024", {"head_chunk": "1024", "qmm_chunk": "2048", "concat_rows": "0", "spec_batch": False}),
    ("qmm8192", {"head_chunk": "256", "qmm_chunk": "8192", "concat_rows": "0", "spec_batch": False}),
    ("spec_batch", {"head_chunk": "256", "qmm_chunk": "2048", "concat_rows": "0", "spec_batch": True}),
    ("concat_rows", {"head_chunk": "256", "qmm_chunk": "2048", "concat_rows": "1", "spec_batch": False}),
    ("combined", {"head_chunk": "1024", "qmm_chunk": "8192", "concat_rows": "1", "spec_batch": True}),
)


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
        nr = float(np.linalg.norm(r))
        nd = float(np.linalg.norm(g - r))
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
    hp.add_argument("--ab-start-step", type=int, default=100, help="starting tr.step (default: 100)")
    hp.add_argument("--ab-out-json", type=Path, required=True, help="path to write A/B results JSON")
    hp.add_argument("--ab-variants", default=",".join(n for n, _ in DEFAULT_VARIANTS),
                    help="comma-separated variant names to run")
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
    sup = sup[a.val_rows:]

    t_load0 = time.perf_counter()
    model = LST.S_model(a, spec)
    t_load_s = time.perf_counter() - t_load0
    cfg = LST.build_cfg(a, spec)
    cfg.steps = max(int(cfg.steps), int(ha.ab_start_step) + int(ha.ab_steps) + 5)

    want_names = [x.strip() for x in ha.ab_variants.split(",") if x.strip()]
    vmap = dict(DEFAULT_VARIANTS)
    results = {}
    ref_loop = ref_ema = ref_rec = None
    ref_time_s = None
    deterministic = None

    with tempfile.TemporaryDirectory(prefix="loop_speed_ab_") as tmpdir:
        for name in want_names:
            if name not in vmap:
                raise SystemExit(f"unknown variant {name!r}; known: {sorted(vmap)}")
            vcfg = vmap[name]
            os.environ["EXL3_HEAD_CHUNK"] = str(vcfg["head_chunk"])
            os.environ["EXL3_QMM_TOKEN_CHUNK"] = str(vcfg["qmm_chunk"])
            os.environ["EXL3_QMM_CONCAT_ROWS"] = str(vcfg["concat_rows"])
            model.fast_spec_batch = bool(vcfg["spec_batch"])
            model.set_loop(LP.tensors_to_loop(clone_tensors(init_tensors), spec))
            mx.reset_peak_memory()

            tr = S.LoopSFT(model, sup, ret, cfg, Path(tmpdir) / name, log=lambda r: None)
            tr.step = int(ha.ab_start_step)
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
                "prof": [r.get("prof") for r in step_recs],
                "loop_sha": loop_sha,
                "ema_sha": ema_sha,
            }

            if name == "off":
                ref_loop, ref_ema, ref_rec = final_loop, final_ema, step_recs
                ref_time_s = mean_t
                entry["status"] = "REF"
            else:
                byte_exact = (loop_sha == results["off"]["loop_sha"]) and (ema_sha == results["off"]["ema_sha"])
                rel_loop = max_rel_l2(ref_loop, final_loop)
                rel_ema = max_rel_l2(ref_ema, final_ema) if final_ema else 0.0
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
                entry["max_abs_d_ce"] = d_ce
                entry["max_rel_d_grad_norm"] = d_gn
                entry["speedup_vs_off"] = round(ref_time_s / max(mean_t, 1e-6), 3) if ref_time_s else None
                if name == "off_repeat":
                    deterministic = byte_exact
                    entry["status"] = "DETERMINISTIC" if byte_exact else "NONDETERMINISTIC"
                else:
                    mem_ok = peak_gb <= 138.0
                    if byte_exact and mem_ok:
                        entry["status"] = "EXACT_PASS"
                    elif (rel_loop < 1e-6 and d_ce < 1e-5 and d_gn < 1e-5 and mem_ok):
                        entry["status"] = "NEAR_EXACT_REVIEW"
                    else:
                        entry["status"] = "FAIL"

            results[name] = entry
            print(json.dumps(entry, default=float), flush=True)

    summary = {
        "init_from": str(init_dir),
        "stage": cfg.stage,
        "start_step": int(ha.ab_start_step),
        "steps_per_variant": int(ha.ab_steps),
        "t_load_s": round(t_load_s, 2),
        "deterministic": deterministic,
        "variants": results,
    }
    ha.ab_out_json.parent.mkdir(parents=True, exist_ok=True)
    ha.ab_out_json.write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"=== WROTE A/B RESULTS TO {ha.ab_out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
