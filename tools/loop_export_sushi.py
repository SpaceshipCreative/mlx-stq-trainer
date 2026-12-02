"""Export a looped-DeepSeek SFT checkpoint (stem layout, exl3_mlx.loop) for sushi's looped decoder (`--loop <dir>`).

    python tools/loop_export_sushi.py <ckpt/step-N | ckpt/step-N/loop> --out <dir> [--base-identity F] [--zero]

Reads `loop/loop_config.json` + `loop/loop.safetensors` (exl3_mlx.loop.save_loop: sha-checked, spec-checked) and writes

    <out>/loop.json            what sushi needs to run the loop (below)
    <out>/entry.safetensors    entry.p<q>.{gs, gm} [hc, D], .a [2D, r], .b [r, D], F32, sorted keys, q = 1..passes-1
    <out>/core/                the core LoRA (passes >= 1 of layers core_start..core_end-1) as a stqtrain.export_adapter dir
    <out>/coda/                the coda LoRA (layers >= core_end; active only at T > 1, or always for a --control run)

loop.json: format, core [start, end), coda layers, passes (trained T; pass p >= T reuses entry T-1), entry_rank,
hidden, hc_mult, lora_rank, lora_scale (the trainer's SFTConfig.scale; alpha = scale * rank in the adapter configs so
sushi's alpha / rank is the same f32), lora_round (the trainer's LoRA rounding: `trainer` = (base_f32 + scale z) rounded
once, unless the run recorded --lora-round sushi), control, zero_gates per pass, and the source checkpoint's sha256s.

--zero writes the same layout with every entry gate and every LoRA B at zero: sushi at any depth must then be the stock
model bit for bit (V1's identity check of the per-pass rings, anchor and re-selection).
Only the stem layout is exported (tied / separate reuse B20's adapter on every visit; sushi's --loop does not serve
them).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exl3_mlx import block  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402

FORMAT = "sushi-dsv41-loop-v1"
FORMAT_V2 = "sushi-dsv41-loop-v2"
SUPPORTED_FORMATS = (FORMAT, FORMAT_V2)
ENTRY_KEYS = LP.ENTRY_NAMES


def loop_dir_of(path, *, ema=False):
    p = Path(path)
    if ema:
        if p.name == "loop_ema" and (p / "loop_config.json").is_file():
            return p
        if (p / "loop_ema" / "loop_config.json").is_file():
            return p / "loop_ema"
        if p.name == "loop" and (p.parent / "loop_ema" / "loop_config.json").is_file():
            return p.parent / "loop_ema"
        raise SystemExit(f"{p}: --ema requested but no loop_ema/loop_config.json found")
    if (p / "loop_config.json").is_file():
        return p
    if (p / "loop" / "loop_config.json").is_file():
        return p / "loop"
    raise SystemExit(f"{p}: neither a loop dir (loop_config.json) nor a checkpoint holding loop/")


def _lora_round(loop_dir, cfg):
    """The LoRA rounding the run trained with: loop_config training.cfg / the ckpt's state.json, else the default."""
    tr = cfg.get("training") or {}
    for src in (tr, tr.get("cfg") or {}):
        if "lora_round" in src:
            return str(src["lora_round"])
    st = loop_dir.parent / "state.json"
    if st.is_file():
        s = json.loads(st.read_text())
        if "lora_round" in s:
            return str(s["lora_round"])
    return "trainer"


def _zeroed(loop):
    out = dict(LP.zero_loop(loop))
    for part in ("core_lora", "coda_lora"):
        zd = {}
        for L, d in (loop.get(part) or {}).items():
            ld = {}
            for s, v in d.items():
                if isinstance(v, dict) and "a" in v and "b" in v:
                    nd = {"a": v["a"], "b": {q: bq * 0 for q, bq in v["b"].items()}}
                    if "sigma" in v:
                        nd["sigma"] = dict(v["sigma"])
                    ld[s] = nd
                elif isinstance(v, tuple):
                    if s == block.LOOP_MLP:
                        ld[s] = (v[0], v[1], v[2] * 0)
                    elif len(v) == 3:
                        ld[s] = (v[0], v[1] * 0, v[2])
                    else:
                        ld[s] = (v[0], v[1] * 0)
                else:
                    ld[s] = v * 0
            zd[L] = ld
        out[part] = zd
    if loop.get("halt"):
        out["halt"] = {k: v * 0 for k, v in loop["halt"].items()}
    return out


def entry_tensors(loop):
    out = {}
    for q, e in loop["entry"].items():
        keys = LP.ENTRY_NAMES if "gm" in e else tuple(k for k in LP.ENTRY_NAMES_V2_ALL if k in e)
        for k in keys:
            out[f"entry.p{int(q)}.{k}"] = np.array(e[k], np.float32)
    return out


def _export_v2_adapter(part_lora, directory, *, rank, alpha, base_identity, training, lora_ranks=None):
    """Write a v2 adapter directory (supports arbitrary target subsets, per-layer variable ranks, BoRA,
    pass-split B_p, LoopSwiGLU, Q-Temp, LayerScale_p, and all v2 layer hooks)."""
    directory = Path(directory)
    layers = sorted(int(L) for L, d in part_lora.items() if d)
    tensors = LP.loop_layer_to_tensors(part_lora)
    for k, t in tensors.items():
        if t.dtype != np.float32 or not np.isfinite(t).all():
            raise ValueError(f"{k}: adapter tensors must be finite float32")
    # Validate every lora_a / lora_b (standard or pass-split p{q}.lora_b) and optional bora_sigma has matching rank
    for k, t in tensors.items():
        if k.endswith(".lora_a"):
            pfx = k[:-len(".lora_a")]
            kb = f"{pfx}.lora_b"
            if kb in tensors:
                b_keys = [kb]
            else:
                b_keys = [bk for bk in tensors
                          if bk.startswith(f"{pfx}.p") and bk.endswith(".lora_b")
                          and bk[len(f"{pfx}.p"):-len(".lora_b")].isdigit()]
            if not b_keys:
                raise ValueError(f"{k}: missing paired {kb} or {pfx}.p{{q}}.lora_b")
            for bk in b_keys:
                if t.shape[-1] != tensors[bk].shape[-2]:
                    raise ValueError(f"{k}: rank mismatch A={t.shape} vs B({bk})={tensors[bk].shape}")
            for sk in (f"{pfx}.bora_sigma", *[bk[:-len(".lora_b")] + ".bora_sigma" for bk in b_keys]):
                if sk in tensors:
                    st = tensors[sk]
                    if st.ndim != 3 or st.shape[0] != st.shape[1] or st.shape[2] != t.shape[-1]:
                        raise ValueError(f"{sk}: invalid bora_sigma shape {st.shape} for A={t.shape}")
    stem_sites = sorted({s for d in part_lora.values() for s in d if s in block.SITES})
    targets = [T.TARGET_OF[s] for s in stem_sites]
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "adapter.safetensors"
    sha = T.save_tensors(tensors, path)
    cfg = {
        "format": T.FORMAT_WIDE,
        "adapter_sha256": sha,
        "rank": int(rank),
        "alpha": float(alpha),
        "adapter_layers": layers,
        "expert_adapter_layers": [],
        "activation_mode": "checkpoint",
        "base_identity": base_identity,
        "max_seq_length": 32768,
        "engine_semantics": T.ENGINE_SEMANTICS,
        "activation_quantization": "fp8/fp4 activation roundtrips with identity STE",
        "targets": targets,
        "training": training or {},
    }
    if lora_ranks:
        layer_ranks = {str(L): int(lora_ranks.get(L, rank)) for L in layers}
        cfg["lora_ranks"] = layer_ranks
    groups = {int(np.asarray(d["wo_a"][0]).shape[0]) for d in part_lora.values() if "wo_a" in d}
    if groups:
        if len(groups) != 1:
            raise SystemExit(f"wo_a group counts differ across layers: {sorted(groups)}")
        cfg["wo_a_groups"] = groups.pop()
    (directory / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    back = T.load_tensors(path)
    if set(back) != set(tensors) or any(not np.array_equal(back[k], tensors[k]) for k in tensors):
        raise AssertionError("adapter serialization mismatch")
    return cfg


def export(src, out, *, base_identity=None, zero=False, ema=False):
    loop_dir = loop_dir_of(src, ema=ema)
    cfg = json.loads((loop_dir / "loop_config.json").read_text())
    spec, loop = LP.load_loop(loop_dir)
    if spec.lora_mode != "stem":
        raise SystemExit(f"{loop_dir}: lora_mode {spec.lora_mode!r}; sushi's --loop serves the stem layout only")
    tcfg = (cfg.get("training") or {}).get("cfg") or {}
    scale = float(tcfg.get("scale", 2.0))
    control = bool(tcfg.get("control", False))
    if zero:
        loop = _zeroed(loop)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    et = entry_tensors(loop)
    hc, hidden = et["entry.p1.gs"].shape
    entry_sha = T.save_tensors(et, out / "entry.safetensors")
    rank = int(spec.lora_rank)
    alpha = scale * rank
    if np.float32(alpha / rank) != np.float32(scale):  # sushi: f32(alpha / rank) in f64
        raise SystemExit(f"scale {scale} does not round-trip through alpha / rank at rank {rank}")
    ident = base_identity or {"note": "not recorded by the exporter"}
    training = {"source": str(loop_dir), "loop_sha256": cfg["loop_sha256"], "step": (cfg.get("training") or {}).get("step"),
                "zeroed": bool(zero), **({"ema": True} if ema else {})}
    is_v2 = spec.is_v2 or spec.has_v2_options
    ranks_map = spec.lora_ranks_dict
    parts = {}
    for part in ("core", "coda"):
        lora = {L: d for L, d in loop[f"{part}_lora"].items() if d}
        if not lora:
            continue
        if is_v2:
            c = _export_v2_adapter(lora, out / part, rank=rank, alpha=alpha, base_identity=ident,
                                   training=training, lora_ranks=ranks_map)
        else:
            c = T.export_adapter(lora, out / part, rank=rank, alpha=alpha, base_identity=ident, training=training)
            groups = {int(np.asarray(d["wo_a"][0]).shape[0]) for d in lora.values() if "wo_a" in d}
            if groups and groups != {c.get("wo_a_groups")}:  # export_adapter assumes the release's 8
                if len(groups) != 1:
                    raise SystemExit(f"{part}: wo_a group counts differ across layers: {sorted(groups)}")
                c["wo_a_groups"] = groups.pop()
                (out / part / "adapter_config.json").write_text(json.dumps(c, indent=2) + "\n")
        parts[part] = {"layers": c["adapter_layers"], "adapter_sha256": c["adapter_sha256"],
                       "targets": c.get("targets", ["wo_b", "wq_a"])}
    halt_sha = None
    if loop.get("halt"):
        ht = {
            "halt.proj_w": np.array(loop["halt"]["proj_w"], np.float32),
            "halt.proj_b": np.array(loop["halt"]["proj_b"], np.float32),
        }
        halt_sha = T.save_tensors(ht, out / "halt.safetensors")
    coda = sorted(int(L) for L in loop["coda_lora"]) if loop.get("coda_lora") else []
    zflag = bool(zero or loop.get("_zero_entries", False))
    meta = {
        "format": FORMAT_V2 if is_v2 else FORMAT,
        "core": [int(spec.core_start), int(spec.core_end)],
        "coda": coda,
        "passes": int(spec.passes),
        "entry_rank": int(spec.entry_rank),
        "hidden": int(hidden),
        "hc_mult": int(hc),
        "lora_rank": rank,
        "lora_scale": scale,
        "lora_round": _lora_round(loop_dir, cfg),
        "control": control,
        "zero_gates": {f"p{q}": LP.entry_is_zero(e, zero_flag=zflag) for q, e in sorted(loop["entry"].items())},
        "entry_sha256": entry_sha,
        "adapters": parts,
        "entry": cfg.get("entry"),
        "source": training,
    }
    if is_v2:
        meta["entry_gate_mode"] = spec.entry_gate_mode
        meta["entry_gs_bias"] = float(spec.entry_gs_bias)
        meta["entry_sinkhorn_iters"] = int(spec.sinkhorn_iters)
        meta["entry_swiglu"] = bool(spec.entry_swiglu)
        meta["entry_ortho_inj"] = bool(spec.entry_ortho_inj)
        meta["bora_blocks"] = int(spec.bora_blocks)
        meta["pass_split_b"] = bool(spec.pass_split_b)
        meta["router_pass_split_b"] = bool(spec.router_pass_split_b)
        meta["loop_mlp_dim"] = int(spec.loop_mlp_dim)
        meta["use_q_temp"] = bool(spec.use_q_temp)
        meta["use_layerscale_p"] = bool(spec.use_layerscale_p)
        if spec.preset is not None:
            meta["preset"] = spec.preset
        num_heads = None
        for d in (loop.get("core_lora") or {}).values():
            for sk, sv in d.items():
                if sk.startswith("q_temp_p"):
                    num_heads = int(np.asarray(sv).shape[0])
                    break
            if num_heads is not None:
                break
        if num_heads is None and tcfg.get("num_heads") is not None:
            num_heads = int(tcfg["num_heads"])
        if num_heads is not None:
            meta["num_heads"] = num_heads
        all_layers = sorted(set(spec.core) | set(coda))
        meta["lora_ranks"] = {str(L): int(spec.rank_for_layer(L)) for L in all_layers}
        if spec.router_lora_rank > 0:
            meta["router_lora_rank"] = int(spec.router_lora_rank)
            meta["router_lora_scale"] = float(spec.router_lora_scale)
    if halt_sha is not None:
        meta["halt_sha256"] = halt_sha
    (out / "loop.json").write_text(json.dumps(meta, indent=2) + "\n")
    check(out)
    return meta


def check(out):
    """Read an export back: sha256s, keys, shapes and finiteness (what sushi's / spark_ds41's loader checks)."""
    out = Path(out)
    meta = json.loads((out / "loop.json").read_text())
    fmt = meta.get("format")
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"{out}: format {fmt} not in {SUPPORTED_FORMATS}")
    if hashlib.sha256((out / "entry.safetensors").read_bytes()).hexdigest() != meta["entry_sha256"]:
        raise ValueError(f"{out}: entry.safetensors sha256 mismatch")
    et = T.load_tensors(out / "entry.safetensors")
    D, hc, r = meta["hidden"], meta["hc_mult"], meta["entry_rank"]
    gate_mode = str(meta.get("entry_gate_mode", "tanh")).lower()
    if fmt == FORMAT and gate_mode == "tanh":
        want = {}
        for q in range(1, meta["passes"]):
            want |= {f"entry.p{q}.gs": (hc, D), f"entry.p{q}.gm": (hc, D), f"entry.p{q}.a": (2 * D, r),
                     f"entry.p{q}.b": (r, D)}
        if set(et) != set(want) or any(tuple(et[k].shape) != s for k, s in want.items()):
            raise ValueError(f"{out}: entry tensors {sorted(et)} do not match passes {meta['passes']}, D {D}, rank {r}")
    else:
        opt_shapes = {
            "gm": (hc, D),
            "a_up": (2 * D, r),
            "h_loop": (hc, hc),
            "norm_s": (D,),
            "norm_a": (D,),
            "pre_beta": (hc,),
            "tau_gs_delta": (hc, D),
        }
        allowed = set()
        for q in range(1, meta["passes"]):
            req = {f"entry.p{q}.gs": (hc, D), f"entry.p{q}.a": (2 * D, r), f"entry.p{q}.b": (r, D)}
            if gate_mode == "tanh":
                req[f"entry.p{q}.gm"] = (hc, D)
            for k, shp in req.items():
                if k not in et or tuple(et[k].shape) != shp:
                    raise ValueError(f"{out}: entry tensor {k} missing or shape mismatch (expected {shp})")
                allowed.add(k)
            for name, shp in opt_shapes.items():
                k = f"entry.p{q}.{name}"
                if k in et:
                    if tuple(et[k].shape) != shp:
                        raise ValueError(f"{out}: entry tensor {k} shape {tuple(et[k].shape)} != {shp}")
                    allowed.add(k)
        extra = set(et) - allowed
        if extra:
            raise ValueError(f"{out}: unexpected entry tensors {sorted(extra)}")
    if not all(np.isfinite(v).all() for v in et.values()):
        raise ValueError(f"{out}: entry tensors must be finite")
    if meta.get("halt_sha256"):
        hp = out / "halt.safetensors"
        if not hp.is_file() or hashlib.sha256(hp.read_bytes()).hexdigest() != meta["halt_sha256"]:
            raise ValueError(f"{out}: halt.safetensors missing or sha256 mismatch")
        ht = T.load_tensors(hp)
        if set(ht) != {"halt.proj_w", "halt.proj_b"}:
            raise ValueError(f"{out}: unexpected halt tensors {sorted(ht)}")
        if tuple(ht["halt.proj_w"].shape) not in ((D, 1), (hc * D, 1)) or ht["halt.proj_b"].size != 1:
            raise ValueError(f"{out}: invalid halt tensor shapes")
        if not all(np.isfinite(v).all() for v in ht.values()):
            raise ValueError(f"{out}: halt tensors must be finite")
    for part, info in meta["adapters"].items():
        c = json.loads((out / part / "adapter_config.json").read_text())
        if c["adapter_sha256"] != info["adapter_sha256"] or c["alpha"] / c["rank"] != meta["lora_scale"]:
            raise ValueError(f"{out}/{part}: adapter config disagrees with loop.json")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="ckpt/step-N (holding loop/) or the loop dir itself")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-identity", help="a JSON file with a base_identity object (tools/base_identity_stq175.json)")
    ap.add_argument("--zero", action="store_true", help="every entry gate and every LoRA B at zero (identity export)")
    ap.add_argument("--ema", action="store_true", help="export EMA weights from ckpt/step-N/loop_ema")
    a = ap.parse_args(argv)
    ident = None
    if a.base_identity:
        j = json.loads(Path(a.base_identity).read_text())
        ident = j.get("base_identity", j)
    meta = export(a.src, a.out, base_identity=ident, zero=a.zero, ema=a.ema)
    print(json.dumps({k: meta[k] for k in ("format", "core", "coda", "passes", "lora_scale", "lora_round", "control",
                                           "zero_gates") if k in meta}))


if __name__ == "__main__":
    main()
