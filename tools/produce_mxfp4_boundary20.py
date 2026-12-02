#!/usr/bin/env python3
"""Official DeepSeek-V4.1-Flash-1017 MXFP4 boundary-20 prefix producer (layers 0..19, KLD = 0.000).

Produces `exl3-frozen-prefix-disk-v1` boundary-20 entries directly from official HF
`deepseek-ai/DeepSeek-V4.1-Flash-1017` safetensors shards using `MXFP4PrefixWeights` +
`SushiContainer` (Engram L1/L14) + uncompressed BF16 `embed.weight`.

Supports on-demand per-layer HF shard download + immediate `--cleanup-prefix-shards`
deletion so RunPod pods never need extra disk to hold layers 0..19 alongside layers 20..39.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))

from exl3_mlx import qmm_moe  # noqa: E402
from exl3_mlx.prefix import engram_rows as er  # noqa: E402
from exl3_mlx.prefix.layers import prefix_layer_group  # noqa: E402
from exl3_mlx.prefix.producer import MlxPrefixProducer, dequant_rows_mlx, engram_rows_for  # noqa: E402
from exl3_mlx.prefix.writer import MlxPrefixWriter, entry_name  # noqa: E402


def build_compressed_token_map_from_file(tokenizer_json: Path, expected_compressed_vocab: int) -> np.ndarray:
    """Exact port of DeepSeek-V4.1-Flash-1017 `inference/engram.py:build_compressed_token_map`."""
    from tokenizers import Regex, Tokenizer, normalizers

    backend = Tokenizer.from_file(str(tokenizer_json))
    vocab_size = backend.get_vocab_size(with_added_tokens=True)
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    key_to_new: dict[str, int] = {}
    lookup = np.zeros((vocab_size,), dtype=np.uint32)
    for token_id in range(vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    if expected_compressed_vocab and len(key_to_new) != expected_compressed_vocab:
        raise ValueError(
            f"Compressed vocab size mismatch: got {len(key_to_new)}, expected {expected_compressed_vocab}"
        )
    return lookup


class BF16EmbedTable:
    """Direct BF16 `embed.weight` reader from official `model-00002-of-00048.safetensors`."""

    def __init__(self, shard_path: Path):
        with shard_path.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        meta = hdr["embed.weight"]
        if meta["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 embed.weight, got {meta['dtype']}")
        off0, off1 = meta["data_offsets"]
        shape = meta["shape"]
        nbytes = off1 - off0
        arr = np.fromfile(str(shard_path), dtype=np.uint16, count=nbytes // 2, offset=8 + hlen + off0)
        self.table = arr.reshape(shape)

    def rows(self, ids: np.ndarray) -> mx.array:
        idx = np.asarray(ids, dtype=np.int64).reshape(-1)
        picked = np.ascontiguousarray(self.table[idx])
        return mx.array(picked).view(mx.bfloat16)


def _ensure_shard(model_dir: Path, filename: str, hf_repo: str | None) -> Path:
    path = model_dir / filename
    if path.is_file():
        return path
    if not hf_repo:
        raise FileNotFoundError(f"Missing shard {path} and --hf-repo not specified")
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    hf_hub_download(repo_id=hf_repo, filename=filename, local_dir=str(model_dir))
    print(f"[hf-dl] {filename} ready in {time.perf_counter() - t0:.1f}s", flush=True)
    return path


def _group_rows(keys: list[str], rows: list[np.ndarray], max_group_tokens: int) -> list[tuple[list[str], list[np.ndarray]]]:
    groups: list[tuple[list[str], list[np.ndarray]]] = []
    ck, cr, ct = [], [], 0
    for k, r in zip(keys, rows):
        t = len(r)
        if cr and ct + t > max_group_tokens:
            groups.append((ck, cr))
            ck, cr, ct = [], [], 0
        ck.append(k)
        cr.append(r)
        ct += t
    if cr:
        groups.append((ck, cr))
    return groups


def main() -> int:
    ap = argparse.ArgumentParser(description="Official MXFP4 boundary-20 entry producer (layers 0..19).")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--hf-repo", type=str, default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--rows-npz", type=Path, required=True)
    ap.add_argument("--keys", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run-id", type=str, default="mxfp4-b20")
    ap.add_argument("--boundary", type=int, default=20)
    ap.add_argument("--group-tokens", type=int, default=16384, help="Max tokens per GPU layer-major group")
    ap.add_argument("--cleanup-prefix-shards", action="store_true",
                    help="Delete each downloaded layer 0..19/engram/embed shard after all groups finish it")
    ap.add_argument("--start-floor-gb", type=float, default=20.0)
    ap.add_argument("--stop-floor-gb", type=float, default=10.0)
    args = ap.parse_args()

    args.model_dir.mkdir(parents=True, exist_ok=True)
    _ensure_shard(args.model_dir, "config.json", args.hf_repo)
    _ensure_shard(args.model_dir, "model.safetensors.index.json", args.hf_repo)
    tok_path = _ensure_shard(args.model_dir, "tokenizer.json", args.hf_repo)

    raw_cfg = json.loads((args.model_dir / "config.json").read_text())
    config = raw_cfg.get("text_config", raw_cfg)
    weight_map = json.loads((args.model_dir / "model.safetensors.index.json").read_text())["weight_map"]

    z = np.load(args.rows_npz)
    all_keys = [k.strip() for k in args.keys.read_text().splitlines() if k.strip()]

    # Filter out rows that already have a verified entry in --out (resume-safe)
    todo_keys: list[str] = []
    todo_rows: list[np.ndarray] = []
    skipped = 0
    for k in all_keys:
        r = z[f"row_{k}"].reshape(-1).astype(np.int64)
        en = entry_name(r)
        if (args.out / "entries" / f"{en}.receipt.json").is_file():
            skipped += 1
            continue
        todo_keys.append(k)
        todo_rows.append(r)

    print(
        f"[b20-mxfp4] total={len(all_keys)} already_done={skipped} todo={len(todo_rows)} "
        f"total_tokens={sum(len(r) for r in todo_rows)}",
        flush=True,
    )
    if not todo_rows:
        return 0

    binding = {
        "producer": "mlx-stq",
        "producer_version": 1,
        "boundary": int(args.boundary),
        "key": {"tokens": "input_ids[:-1]", "training": True, "checkpoint_blocks": True},
        "kv2": "empty (boundary layer 20 indexer recomputes it)",
        "weights_format": "mxfp4",
        "model_repo": args.hf_repo or str(args.model_dir),
        "device": f"cuda (mlx {mx.__version__}, {platform.node()})",
    }
    writer = MlxPrefixWriter(
        str(args.out),
        binding,
        run_id=args.run_id,
        host_id=platform.node(),
        producer="mlx-stq",
        producer_class="mlx-mxfp4/cuda",
        start_floor_gb=args.start_floor_gb,
        stop_floor_gb=args.stop_floor_gb,
    )

    # 1. Token map & Engram hash layout
    t0 = time.perf_counter()
    token_map = build_compressed_token_map_from_file(tok_path, int(config["engram_compressed_vocab_size"]))
    layout = er.hash_layout(config)
    print(f"[b20-mxfp4] compressed token_map ready ({len(token_map)} -> {config['engram_compressed_vocab_size']}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Download embed + Engram L1/L14 shards, pre-extract all needed Engram records into host RAM
    embed_shard_name = weight_map["embed.weight"]
    embed_shard = _ensure_shard(args.model_dir, embed_shard_name, args.hf_repo)
    embed_table = BF16EmbedTable(embed_shard)

    engram_shards: dict[int, Path] = {}
    for el in config["engram_layer_ids"]:
        sname = weight_map[f"layers.{el}.engram.embed.weight"]
        engram_shards[int(el)] = _ensure_shard(args.model_dir, sname, args.hf_repo)
    engram_src = er.SushiContainer(engram_shards, config)

    # Pre-compute hashes and gather unique Engram rows per layer into host memory so we can free 47/48 shards!
    all_hashes = [er.hash_ids(r.reshape(1, -1), token_map, config, layout) for r in todo_rows]
    engram_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for el in config["engram_layer_ids"]:
        li = config["engram_layer_ids"].index(el)
        uniq = np.unique(np.concatenate([hh[0, :, li].reshape(-1) for hh in all_hashes]))
        recs = engram_src.read_rows(int(el), uniq, workers=8)
        engram_cache[int(el)] = (uniq, recs)
        print(f"[b20-mxfp4] cached {len(uniq)} unique Engram rows for L{el} ({recs.nbytes / 1e6:.1f} MB)", flush=True)
    if args.cleanup_prefix_shards:
        for p in set(engram_shards.values()):
            p.unlink(missing_ok=True)
            print(f"[b20-mxfp4] cleaned up {p.name}", flush=True)

    class _MemEngram:
        def read_rows(self, layer: int, unique: np.ndarray, workers: int = 1) -> np.ndarray:
            ids, rec = engram_cache[int(layer)]
            pos = np.searchsorted(ids, unique)
            return rec[pos]

    mem_engram = _MemEngram()

    # 3. Group rows so activations stay comfortably inside GPU VRAM while running layer-major across ALL groups
    groups = _group_rows(todo_keys, todo_rows, int(args.group_tokens))
    # Map each row's hash alongside its group
    group_hashes: list[list[np.ndarray]] = []
    off = 0
    for _, gr in groups:
        group_hashes.append(all_hashes[off : off + len(gr)])
        off += len(gr)

    # Store per-group activations on host numpy between layers so we only load each 6.9 GB layer shard ONCE!
    # Wait: for <= 4000 rows (~4M tokens), holding states in a scratch dir on disk avoids host RAM spikes!
    scratch = args.out / "_layer_state_tmp"
    scratch.mkdir(parents=True, exist_ok=True)

    def _save_group(gi: int, hs, pres, sts) -> None:
        arrs = {}
        for ri, (h, pre, st) in enumerate(zip(hs, pres, sts)):
            arrs[f"h_{ri}"] = np.array(h.view(mx.uint16))
            arrs[f"pre_{ri}"] = np.array(pre.astype(mx.float32))
            arrs[f"kv0_{ri}"] = np.array(st["shared_kv"].view(mx.uint16))
            arrs[f"kv1_{ri}"] = np.array(st["index_keys"].view(mx.uint16))
            arrs[f"kv2_{ri}"] = np.array(st["selected"]).astype(np.int32)
            arrs[f"kv3_{ri}"] = np.array(st["candidates"]).astype(np.uint8)
        tmp = scratch / f"g{gi:04d}.tmp.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, scratch / f"g{gi:04d}.npz")

    def _load_group(gi: int, n_rows: int):
        zf = np.load(scratch / f"g{gi:04d}.npz")
        hs, pres, sts = [], [], []
        for ri in range(n_rows):
            hs.append(mx.array(zf[f"h_{ri}"]).view(mx.bfloat16))
            pres.append(mx.array(zf[f"pre_{ri}"]))
            sts.append({
                "shared_kv": mx.array(zf[f"kv0_{ri}"]).view(mx.bfloat16),
                "index_keys": mx.array(zf[f"kv1_{ri}"]).view(mx.bfloat16),
                "selected": mx.array(zf[f"kv2_{ri}"]),
                "candidates": mx.array(zf[f"kv3_{ri}"]),
            })
        return hs, pres, sts

    # Initialize group states from embed.weight
    hc_mult = int(config["hc_mult"])
    hidden = int(config["hidden_size"])
    head_dim = int(config["head_dim"])
    idx_dim = int(config["index_head_dim"])
    eye0 = mx.eye(hc_mult, dtype=mx.float32)[0]
    for gi, (_, gr) in enumerate(groups):
        hs, pres, sts = [], [], []
        for r in gr:
            emb = embed_table.rows(r)
            s = emb.shape[0]
            h = mx.broadcast_to(emb[:, None, :], (s, hc_mult, hidden)) + mx.zeros((s, hc_mult, hidden), dtype=mx.bfloat16)
            pre = mx.broadcast_to(eye0, (s, hc_mult)) + 0.0
            st = {
                "shared_kv": mx.zeros((0, head_dim), dtype=mx.bfloat16),
                "index_keys": mx.zeros((0, idx_dim), dtype=mx.bfloat16),
                "selected": mx.zeros((s, 0), dtype=mx.int32),
                "candidates": mx.zeros((s, 0), dtype=mx.uint8),
            }
            mx.eval(h, pre)
            hs.append(h); pres.append(pre); sts.append(st)
        _save_group(gi, hs, pres, sts)
    del embed_table
    if args.cleanup_prefix_shards:
        embed_shard.unlink(missing_ok=True)
        print(f"[b20-mxfp4] cleaned up {embed_shard.name}", flush=True)

    # 4. Run layers 0 .. boundary-1, loading ONE layer shard at a time across ALL groups!
    t_all = time.perf_counter()
    for layer_id in range(int(args.boundary)):
        layer_shards = sorted({
            v for k, v in weight_map.items() if k.startswith(f"layers.{layer_id}.")
        })
        for sn in layer_shards:
            _ensure_shard(args.model_dir, sn, args.hf_repo)

        t_l = time.perf_counter()
        idx_reader = qmm_moe._SafetensorIndex(args.model_dir, max_cached_shards=2)
        W = qmm_moe.MXFP4PrefixWeights(idx_reader, layer_id, config, pin_gpu=True)
        is_eng = layer_id in config["engram_layer_ids"]

        for gi, (gk, gr) in enumerate(groups):
            hs, pres, sts = _load_group(gi, len(gr))
            eng = (
                [engram_rows_for(mem_engram, layer_id, hh, config) for hh in group_hashes[gi]]
                if is_eng
                else None
            )
            hs, pres, _ = prefix_layer_group(W, hs, pres, sts, eng)
            mx.eval(*hs, *pres)
            if layer_id == int(args.boundary) - 1:
                for k, r, h, pre, st in zip(gk, gr, hs, pres, sts):
                    state = MlxPrefixProducer.entry_state(h, pre, st)
                    writer.put(
                        r,
                        state,
                        group_rows=gr,
                        engram_source={"format": "official-mxfp4-safetensors"},
                        numerics={"per_sequence": True, "weights_format": "mxfp4"},
                    )
            else:
                _save_group(gi, hs, pres, sts)
            del hs, pres, sts, eng
            mx.clear_cache()

        del W, idx_reader
        mx.clear_cache()
        print(
            f"[b20-mxfp4] layer {layer_id:02d}/{args.boundary - 1} done across {len(todo_rows)} rows "
            f"in {time.perf_counter() - t_l:.1f}s (total {time.perf_counter() - t_all:.1f}s)",
            flush=True,
        )
        if args.cleanup_prefix_shards:
            # Only delete shards not needed by any layer >= layer_id + 1
            future_shards = {
                v for k, v in weight_map.items()
                if any(k.startswith(f"layers.{fl}.") for fl in range(layer_id + 1, 40))
                or k in ("head.weight", "norm.weight")
            }
            for sn in layer_shards:
                if sn not in future_shards:
                    (args.model_dir / sn).unlink(missing_ok=True)
                    print(f"[b20-mxfp4] cleaned up {sn}", flush=True)

    # Clean up temporary intermediate group npzs
    for f in scratch.glob("*.npz"):
        f.unlink(missing_ok=True)
    scratch.rmdir()
    print(f"[b20-mxfp4] COMPLETE: wrote {len(todo_rows)} boundary-{args.boundary} entries in {time.perf_counter() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
