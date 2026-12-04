"""Fused MLX gather_qmm routed MoE backend and official DeepSeek-V4.1-Flash-1017 MXFP4/MXFP8 loader.

Provides two drop-in acceleration paths for `exl3_mlx.block.Layer`:
1. Official `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`MXFP8` block-[32,32] trunks + `MXFP4` routed experts,
   `KLD = 0.000`), loaded directly from HF safetensors shards (`layers.{L}.*`) with zero STQ decode or Hadamard
   overhead.
2. On-the-fly conversion of existing `1.75-bpw` STQ `LayerWeights` into a GPU-resident `QMMExpertBank`
   (`EXL3_QMM_MOE=mxfp4|affine4|affine3|affine2`), replacing the 384-iteration serial Python STQ loop with
   3 sorted `mx.gather_qmm` calls per layer (forward + exact `mx.vjp` backward).
"""
from __future__ import annotations

import json
import os
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import stq
from .gate import DeepSeekGate
from .hc import HyperConnection

QMM_MODES = {
    "mxfp4": {"group_size": 32, "bits": 4, "mode": "mxfp4"},
    "affine4": {"group_size": 64, "bits": 4, "mode": "affine"},
    "affine3": {"group_size": 64, "bits": 3, "mode": "affine"},
    "affine2": {"group_size": 64, "bits": 2, "mode": "affine"},
}

_QMM_BANKS: dict[tuple, "QMMExpertBank"] = {}


def qmm_moe_mode() -> str:
    """Return configured STQ->QMM conversion mode ('', 'mxfp4', 'affine4', 'affine3', 'affine2')."""
    m = (os.environ.get("EXL3_QMM_MOE", "") or "").strip().lower()
    if m and m not in QMM_MODES:
        raise ValueError(f"EXL3_QMM_MOE={m!r} must be one of {sorted(QMM_MODES)} or empty")
    return m


def clear_qmm_cache() -> None:
    _QMM_BANKS.clear()


class _ShapeProxy:
    """Minimal proxy so `W.wq_a.m.shape` returns `(in_features, out_features)` as expected by `init_lora`."""

    def __init__(self, shape: tuple[int, int]):
        self.shape = shape


class DenseLinear:
    """Drop-in replacement for `block.STQ` backed by a dense `[out, in]` bf16/fp16 weight matrix."""

    def __init__(self, weight_out_in: mx.array):
        self.w = weight_out_in
        out_f, in_f = int(weight_out_in.shape[0]), int(weight_out_in.shape[1])
        self.m = _ShapeProxy((in_f, out_f))

    def f32(self, x: mx.array) -> mx.array:
        return x.astype(mx.float32) @ self.w.astype(mx.float32).T

    def __call__(self, x: mx.array) -> mx.array:
        return self.f32(x).astype(x.dtype)


def dequant_block_fp8(
    weight_u8: np.ndarray,
    scale_e8m0: np.ndarray,
    block: tuple[int, int] = (32, 32),
    dtype=mx.bfloat16,
) -> mx.array:
    """Dequantize DeepSeek-V4.1 block-[32,32] F8_E4M3 weight + F8_E8M0 scale into `dtype` `[out, in]`.

    Uses MLX's native `mx.dequantize(..., group_size=32, bits=8, mode='mxfp8')` by repeating the
    block-row scale along axis 0 by `block[0]`.
    """
    bo, bi = int(block[0]), int(block[1])
    if bi != 32:
        raise ValueError(f"mxfp8 dequant requires column block 32, got {block}")
    w = np.ascontiguousarray(weight_u8).view(np.uint8)
    s = np.ascontiguousarray(scale_e8m0).view(np.uint8)
    out_f, in_f = w.shape
    if in_f % 32 != 0 or out_f % bo != 0:
        raise ValueError(f"weight shape {w.shape} not divisible by block {block}")
    s_row = np.repeat(s, bo, axis=0)
    if s_row.shape != (out_f, in_f // 32):
        raise ValueError(f"expanded scale shape {s_row.shape} != expected {(out_f, in_f // 32)}")
    # mx.dequantize(..., bits=8, mode="mxfp8") expects uint32 packed 4x fp8 bytes along last dim.
    w_u32 = mx.array(w.view(np.uint32))
    s_mx = mx.array(s_row)
    return mx.dequantize(w_u32, s_mx, group_size=32, bits=8, mode="mxfp8", dtype=dtype)


def stq_to_dense_t(stq_lin) -> mx.array:
    """Convert an `exl3_mlx.block.STQ` linear (`y = had(had(x*suh) @ M) * svh`) to `[out, in]` fp32."""
    m = stq_lin.m.astype(mx.float32)  # [in, out]
    suh = stq_lin.suh.astype(mx.float32)  # [in]
    svh = stq_lin.svh.astype(mx.float32)  # [out]
    # H128 is symmetric orthogonal: had(x*suh) @ M = (x*suh) @ (H128 @ M)
    hm = stq.hadamard128(stq.hadamard128(m.T).T)
    w_in_out = (suh[:, None] * hm) * svh[None, :]
    return w_in_out.T  # [out, in] fp32


def _read_st_raw_slice(path: str, name: str) -> tuple[np.ndarray, str, list[int]]:
    """Read raw bytes of a safetensors tensor without converting exotic dtypes (F8_E4M3, F8_E8M0, I8, BF16, F32)."""
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    meta = hdr[name]
    dt_str = meta["dtype"]
    shape = list(meta["shape"])
    off0, off1 = meta["data_offsets"]
    raw_dt = {
        "F8_E4M3": np.uint8,
        "F8_E8M0": np.uint8,
        "I8": np.uint8,
        "U8": np.uint8,
        "BF16": np.uint16,
        "F16": np.float16,
        "F32": np.float32,
        "I32": np.int32,
        "U32": np.uint32,
    }[dt_str]
    nbytes = off1 - off0
    count = nbytes // np.dtype(raw_dt).itemsize
    arr = np.fromfile(path, dtype=raw_dt, count=count, offset=8 + hlen + off0)
    return arr.reshape(shape), dt_str, shape


class _SafetensorIndex:
    """Lightweight cached reader over a HF `model.safetensors.index.json` directory.

    Reads each shard sequentially ONCE into a small LRU byte buffer (2 shards max) and advises the OS
    to drop page cache via `POSIX_FADV_DONTNEED`, avoiding thousands of random FUSE/overlay pread syscalls.
    """

    def __init__(self, root: str | Path, max_cached_shards: int = 2):
        self.root = Path(root)
        idx = json.loads((self.root / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self._headers: dict[str, tuple[int, dict]] = {}
        self._buffers: dict[str, memoryview] = {}
        self._order: list[str] = []
        self._max_cached = max(1, int(max_cached_shards))

    def _load_shard(self, shard: str) -> tuple[int, dict, memoryview]:
        mv = self._buffers.get(shard)
        if mv is not None:
            base, hdr = self._headers[shard]
            return base, hdr, mv
        while len(self._order) >= self._max_cached:
            old = self._order.pop(0)
            old_mv = self._buffers.pop(old, None)
            if old_mv is not None:
                old_mv.release()
        path = self.root / shard
        fd = os.open(str(path), os.O_RDONLY)
        try:
            st_size = os.fstat(fd).st_size
            # Sequential read in large 64 MB chunks into a single bytearray
            buf = bytearray(st_size)
            view = memoryview(buf)
            pos = 0
            while pos < st_size:
                chunk = os.pread(fd, min(64 << 20, st_size - pos), pos)
                if not chunk:
                    break
                n = len(chunk)
                view[pos : pos + n] = chunk
                pos += n
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        finally:
            os.close(fd)
        hlen = struct.unpack("<Q", view[:8])[0]
        hdr = json.loads(bytes(view[8 : 8 + hlen]))
        base = 8 + hlen
        self._headers[shard] = (base, hdr)
        self._buffers[shard] = view
        self._order.append(shard)
        return base, hdr, view

    def drop_shard_cache(self, shard: str) -> None:
        pass  # Managed automatically by the 2-shard LRU buffer

    def close_all(self) -> None:
        while self._order:
            old = self._order.pop(0)
            old_mv = self._buffers.pop(old, None)
            if old_mv is not None:
                old_mv.release()

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def read_raw(self, name: str) -> tuple[np.ndarray, str]:
        shard = self.weight_map[name]
        base, hdr, view = self._load_shard(shard)
        meta = hdr[name]
        dt_str = meta["dtype"]
        shape = meta["shape"]
        off0, off1 = meta["data_offsets"]
        raw_dt = {
            "F8_E4M3": np.uint8,
            "F8_E8M0": np.uint8,
            "I8": np.uint8,
            "U8": np.uint8,
            "BF16": np.uint16,
            "F16": np.float16,
            "F32": np.float32,
            "I32": np.int32,
            "U32": np.uint32,
        }[dt_str]
        arr = np.frombuffer(view[base + off0 : base + off1], dtype=raw_dt).reshape(shape)
        return arr, dt_str

    def read_f32(self, name: str) -> mx.array:
        arr, dt_str = self.read_raw(name)
        if dt_str == "BF16":
            f32 = (arr.astype(np.uint32) << 16).view(np.float32)
            return mx.array(f32)
        return mx.array(arr.astype(np.float32))

    def read_bf16(self, name: str) -> mx.array:
        arr, dt_str = self.read_raw(name)
        if dt_str == "BF16":
            return mx.array(arr).view(mx.bfloat16)
        return mx.array(arr.astype(np.float32)).astype(mx.bfloat16)

    def read_linear(self, base_name: str, block: tuple[int, int] = (32, 32)) -> DenseLinear:
        w_key = f"{base_name}.weight"
        s_key = f"{base_name}.scale"
        if self.has(s_key):
            w_raw, dt = self.read_raw(w_key)
            s_raw, _ = self.read_raw(s_key)
            if dt != "F8_E4M3":
                raise ValueError(f"Expected F8_E4M3 for {w_key}, got {dt}")
            return DenseLinear(dequant_block_fp8(w_raw, s_raw, block=block, dtype=mx.bfloat16))
        return DenseLinear(self.read_bf16(w_key))


class QMMExpertBank:
    """Stacked quantized MoE experts `[E, out, in_packed]` executed via sorted `mx.gather_qmm`.

    Each of `w1`, `w3`, `w2` is `(wq, scales, biases)` (with `biases=None` for `mxfp4`).
    Supports optional host-resident numpy storage (`pin_gpu=False`) for non-core layers when VRAM is tight.
    """

    def __init__(
        self,
        w1: tuple[mx.array, mx.array, mx.array | None],
        w3: tuple[mx.array, mx.array, mx.array | None],
        w2: tuple[mx.array, mx.array, mx.array | None],
        mode_name: str,
        *,
        pin_gpu: bool = True,
        token_chunk: int = 1024,
    ):
        if mode_name not in QMM_MODES:
            raise ValueError(f"Unknown QMM mode {mode_name!r}")
        self.mode_name = mode_name
        self.kw = dict(QMM_MODES[mode_name])
        self.token_chunk = int(token_chunk)
        self.pin_gpu = bool(pin_gpu)
        self.n_exp = int(w1[0].shape[0])
        if self.pin_gpu:
            self._gpu = (w1, w3, w2)
            self._host = None
            mx.eval(*[t for tri in self._gpu for t in tri if t is not None])
        else:
            mx.eval(*[t for tri in (w1, w3, w2) for t in tri if t is not None])
            self._host = tuple(
                tuple(None if t is None else np.array(t) for t in tri) for tri in (w1, w3, w2)
            )
            self._gpu = None

    def nbytes(self) -> int:
        tris = self._gpu if self._gpu is not None else self._host
        return sum(t.nbytes for tri in tris for t in tri if t is not None)

    def _active_tris(self):
        if self._gpu is not None:
            return self._gpu
        import time as _time
        from . import block as _block
        t0 = _time.perf_counter()
        tris = tuple(
            tuple(None if a is None else mx.array(a) for a in tri) for tri in self._host
        )
        flat = [t for tri in tris for t in tri if t is not None]
        if flat:
            mx.eval(*flat)
        _block._tick("qmm_host_materialize", t0)
        _block.STATS["qmm_host_calls"] = _block.STATS.get("qmm_host_calls", 0) + 1
        return tris

    @classmethod
    def from_mxfp4_index(
        cls,
        index: _SafetensorIndex,
        layer: int,
        n_exp: int,
        *,
        pin_gpu: bool = True,
        token_chunk: int = 1024,
    ) -> "QMMExpertBank":
        """Load official DeepSeek-V4.1-Flash-1017 `MXFP4` experts (`I8` weight + `F8_E8M0` scale) directly."""
        tris = []
        shards_used = set()
        for proj in ("w1", "w3", "w2"):
            k0 = f"layers.{layer}.ffn.experts.0.{proj}.weight"
            shards_used.add(index.weight_map[k0])
            w0, _ = index.read_raw(k0)
            s0, _ = index.read_raw(f"layers.{layer}.ffn.experts.0.{proj}.scale")
            o, ib = w0.shape
            if ib % 4 != 0:
                raise ValueError(f"MXFP4 packed byte width {ib} must be divisible by 4")
            W_all = np.empty((n_exp, o, ib // 4), dtype=np.uint32)
            S_all = np.empty((n_exp, *s0.shape), dtype=np.uint8)
            W_all[0] = np.ascontiguousarray(w0).view(np.uint32)
            S_all[0] = s0
            for e in range(1, n_exp):
                ke = f"layers.{layer}.ffn.experts.{e}.{proj}.weight"
                shards_used.add(index.weight_map[ke])
                we, _ = index.read_raw(ke)
                se, _ = index.read_raw(f"layers.{layer}.ffn.experts.{e}.{proj}.scale")
                W_all[e] = np.ascontiguousarray(we).view(np.uint32)
                S_all[e] = se
            if pin_gpu:
                wm, sm = mx.array(W_all), mx.array(S_all)
                mx.eval(wm, sm)
                del W_all, S_all
                tris.append((wm, sm, None))
            else:
                tris.append((W_all, S_all, None))
        for sh in shards_used:
            index.drop_shard_cache(sh)
        if not pin_gpu:
            obj = cls.__new__(cls)
            obj.mode_name = "mxfp4"
            obj.kw = dict(QMM_MODES["mxfp4"])
            obj.token_chunk = int(token_chunk)
            obj.pin_gpu = False
            obj.n_exp = int(n_exp)
            obj._gpu = None
            obj._host = tuple(tris)
            return obj
        return cls(tris[0], tris[1], tris[2], "mxfp4", pin_gpu=True, token_chunk=token_chunk)

    @classmethod
    def from_stq_layer(
        cls,
        W,
        mode_name: str = "affine3",
        *,
        pin_gpu: bool = True,
        token_chunk: int = 1024,
        batch_experts: int = 16,
    ) -> "QMMExpertBank":
        """Convert an STQ `LayerWeights` once into a stacked `QMMExpertBank`."""
        if mode_name not in QMM_MODES:
            raise ValueError(f"Unknown QMM mode {mode_name!r}")
        kw = QMM_MODES[mode_name]
        n_exp = int(W.config["n_routed_experts"])
        projs = ([], [], [])  # w1, w3, w2 -> lists of (wq, s, b) chunks
        for e0 in range(0, n_exp, batch_experts):
            e1 = min(n_exp, e0 + batch_experts)
            ws_chunk = ([], [], [])
            for e in range(e0, e1):
                ms = W.expert(e)
                for p in range(3):
                    ws_chunk[p].append(stq_to_dense_t(ms[p]))
            for p in range(3):
                stack = mx.stack(ws_chunk[p], axis=0)  # [B, out, in] fp16
                q = mx.quantize(stack, **kw)
                wq, sc = q[0], q[1]
                bi = q[2] if len(q) > 2 else None
                mx.eval(*([wq, sc] + ([bi] if bi is not None else [])))
                projs[p].append((wq, sc, bi))
        tris = []
        for p in range(3):
            w_all = mx.concatenate([c[0] for c in projs[p]], axis=0)
            s_all = mx.concatenate([c[1] for c in projs[p]], axis=0)
            b_all = None if projs[p][0][2] is None else mx.concatenate([c[2] for c in projs[p]], axis=0)
            mx.eval(*([w_all, s_all] + ([b_all] if b_all is not None else [])))
            tris.append((w_all, s_all, b_all))
        return cls(tris[0], tris[1], tris[2], mode_name, pin_gpu=pin_gpu, token_chunk=token_chunk)

    def _chunk_fwd(
        self,
        x_c: mx.array,
        w_c: mx.array,
        sorted_e: mx.array,
        tok_of: mx.array,
        order: mx.array,
        inv_order: mx.array,
        valid_mask: mx.array,
        tris,
        limit: float,
    ) -> mx.array:
        (w1, s1, b1), (w3, s3, b3), (w2, s2, b2) = tris
        c_len, k_top = int(w_c.shape[0]), int(w_c.shape[1])
        d_in = int(x_c.shape[1])
        kw = self.kw
        zs = x_c[tok_of][:, None, :]  # [C*K, 1, D]
        ws = mx.where(valid_mask, w_c, 0.0).reshape(-1)[order][:, None]  # [C*K, 1]
        gate = mx.gather_qmm(
            zs, w1, s1, b1, rhs_indices=sorted_e, transpose=True, sorted_indices=True, **kw
        ).squeeze(1).astype(mx.float32)
        up = mx.gather_qmm(
            zs, w3, s3, b3, rhs_indices=sorted_e, transpose=True, sorted_indices=True, **kw
        ).squeeze(1).astype(mx.float32)
        if limit > 0:
            gate = mx.where(gate < limit, gate, limit)
            up = mx.clip(up, -limit, limit)
        hid = ((gate * mx.sigmoid(gate)) * up * ws).astype(x_c.dtype)
        y = mx.gather_qmm(
            hid[:, None, :], w2, s2, b2, rhs_indices=sorted_e, transpose=True, sorted_indices=True, **kw
        ).squeeze(1).astype(mx.float32)
        return y[inv_order].reshape(c_len, k_top, d_in).sum(axis=1)

    @staticmethod
    def _prep_indices(idx_c: mx.array):
        k_top = int(idx_c.shape[1])
        valid = idx_c >= 0
        eidx = mx.where(valid, idx_c, 0).astype(mx.uint32)
        flat_e = eidx.reshape(-1)
        order = mx.argsort(flat_e)
        inv_order = mx.argsort(order)
        sorted_e = flat_e[order]
        tok_of = order // k_top
        return sorted_e, tok_of, order, inv_order, valid

    def _effective_token_chunk(self) -> int:
        raw = os.environ.get("EXL3_QMM_TOKEN_CHUNK", "").strip()
        if raw:
            return max(64, int(raw))
        return int(self.token_chunk)

    def forward(self, xs: list[mx.array], idxs: list[mx.array], ws: list[mx.array], limit: float) -> list[mx.array]:
        tris = self._active_tris()
        tc = self._effective_token_chunk()
        if len(xs) > 1 and os.environ.get("EXL3_QMM_CONCAT_ROWS", "0") == "1":
            lens = [int(x.shape[0]) for x in xs]
            x_all = mx.concatenate(xs, axis=0)
            idx_all = mx.concatenate(idxs, axis=0)
            w_all = mx.concatenate(ws, axis=0)
            s_tot = int(x_all.shape[0])
            parts = []
            for c0 in range(0, s_tot, tc):
                c1 = min(s_tot, c0 + tc)
                sorted_e, tok_of, order, inv_order, valid = self._prep_indices(idx_all[c0:c1])
                y_c = self._chunk_fwd(x_all[c0:c1], w_all[c0:c1], sorted_e, tok_of, order, inv_order, valid, tris, limit)
                mx.eval(y_c)
                parts.append(y_c)
            y_all = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
            splits = np.cumsum(lens[:-1]).tolist()
            return list(mx.split(y_all, splits, axis=0))
        outs = []
        for x, idx, w in zip(xs, idxs, ws):
            s_len = int(x.shape[0])
            parts = []
            for c0 in range(0, s_len, tc):
                c1 = min(s_len, c0 + tc)
                sorted_e, tok_of, order, inv_order, valid = self._prep_indices(idx[c0:c1])
                y_c = self._chunk_fwd(x[c0:c1], w[c0:c1], sorted_e, tok_of, order, inv_order, valid, tris, limit)
                mx.eval(y_c)
                parts.append(y_c)
            outs.append(parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0))
        return outs

    def backward(
        self,
        xs: list[mx.array],
        idxs: list[mx.array],
        ws: list[mx.array],
        cots: list[mx.array],
        limit: float,
    ) -> tuple[list[mx.array], list[mx.array]]:
        tris = self._active_tris()
        tc = self._effective_token_chunk()
        if len(xs) > 1 and os.environ.get("EXL3_QMM_CONCAT_ROWS", "0") == "1":
            lens = [int(x.shape[0]) for x in xs]
            x_all = mx.concatenate(xs, axis=0)
            idx_all = mx.concatenate(idxs, axis=0)
            w_all = mx.concatenate(ws, axis=0)
            cot_all = mx.concatenate(cots, axis=0)
            s_tot = int(x_all.shape[0])
            dx_parts, dw_parts = [], []
            for c0 in range(0, s_tot, tc):
                c1 = min(s_tot, c0 + tc)
                sorted_e, tok_of, order, inv_order, valid = self._prep_indices(idx_all[c0:c1])
                _, (dx_c, dw_c) = mx.vjp(
                    lambda z, ww: self._chunk_fwd(z, ww, sorted_e, tok_of, order, inv_order, valid, tris, limit),
                    [x_all[c0:c1], w_all[c0:c1]],
                    [cot_all[c0:c1].astype(mx.float32)],
                )
                dx_f = dx_c.astype(mx.float32)
                dw_f = dw_c.astype(mx.float32)
                mx.eval(dx_f, dw_f)
                dx_parts.append(dx_f)
                dw_parts.append(dw_f)
            dx_all = dx_parts[0] if len(dx_parts) == 1 else mx.concatenate(dx_parts, axis=0)
            dw_all = dw_parts[0] if len(dw_parts) == 1 else mx.concatenate(dw_parts, axis=0)
            splits = np.cumsum(lens[:-1]).tolist()
            return list(mx.split(dx_all, splits, axis=0)), list(mx.split(dw_all, splits, axis=0))
        dxs, dws = [], []
        for x, idx, w, cot in zip(xs, idxs, ws, cots):
            s_len = int(x.shape[0])
            dx_parts, dw_parts = [], []
            for c0 in range(0, s_len, tc):
                c1 = min(s_len, c0 + tc)
                sorted_e, tok_of, order, inv_order, valid = self._prep_indices(idx[c0:c1])
                _, (dx_c, dw_c) = mx.vjp(
                    lambda z, ww: self._chunk_fwd(z, ww, sorted_e, tok_of, order, inv_order, valid, tris, limit),
                    [x[c0:c1], w[c0:c1]],
                    [cot[c0:c1].astype(mx.float32)],
                )
                dx_f = dx_c.astype(mx.float32)
                dw_f = dw_c.astype(mx.float32)
                mx.eval(dx_f, dw_f)
                dx_parts.append(dx_f)
                dw_parts.append(dw_f)
            dxs.append(dx_parts[0] if len(dx_parts) == 1 else mx.concatenate(dx_parts, axis=0))
            dws.append(dw_parts[0] if len(dw_parts) == 1 else mx.concatenate(dw_parts, axis=0))
        return dxs, dws


def get_or_build_stq_qmm_bank(W) -> QMMExpertBank | None:
    """Return a cached `QMMExpertBank` for an STQ `LayerWeights` when `EXL3_QMM_MOE` is enabled.

    Core layers (24..35) are pinned in GPU VRAM (`pin_gpu=True`); non-core layers (21..23, 36..39) are
    pinned in GPU when `EXL3_QMM_ALL_LAYERS=1`, or kept in host RAM (`pin_gpu=False`, ~5.3 GB/layer in
    affine3) when `EXL3_QMM_OFFLOAD_NONCORE=1` so all 19 layers run 100% fused `gather_qmm` inside a single
    80-96 GB GPU!
    """
    mode = qmm_moe_mode()
    if not mode:
        return None
    layer_id = getattr(W, "layer", -1)
    all_gpu = os.environ.get("EXL3_QMM_ALL_LAYERS", "0") == "1"
    offload_noncore = os.environ.get("EXL3_QMM_OFFLOAD_NONCORE", "1") == "1"
    is_core = 24 <= layer_id <= 35
    if not is_core and not all_gpu and not offload_noncore:
        return None
    pin_gpu = is_core or all_gpu
    key = (getattr(W, "banks_path", None) or id(W), mode, pin_gpu)
    bank = _QMM_BANKS.get(key)
    if bank is None:
        t0 = time.perf_counter()
        tc = int(os.environ.get("EXL3_QMM_TOKEN_CHUNK", "1024"))
        bank = QMMExpertBank.from_stq_layer(W, mode_name=mode, pin_gpu=pin_gpu, token_chunk=tc)
        _QMM_BANKS[key] = bank
        loc = "VRAM" if pin_gpu else "hostRAM"
        print(
            f"[qmm_moe] built layer {layer_id} {mode} bank ({bank.nbytes() / 1e9:.2f} GB in {loc}) "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return bank


class MXFP4LayerWeights:
    """Official `deepseek-ai/DeepSeek-V4.1-Flash-1017` consumer layer weights (MXFP8 trunk + MXFP4 MoE)."""

    def __init__(self, index: _SafetensorIndex, layer: int, config: dict, *, pin_gpu: bool = True):
        self.layer = int(layer)
        self.config = config
        p = f"layers.{layer}"
        self.wq_a = index.read_linear(f"{p}.attn.wq_a")
        self.wq_b = index.read_linear(f"{p}.attn.wq_b")
        self.wkv = index.read_linear(f"{p}.attn.wkv")
        self.wo_b = index.read_linear(f"{p}.attn.wo_b")
        # wo_a in official DeepSeek-V4.1 is stacked [8192, 4096] across o_groups=8 groups of [1024, 4096]
        wo_a_full = index.read_linear(f"{p}.attn.wo_a").w
        og = int(config["o_groups"])
        chunks = mx.split(wo_a_full, og, axis=0)
        self.wo_a = [DenseLinear(c) for c in chunks]
        self.w1 = index.read_linear(f"{p}.ffn.shared_experts.w1")
        self.w3 = index.read_linear(f"{p}.ffn.shared_experts.w3")
        self.w2 = index.read_linear(f"{p}.ffn.shared_experts.w2")
        self.index_source = layer in config["index_source_layer_ids"]
        if self.index_source:
            self.iq_b = index.read_linear(f"{p}.attn.indexer.wq_b")
            self.idx_w = index.read_bf16(f"{p}.attn.indexer.weights_proj.weight")
        self.gate = DeepSeekGate(
            index.read_bf16(f"{p}.ffn.gate.weight"),
            index.read_f32(f"{p}.ffn.gate.bias"),
            top_k=config["num_experts_per_tok"],
            route_scale=config["routed_scaling_factor"],
        )
        self.q_norm = index.read_f32(f"{p}.attn.q_norm.weight")
        self.kv_norm = index.read_f32(f"{p}.attn.kv_norm.weight")
        self.attn_norm = index.read_f32(f"{p}.attn_norm.weight")
        self.ffn_norm = index.read_f32(f"{p}.ffn_norm.weight")
        self.sink = index.read_f32(f"{p}.attn.attn_sink")
        self.hc_attn = HyperConnection(
            index.read_f32(f"{p}.hc_attn_fn"),
            index.read_f32(f"{p}.hc_attn_scale"),
            index.read_f32(f"{p}.hc_attn_base"),
            hc_mult=config["hc_mult"],
            sinkhorn_iters=config["hc_sinkhorn_iters"],
            eps=config["hc_eps"],
        )
        self.hc_ffn = HyperConnection(
            index.read_f32(f"{p}.hc_ffn_fn"),
            index.read_f32(f"{p}.hc_ffn_scale"),
            index.read_f32(f"{p}.hc_ffn_base"),
            hc_mult=config["hc_mult"],
            sinkhorn_iters=config["hc_sinkhorn_iters"],
            eps=config["hc_eps"],
        )
        self.limit = float(config["swiglu_limit"])
        tc = int(os.environ.get("EXL3_QMM_TOKEN_CHUNK", "1024"))
        t_load0 = time.perf_counter()
        self.qmm_bank = QMMExpertBank.from_mxfp4_index(
            index, layer, int(config["n_routed_experts"]), pin_gpu=pin_gpu, token_chunk=tc
        )
        mx.eval(
            self.wq_a.w, self.wq_b.w, self.wkv.w, self.wo_b.w,
            self.w1.w, self.w3.w, self.w2.w, *[g.w for g in self.wo_a],
        )
        print(
            f"[mxfp4-load] layer {layer} ready ({self.qmm_bank.nbytes() / 1e9:.2f} GB "
            f"{'VRAM' if pin_gpu else 'hostRAM'}) in {time.perf_counter() - t_load0:.1f}s",
            flush=True,
        )


class MXFP4PrefixWeights:
    """Official `deepseek-ai/DeepSeek-V4.1-Flash-1017` prefix/spec layer weights (e.g. frozen spec layer 20)."""

    def __init__(self, index: _SafetensorIndex, layer: int, config: dict, *, pin_gpu: bool = False):
        self.base = MXFP4LayerWeights(index, layer, config, pin_gpu=pin_gpu)
        self.layer = int(layer)
        self.config = config
        p = f"layers.{layer}"
        self.ratio = int(config["compress_ratios"][layer])
        self.kv_source = layer in config["kv_source_layer_ids"]
        self.index_source = layer in config["index_source_layer_ids"]
        self.candidate_source = layer == config.get("candidate_source_layer_id", -1)
        if self.kv_source:
            self.comp_wkv = index.read_linear(f"{p}.attn.compressor.wkv")
            self.comp_wgate = index.read_linear(f"{p}.attn.compressor.wgate") if self.ratio > 1 else None
            self.comp_norm = index.read_f32(f"{p}.attn.compressor.norm.weight")
            if self.index_source:
                self.idx_wk = index.read_linear(f"{p}.attn.indexer.wk")
                self.idx_k_norm = index.read_f32(f"{p}.attn.indexer.k_norm.weight")
        self.engram = layer in config.get("engram_layer_ids", ())
        if self.engram:
            self.eng_wkv = index.read_linear(f"{p}.engram.wkv")
            self.eng_q = index.read_f32(f"{p}.engram.q_weight")
            self.eng_k = index.read_f32(f"{p}.engram.k_weight")


def is_mxfp4_checkpoint(pack_dir: str | Path) -> bool:
    return (Path(pack_dir) / "model.safetensors.index.json").exists()


def load_mxfp4_head_norm(index: _SafetensorIndex) -> tuple[mx.array, mx.array]:
    head = index.read_bf16("head.weight")
    norm = index.read_f32("norm.weight")
    mx.eval(head, norm)
    return head, norm


def parse_pin_layers(layers: tuple[int, ...]) -> set[int]:
    """Parse EXL3_QMM_PIN_LAYERS (e.g. '24-35', 'all', 'none'). Default: all layers pinned in VRAM."""
    spec = (os.environ.get("EXL3_QMM_PIN_LAYERS", "all") or "all").strip().lower()
    if spec in ("all", "*"):
        return set(layers)
    if spec in ("none", "0", ""):
        return set()
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out
