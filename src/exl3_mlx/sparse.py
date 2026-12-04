"""Sparse latent attention core and the frozen indexer's selection, ported from the spec (dsv41/sparse.py at
docs/SPEC_PIN). Shapes here drop the batch axis (one row at a time, as the spec trains).

Core (per query tile, _tile): each query attends to the causal sliding window (the last min(window, S) positions up
to itself; pads read ZERO rows) plus the selected compressed rows (-1 = pad); keys = values = the latent; scores
q.k / sqrt(D) in fp32; the per-head sink logit joins the softmax denominator only; out in q.dtype.
Backward (sparse_attention_backward): recompute each tile; dq tile cast to q.dtype; window / compressed key gradients
accumulate in fp32 over tiles (both K and V uses) and are cast ONCE at the end.

Indexer selection (select_index_scores, consumer layers): causal mask, restrict to the packed candidate blocks, top-k
with the low-position tie policy (stable argsort), invalid slots last, output SORTED ASCENDING with -1 padding.
"""
from __future__ import annotations

import math
import os

import mlx.core as mx
import numpy as np


def _query_chunk_default(query_chunk: int | None) -> int:
    if query_chunk is None:
        raw = os.environ.get("EXL3_QUERY_CHUNK")
        val = int(raw) if (raw is not None and raw.strip()) else 16
    else:
        val = int(query_chunk)
    if val < 1:
        raise ValueError(f"EXL3_QUERY_CHUNK must be >= 1, got {val}")
    return val

from .act_quant import quantize_activation
from .gate import stable_topk_desc
from .rope import rope

NEG_INF = float("-inf")


def _gather(values, idx):
    """values [L, D], idx [Q, K] (negative = pad) -> [Q, K, D]; pads read 0 (not row 0)."""
    g = mx.take(values, mx.maximum(idx, 0), axis=0)
    return mx.where((idx >= 0)[..., None], g, mx.zeros((), dtype=values.dtype))


def window_indices(start, count, length, window_size):
    pos = mx.arange(start, start + count)
    width = min(window_size, length)
    wi = mx.maximum(pos[:, None] - width + 1, 0) + mx.arange(width)[None, :]
    return mx.where(wi <= pos[:, None], wi, -1)


def _tile(q, window, compressed, selected, sink, start, window_size):
    """q [Qc, H, D] (any dtype). Returns (out fp32, probs, sink_prob, keys fp32, wi, valid)."""
    count, _, dim = q.shape
    wi = window_indices(start, count, window.shape[0], window_size)
    keys, valid = _gather(window, wi), wi >= 0
    if selected.shape[-1]:
        keys = mx.concatenate([keys, _gather(compressed, selected)], axis=1)
        valid = mx.concatenate([valid, selected >= 0], axis=-1)
    keys, qa = keys.astype(mx.float32), q.astype(mx.float32)
    scores = (qa @ keys.transpose(0, 2, 1)) / math.sqrt(dim)  # [Qc, H, K]
    scores = mx.where(valid[:, None, :], scores, NEG_INF)
    extra = mx.broadcast_to(sink.astype(mx.float32)[None, :, None], (*scores.shape[:-1], 1))
    all_probs = mx.softmax(mx.concatenate([scores, extra], axis=-1), axis=-1)
    probs = all_probs[..., :-1]
    out = probs @ keys  # [Qc, H, D]
    return out, probs, all_probs[..., -1], keys, wi, valid


def core_forward(q, window, compressed, selected, sink, window_size, query_chunk=None):
    query_chunk = _query_chunk_default(query_chunk)
    outs = []
    for start in range(0, q.shape[0], query_chunk):
        end = min(start + query_chunk, q.shape[0])
        out = _tile(q[start:end], window, compressed, selected[start:end], sink, start, window_size)[0]
        outs.append(out.astype(q.dtype))
        mx.eval(outs[-1])
    return mx.concatenate(outs, axis=0)


def _scatter_add(acc, idx, values):
    """acc [L, D] fp32 += values [Q, K, D] at idx [Q, K]; negative idx contribute nothing. Colliding indices make the
    GPU's float atomics order-dependent (run-to-run nondeterministic): kept only as the reference for the tests."""
    v = mx.where((idx >= 0)[..., None], values, 0.0)
    return acc.at[mx.maximum(idx, 0).reshape(-1)].add(v.reshape(-1, v.shape[-1]))


def _window_local(dk_w, start, width, span):
    """One query tile's window-key gradient as a dense band (P1.6: no atomics). dk_w [count, width, D] fp32 for queries
    start..start+count-1. Query q reads positions max(q-width+1, 0)..q; in 'virtual' coordinates (column j' <-> position
    q-width+1+j', columns of negative positions zero) every query's band starts at q-width+1, so local row r <-> position
    start-width+1+r is sum_i virt[i, r-i]. Returns [span, D] (span >= count+width-1, zero-padded), summed over the
    tile's queries in a fixed order."""
    count = dk_w.shape[0]
    q = mx.arange(start, start + count)
    shift = mx.maximum(width - 1 - q, 0)[:, None]  # leading virtual columns (positions < 0)
    jv = mx.arange(width)[None, :] - shift
    virt = mx.where((jv >= 0)[..., None], mx.take_along_axis(dk_w, mx.maximum(jv, 0)[..., None], axis=1), 0.0)
    jj = mx.arange(span)[None, :] - mx.arange(count)[:, None]  # [count, span]: column of query i landing on row r
    ok = (jj >= 0) & (jj < width)
    band = mx.take_along_axis(virt, mx.clip(jj, 0, width - 1)[..., None], axis=1)
    return mx.where(ok[..., None], band, 0.0).sum(axis=0)


def _overlap_add(locals_, query_chunk, width, length):
    """Tile t's band covers padded rows g = t*Qc .. t*Qc+span-1 (g = position + width - 1). Sum the overlapping bands
    block by block in a fixed order (gather + reduction over a fixed axis) and return rows for positions 0..length-1."""
    t_n, span, dim = len(locals_), locals_[0].shape[0], locals_[0].shape[1]
    m_n = span // query_chunk
    stack = mx.stack(locals_).reshape(t_n, m_n, query_chunk, dim)
    zeros = mx.zeros((m_n - 1, m_n, query_chunk, dim), dtype=stack.dtype)
    padded = mx.concatenate([zeros, stack, zeros], axis=0).reshape(-1, query_chunk, dim)
    nb = t_n + m_n - 1
    b, m = mx.arange(nb)[:, None], mx.arange(m_n)[None, :]
    flat = ((b - m + m_n - 1) * m_n + m).reshape(-1)
    blocks = mx.take(padded, flat, axis=0).reshape(nb, m_n, query_chunk, dim).sum(axis=1)
    return blocks.reshape(nb * query_chunk, dim)[width - 1:width - 1 + length]


def _compressed_grad(ds, p, qt, dy, sel, n_rows, scale):
    """d compressed [n_rows, D] fp32 for one tile: the selected columns of ds / p (both K and V uses), placed at their
    compressed row (each query's selected rows are distinct; pads go to a dropped dummy column) and contracted over
    (query, head) by one matmul - no scatter-add, so the sum order is fixed (deterministic on the GPU)."""
    qc, heads, ks = ds.shape
    col = mx.broadcast_to(mx.where(sel >= 0, sel, n_rows)[:, None, :], (qc, heads, ks))
    dense = []
    for v in (ds, p):
        d = mx.put_along_axis(mx.zeros((qc, heads, n_rows + 1), dtype=mx.float32), col, v, axis=-1)
        dense.append(d[..., :n_rows].reshape(qc * heads, n_rows))
    dim = qt.shape[-1]
    return (dense[0].T @ qt.reshape(qc * heads, dim)) * scale + dense[1].T @ dy.reshape(qc * heads, dim)


def core_backward(cot, q, window, compressed, selected, sink, window_size, query_chunk=None, need_window=True,
                  deterministic=True, need_compressed=False):
    """Manual VJP (the spec's sparse_attention_backward). Returns (dq [q.dtype], dwindow [window.dtype] or None), plus
    d compressed [C, D] fp32 (NOT cast: the caller sums it over consumer layers and casts once) when need_compressed.
    deterministic (P1.6): window-key gradients as per-tile dense bands + a fixed-order overlap-add (no float atomics);
    False keeps the spec-shaped scatter-add (GPU atomics, order-dependent) for comparison."""
    query_chunk = _query_chunk_default(query_chunk)
    length = window.shape[0]
    width = min(window_size, length)
    span = -(-(query_chunk + width - 1) // query_chunk) * query_chunk
    raw_grad = mx.zeros(window.shape, dtype=mx.float32) if need_window and not deterministic else None
    dcomp = mx.zeros((compressed.shape[0], compressed.shape[-1]), dtype=mx.float32) if need_compressed else None
    bands = []
    dq_parts = []
    scale = 1.0 / math.sqrt(q.shape[-1])
    for start in range(0, q.shape[0], query_chunk):
        end = min(start + query_chunk, q.shape[0])
        qt = q[start:end].astype(mx.float32)
        dy = cot[start:end].astype(mx.float32)
        _, p, _, keys, wi, _ = _tile(qt, window, compressed, selected[start:end], sink, start, window_size)
        dp = dy @ keys.transpose(0, 2, 1)  # [Qc, H, K]
        expectation = (p * dp).sum(axis=-1, keepdims=True)
        ds = p * (dp - expectation)
        dq_parts.append(((ds @ keys) * scale).astype(q.dtype))
        live = [dq_parts[-1]]
        if need_compressed and selected.shape[-1]:
            w = wi.shape[-1]  # keys = the window's gathered columns, then the selected compressed rows
            dcomp = dcomp + _compressed_grad(ds[..., w:], p[..., w:], qt, dy, selected[start:end],
                                             compressed.shape[0], scale)
            live.append(dcomp)
        if need_window:
            dk = (ds.transpose(0, 2, 1) @ qt) * scale + p.transpose(0, 2, 1) @ dy  # [Qc, K, D]
            if deterministic:
                bands.append(_window_local(dk[:, :width], start, width, span))
                live.append(bands[-1])
            else:
                raw_grad = _scatter_add(raw_grad, wi, dk[:, :wi.shape[-1]])
                live.append(raw_grad)
        mx.eval(*live)
    dq = mx.concatenate(dq_parts, axis=0)
    if not need_window:
        return (dq, None, dcomp) if need_compressed else (dq, None)
    if deterministic:
        raw_grad = _overlap_add(bands, query_chunk, width, length)
    dwin = raw_grad.astype(window.dtype)
    return (dq, dwin, dcomp) if need_compressed else (dq, dwin)


# ---------- indexer selection (consumer layers: candidates restrict the scores) ----------
def candidate_mask(packed, entries, block_size):
    """uint8 [Q, P] -> bool [Q, entries] (block i = bit i%8 of byte i//8, LSB first)."""
    nblocks = (entries + block_size - 1) // block_size
    blocks = mx.arange(nblocks)
    byte = mx.take(packed.astype(mx.int32), blocks // 8, axis=-1)
    keep = ((byte >> (blocks % 8)) & 1) != 0
    return mx.repeat(keep, block_size, axis=-1)[..., :entries]


def select_index_scores(scores, visible, *, topk, block_size=8, candidates=None):
    """scores [Q, E] fp32, visible [Q] -> int32 [Q, min(topk, E)] sorted ascending, -1 padding last."""
    entries = scores.shape[-1]
    scores = mx.where(mx.arange(entries)[None] < visible[:, None], scores, NEG_INF)
    if candidates is not None and candidates.shape[-1]:
        scores = mx.where(candidate_mask(candidates, entries, block_size), scores, NEG_INF)
    k = min(topk, entries)
    chosen = stable_topk_desc(scores, k).astype(mx.int32)  # argsort returns uint32; -1 padding needs int
    valid = mx.take_along_axis(scores, chosen, axis=-1) > NEG_INF
    chosen = mx.sort(mx.where(valid, chosen, entries), axis=-1)
    return mx.where(chosen < entries, chosen, -1).astype(mx.int32)


def indexer_query_weights(x, qr, iq_b_linear, weights_proj, config, start=0):
    """fp4_e8m0 roped index queries [S, H, Dh] (dtype of the wq_b output) and fp32 head weights [S, H].
    weights_proj is a bf16 dense frozen matmul whose output is rounded to x.dtype BEFORE widening (the spec's
    MXFP8Linear-unquantized `x @ W^T` returning x.dtype, then .to(float32))."""
    heads, dim = config["index_n_heads"], config["index_head_dim"]
    s = x.shape[0]
    query = iq_b_linear(mx.stop_gradient(qr)).reshape(s, heads, dim)
    query = rope(query, config, start=start, compressed=True)
    query = quantize_activation(query, "fp4_e8m0")
    w = (mx.stop_gradient(x).astype(mx.float32) @ weights_proj.astype(mx.float32).T).astype(x.dtype).astype(mx.float32)
    return query, w


def indexer_select(query, weights, keys, candidates, config, layer_id, query_chunk=None, return_scores=False):
    query_chunk = _query_chunk_default(query_chunk)
    """The discrete half (FrozenIndexer.select) for a CONSUMER layer (candidates given). Returns selected [S, K]
    (and, with return_scores, the raw fp32 index scores [S, C] before the causal/candidate masks: tie diagnostics)."""
    heads, dim = config["index_n_heads"], config["index_head_dim"]
    s = query.shape[0]
    keys32 = mx.stop_gradient(keys).astype(mx.float32)
    out, raw = [], []
    ratio = config["compress_ratios"][layer_id]
    for start in range(0, s, query_chunk):
        end = min(start + query_chunk, s)
        score = query[start:end].astype(mx.float32).reshape(-1, dim) @ keys32.T  # [(Qc*H), C]
        score = mx.maximum(score.reshape(end - start, heads, -1), 0.0) * dim ** -0.5
        score = (score * (weights[start:end, :, None] * heads ** -0.5)).sum(axis=1)  # [Qc, C]
        if return_scores:
            raw.append(score)
        visible = (mx.arange(start, end) + 1) // ratio
        out.append(select_index_scores(score, visible, topk=config["index_topk"],
                                       block_size=config.get("candidate_block_size", 8),
                                       candidates=candidates[start:end]))
        mx.eval(out[-1], *raw[-1:])
    sel = mx.concatenate(out, axis=0)
    return (sel, mx.concatenate(raw, axis=0)) if return_scores else sel


def sort_selected(sel):
    """Rows sorted ascending with -1 padding last (for integer comparison with the spec)."""
    s = np.asarray(sel).astype(np.int64)
    big = np.iinfo(np.int64).max
    t = np.sort(np.where(s < 0, big, s), axis=-1)
    return np.where(t == big, -1, t)
