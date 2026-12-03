"""MLX no-grad forward of the PREFIX layers 0..35 (spec: dsv41/block.py + attention.py ShortAttention + sparse.py
FrozenIndexer + engram.py Engram + moe.py, at docs/SPEC_PIN), layer-major over a group with PER-ROW GEMMs.

Layer kinds (config): ratio 0 at layers 0-1 (rope_theta regime, no compressed kv); ratio 2 at 2-19, ratio 1 at 20+;
kv sources {2, 8, 14, 20} (compressor -> shared_kv, index keys); index sources {2, 8, 14, 20, 24, 28, 32}
(indexer selection; layer 20 is the candidate source); Engram at {1, 14} (on the incoming streams, before the
attention HC). Layers 21-35 are delegated to the trainer core's block.Layer (pinned PROVISIONAL, per its owner);
layers 0-20 are implemented here from the spec, reusing the core's STABLE pieces (stq / stq_linear / hc / gate /
act_quant / sparse) and its LayerWeights + deterministic MoE forward (expert-sorted, per-row, no atomic collisions).

Dtype policy = the spec's: activations bf16 at op boundaries, fp32 inside ops, STQ GEMMs true fp32 (precise path on M5:
MLX_METAL_GPU_ARCH=applegpu_g16s), rope R0 tables (float64 host math rounded once to fp32) with ARBITRARY positions
(compressed keys use positions arange(C) * ratio).
"""
from __future__ import annotations

import math
import os

import mlx.core as mx
import numpy as np

from exl3_mlx import stq
from exl3_mlx.act_quant import quantize_activation
from exl3_mlx.hc import hc_post, hc_pre, rms_norm
from exl3_mlx.sparse import core_forward, indexer_query_weights
from exl3_mlx.block import STQ, Layer, LayerWeights, expert_slots, gate_weights, shared_expert  # pinned PROVISIONAL

from . import rope_r0

NEG_INF = float("-inf")
_ROPE = {}


def _table(config, compressed, n):
    key = (compressed, config["qk_rope_head_dim"])
    t = _ROPE.get(key)
    if t is None or t[0].shape[0] < n:
        m = 1 << max(14, int(n - 1).bit_length())
        c, s = rope_r0.cos_sin_table(config, m, compressed=compressed)
        t = _ROPE[key] = (mx.array(c), mx.array(s))
    return t


def rope_pos(x, positions: np.ndarray, config, *, compressed: bool, inverse: bool = False):
    """Spec attention.rope with arbitrary integer positions along axis 0: x [S, ..., D]; GPT-J interleaved pairs on
    the last qk_rope_head_dim dims in fp32, cast back to x.dtype."""
    d = config["qk_rope_head_dim"]
    positions = np.asarray(positions, dtype=np.int64)
    c_all, s_all = _table(config, compressed, int(positions.max()) + 1 if positions.size else 1)
    idx = mx.array(positions.astype(np.int32))
    c, s = mx.take(c_all, idx, axis=0), mx.take(s_all, idx, axis=0)
    if inverse:
        s = -s
    shape = (x.shape[0], *((1,) * (x.ndim - 2)), d // 2)
    c, s = c.reshape(shape), s.reshape(shape)
    tail = x[..., -d:].astype(mx.float32)
    a, b = tail[..., ::2], tail[..., 1::2]
    rot = mx.stack([a * c - b * s, a * s + b * c], axis=-1).reshape(tail.shape)
    return mx.concatenate([x[..., :-d], rot.astype(x.dtype)], axis=-1)


def causal_indices(length, entries, ratio):
    """Spec sparse.causal_indices for one row: [S, entries] int32, j visible to t iff j < (t+1)//ratio else -1."""
    j = np.arange(entries)[None, :]
    vis = (np.arange(length)[:, None] + 1) // ratio
    return mx.array(np.where(j < vis, j, -1).astype(np.int32))


def select_with_candidates(scores, visible, *, topk, candidate_blocks, block_size):
    """Spec sparse.select_index_scores for the CANDIDATE SOURCE (candidate_blocks > 0) on one query chunk:
    scores [Q, E] fp32, visible [Q] int -> (selected int32 [Q, min(topk,E)] ascending, -1 last; packed uint8 [Q, P]).
    Blocks: max over each block of 8 entries; the query's own last visible block forced to +inf; stable descending
    sort keeps the first `candidate_blocks` reachable blocks. The selection itself ranks the (unmasked) causal
    scores, as the spec does for the source."""
    from exl3_mlx.gate import stable_topk_desc
    q, entries = scores.shape
    ar = mx.arange(entries)[None]
    scores = mx.where(ar < visible[:, None], scores, NEG_INF)
    pad = (-entries) % block_size
    padded = mx.concatenate([scores, mx.full((q, pad), NEG_INF, dtype=scores.dtype)], axis=-1) if pad else scores
    blocks = padded.reshape(q, -1, block_size).max(axis=-1)
    nb = blocks.shape[-1]
    last = mx.where(visible > 0, (visible - 1) // block_size, -1)
    blocks = mx.where(mx.arange(nb)[None] == last[:, None], float("inf"), blocks)
    k = min(candidate_blocks, nb)
    chosen = stable_topk_desc(blocks, k).astype(mx.int32)
    reachable = mx.take_along_axis(blocks, chosen, axis=-1) > NEG_INF
    keep = np.zeros((q, nb), dtype=bool)
    ch, re = np.array(chosen), np.array(reachable)
    np.put_along_axis(keep, ch, re, axis=-1)
    padb = (-nb) % 8
    keepp = np.pad(keep, ((0, 0), (0, padb))).reshape(q, -1, 8).astype(np.uint8)
    packed = (keepp << np.arange(8, dtype=np.uint8)).sum(axis=-1).astype(np.uint8)
    kk = min(topk, entries)
    sel = stable_topk_desc(scores, kk).astype(mx.int32)
    valid = mx.take_along_axis(scores, sel, axis=-1) > NEG_INF
    sel = mx.sort(mx.where(valid, sel, entries), axis=-1)
    return mx.where(sel < entries, sel, -1).astype(mx.int32), mx.array(packed)


class PrefixWeights:
    """LayerWeights (trainer core) + the prefix-only tensors: compressor, indexer keys, Engram module weights.
    pack_dir must name trunk/bank files model-trunk-{L}.safetensors / model-layer-{L}.safetensors (unpadded L, as
    the core's loader expects): the builder's mlx view provides those aliases."""

    def __init__(self, pack_dir, layer, config, trunk_dec, expert_dec):
        self.base = LayerWeights(pack_dir, layer, config, trunk_dec, expert_dec)
        self.layer, self.config = layer, config
        tsh = f"{pack_dir}/model-trunk-{layer}.safetensors"
        self.tsh = tsh

        def lin(base):
            tr, su, sv = stq.read_stq_linear(tsh, f"layers.{layer}.{base}", 0)
            return STQ(stq.decode(mx.array(tr), trunk_dec), mx.array(su.astype(np.float32)),
                       mx.array(sv.astype(np.float32)))
        get = lambda n: stq.read_tensor(tsh, f"layers.{layer}.{n}")  # floats only (BF16 widened exactly)
        c = config
        self.ratio = c["compress_ratios"][layer]
        self.kv_source = layer in c["kv_source_layer_ids"]
        self.index_source = layer in c["index_source_layer_ids"]
        self.candidate_source = layer == c.get("candidate_source_layer_id", -1)
        if self.kv_source:
            self.comp_wkv = lin("attn.compressor.wkv")
            self.comp_wgate = lin("attn.compressor.wgate") if self.ratio > 1 else None
            self.comp_norm = get("attn.compressor.norm.weight")
            if self.index_source:
                self.idx_wk = lin("attn.indexer.wk")
                self.idx_k_norm = get("attn.indexer.k_norm.weight")
        self.engram = layer in c["engram_layer_ids"]
        if self.engram:
            self.eng_wkv = lin("engram.wkv")
            self.eng_q = get("engram.q_weight").astype(mx.float32)
            self.eng_k = get("engram.k_weight").astype(mx.float32)


def engram_forward(W: PrefixWeights, h, rows):
    """Spec engram.Engram.forward: h [S, 4, 5120] streams, rows [S, 24, 256] bf16 gathered Engram rows."""
    hs = h.astype(mx.float32)
    mult, dim = hs.shape[-2:]
    kv = W.eng_wkv(rows.reshape(rows.shape[0], -1)).astype(mx.float32)
    key, value = kv[..., : mult * dim].reshape(hs.shape), kv[..., mult * dim:]
    eps = 1e-20
    rstd = mx.rsqrt(mx.mean(hs * hs, axis=-1) + eps) * mx.rsqrt(mx.mean(key * key, axis=-1) + eps)
    dot = mx.sum(hs * W.eng_q * W.eng_k * key, axis=-1) * rstd / math.sqrt(dim)
    sign = mx.where(dot < 0, -1.0, 1.0)
    signed = sign * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6))
    return (hs + mx.sigmoid(signed)[..., None] * value[..., None, :]).astype(h.dtype)


def attention_row(W: PrefixWeights, h, pre_lag, st: dict):
    """One row's attention half for layers 0..20 (spec block_forward attention part + ShortAttention.forward).
    st: this row's state {shared_kv, index_keys, selected, candidates} (mutated). Returns (h_mid, attn_pre)."""
    B, c = W.base, W.config
    s = h.shape[0]
    pos = np.arange(s)
    comp = bool(W.ratio)
    attn_pre, post, comb = B.hc_attn(h)
    x = rms_norm(hc_pre(h, pre_lag), B.attn_norm, c["rms_norm_eps"])
    qr = rms_norm(B.wq_a(x), B.q_norm, c["rms_norm_eps"])
    q = rope_pos(B.wq_b(qr).reshape(s, c["num_attention_heads"], c["head_dim"]), pos, c, compressed=comp)
    window = quantize_activation(rope_pos(rms_norm(B.wkv(x), B.kv_norm, c["rms_norm_eps"]), pos, c,
                                          compressed=comp), "fp8")
    if W.kv_source:
        if W.ratio == 1:
            latent = W.comp_wkv(x)
        else:
            end = s - s % W.ratio
            x32 = x.astype(mx.float32)
            v = W.comp_wkv.f32(x32)[:end].reshape(end // W.ratio, W.ratio, c["head_dim"])
            g = W.comp_wgate.f32(x32)[:end].reshape(end // W.ratio, W.ratio, c["head_dim"])
            latent = mx.sum(v * mx.softmax(g, axis=1, precise=True), axis=1).astype(x.dtype)
        latent = rms_norm(latent, W.comp_norm, c["rms_norm_eps"])
        cpos = np.arange(latent.shape[0]) * W.ratio
        if W.index_source:
            keys = rms_norm(W.idx_wk(latent), W.idx_k_norm, c["rms_norm_eps"])
            st["index_keys"] = quantize_activation(rope_pos(keys, cpos, c, compressed=True), "fp4_e8m0")
        st["shared_kv"] = quantize_activation(rope_pos(latent, cpos, c, compressed=comp), "fp4")
    if W.ratio:
        if W.index_source:
            query, iw = indexer_query_weights(x, qr, B.iq_b, B.idx_w, c)
            st["selected"], st["candidates"] = indexer_select_any(W, query, iw, st["index_keys"], st["candidates"])
        elif st["selected"].shape[-1] == 0:
            C = st["shared_kv"].shape[0]
            if C > c["index_topk"]:
                raise ValueError("Long compressed attention requires an index-source selection")
            st["selected"] = causal_indices(s, C, W.ratio)
        kv_c, sel = st["shared_kv"], st["selected"]
    else:
        kv_c = mx.zeros((0, c["head_dim"]), dtype=x.dtype)
        sel = mx.zeros((s, 0), dtype=mx.int32)
    qc = int(os.environ.get("EXL3_QUERY_CHUNK", "16"))
    core = core_forward(q, window, kv_c, sel, B.sink, c["sliding_window"], qc)
    o = quantize_activation(rope_pos(core, pos, c, compressed=comp, inverse=True).reshape(s, c["o_groups"], -1),
                            "fp8")
    oa = mx.concatenate([B.wo_a[gi](o[:, gi]) for gi in range(c["o_groups"])], axis=-1)
    h_mid = hc_post(B.wo_b(oa), h, post, comb)
    mx.eval(h_mid, attn_pre, *[v for v in st.values() if v is not None])
    return h_mid, attn_pre


def indexer_select_any(W: PrefixWeights, query, weights, keys, candidates, query_chunk=None):
    """FrozenIndexer.select for an index SOURCE in layers 2..20 (spec sparse.py: fp32 einsum, ReLU, head-weight sum,
    visible = (t+1)//ratio; the candidate source (layer 20) also emits packed candidate blocks)."""
    if query_chunk is None:
        query_chunk = int(os.environ.get("EXL3_QUERY_CHUNK", "16"))
    from exl3_mlx.sparse import select_index_scores
    c = W.config
    heads, dim = c["index_n_heads"], c["index_head_dim"]
    s = query.shape[0]
    keys32 = keys.astype(mx.float32)
    sel, packs = [], []
    for start in range(0, s, query_chunk):
        end = min(start + query_chunk, s)
        score = mx.einsum("qhd,kd->qhk", query[start:end].astype(mx.float32), keys32)
        score = mx.maximum(score, 0.0) * dim ** -0.5
        score = (score * (weights[start:end, :, None] * heads ** -0.5)).sum(axis=1)
        visible = (mx.arange(start, end) + 1) // W.ratio
        if W.candidate_source:
            si, pk = select_with_candidates(score, visible, topk=c["index_topk"],
                                            candidate_blocks=c.get("candidate_topk_blocks", 0),
                                            block_size=c.get("candidate_block_size", 8))
            packs.append(pk)
        else:
            si = select_index_scores(score, visible, topk=c["index_topk"],
                                     block_size=c.get("candidate_block_size", 8),
                                     candidates=None if candidates is None or candidates.shape[-1] == 0
                                     else candidates[start:end])
        sel.append(si)
        mx.eval(sel[-1], *packs[-1:])
    return mx.concatenate(sel, axis=0), (mx.concatenate(packs, axis=0) if packs else candidates)


def prefix_layer_group(W: PrefixWeights, hs, pres, states, engram_rows=None):
    """One prefix layer (0..20) for a group, layer-major, per-row GEMMs. hs/pres/states: per-row lists (mutated
    state dicts). engram_rows: per-row [S, 24, 256] bf16 on Engram layers. Returns (hs_out, pres_out)."""
    B = W.base
    xfs, mids, idxs, wts = [], [], [], []
    for r in range(len(hs)):
        h = hs[r]
        if W.engram:
            h = engram_forward(W, h, engram_rows[r])
        h_mid, attn_pre = attention_row(W, h, pres[r], states[r])
        ffn_pre, post2, comb2 = B.hc_ffn(h_mid)
        xf = rms_norm(hc_pre(h_mid, attn_pre), B.ffn_norm, W.config["rms_norm_eps"])
        idx = B.gate.select(B.gate.scores(xf))
        w = gate_weights(B, xf, idx)
        mx.eval(xf, ffn_pre, post2, comb2, idx, w)
        xfs.append(xf); mids.append((h_mid, post2, comb2, ffn_pre)); idxs.append(idx); wts.append(w)
    layer = Layer(B, scale=0.0)
    slots = None if layer._qmm_bank() is not None else [expert_slots(np.array(i), layer.n_exp) for i in idxs]
    routed = layer._moe_forward(slots, xfs, wts, idxs=idxs)
    outs = []
    for r in range(len(hs)):
        h_mid, post2, comb2, _ = mids[r]
        moe_out = (routed[r] + shared_expert(B, xfs[r]).astype(mx.float32)).astype(xfs[r].dtype)
        outs.append(hc_post(moe_out, h_mid, post2, comb2))
        mx.eval(outs[-1])
    return outs, [m[3] for m in mids], idxs
