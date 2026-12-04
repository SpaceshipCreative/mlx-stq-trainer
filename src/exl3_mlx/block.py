"""A trained DeepSeek-V4.1 decoder layer (consumer layers 21-39: ratio 1, no compressor, no engram), ported from the
spec (dsv41/block.py, attention.py, moe.py, sparse.py, hc.py at docs/SPEC_PIN), with the memory-bounded manual
backward (token-chunked segment VJPs, explicit evals; Finding C) and the spec's rounding placements.

Dtype policy (D13): activations bf16 at the spec's op boundaries, fp32 inside ops; STQ GEMMs true fp32 (D14).
LoRA (spec layout): lora_a [in, r], lora_b [r, out], y = (base_f32 + scale * (x @ a) @ b).astype(x.dtype).

Forward per row:   A1: hc_attn(h) -> (attn_pre, post, comb); x = rms_norm(hc_pre(h, pre_lag)); qr = rms_norm(LoRA(wq_a)(x));
                       q = rope(wq_b(qr)); window = fp8(rope(rms_norm(wkv(x))))     [indexer on L36 from (x, qr), taped]
                   core: sparse latent attention (window + selected shared_kv rows + sink)
                   A2: o = fp8(rope^-1(core)) -> grouped wo_a -> LoRA(wo_b) -> h_mid = hc_post(value, h, post, comb)
                   F1: hc_ffn(h_mid) -> (ffn_pre, post2, comb2); xf = rms_norm(hc_pre(h_mid, attn_pre))
                   MoE: routed (taped top-6, weights = gate.combine) + shared; moe_out = (routed_f32 + shared) -> bf16
                   F2: h_out = hc_post(moe_out, h_mid, post2, comb2); ffn_pre is the next layer's pre_lag.
Stored for the backward (spec TapedMoE): the bf16 moe_out, the taped route indices, the L36 selection.
Backward (spec rounding): MoE dx = (sum routed dx + shared dx + gate-path dx) in fp32, rounded ONCE to bf16 (moe.py
_backward); sparse-core window grads accumulate in fp32 and round once (sparse.py); bf16 tensors used twice get their
gradients summed in bf16 (torch autograd), e.g. h and h_mid.
"""
from __future__ import annotations

import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

from . import stq
from .act_quant import quantize_activation
from .gate import DeepSeekGate
from .hc import HyperConnection, hc_post, hc_pre, rms_norm
from .rope import rope
from .sparse import core_backward, core_forward, indexer_query_weights, indexer_select
from .stq_linear import stq_base

STATS = {"evals": 0, "t_decode": 0.0, "t_read": 0.0, "bytes_read": 0, "route_flips_recompute": 0}
PROF = {}  # wall seconds per segment (each ends at an ev() sync); see _tick

# ---------- fast-path flags (ported from b20-fast 5558c34; kforge B20_FASTPATH). Every default is OFF = the original
# code path, op for op. Each item below was byte-identical to OFF on the M5 GPU (B20 config, 4 real rows); the repair
# pilot config is re-checked by tools/rt_fastpath_check.py (driver tools/rt_fastpath_driver.sh).
#   prefetch N        read the next N experts' packed banks (numpy, disk/page cache) in a background thread while the GPU
#                     works; the same bytes reach the same decode (only the CPU read overlaps).
#   lazy_decode       no per-expert eval after the decode: the decode joins the routed GEMMs' graph (fewer syncs).
#   expert_f32        decode each expert to fp32 ONCE per pass (fp16 -> fp32 is exact) instead of casting the fp16 M to
#                     fp32 inside every per-row GEMM call (stq_base's astype is then a no-op).
#   expert_cache_gb   LRU of decoded expert banks (keyed by layer file + expert, bounded in GB): a bank decoded in one
#                     pass (forward / backward / next sub-batch) is reused, not re-read and re-decoded.
#   compile           mx.compile(shapeless) of the swiglu activation core (clamp, silu, product, route weight).
# NOT ported (b20-fast only): group_rows (routes differed on the GPU), the fp16/bf16 GEMM precision variant (not exact),
# the GEMM probe instrumentation.
FAST_DEFAULTS = {"prefetch": 0, "lazy_decode": False, "expert_f32": False, "expert_cache_gb": 0.0, "compile": False}
FAST = dict(FAST_DEFAULTS)
_ECACHE = OrderedDict()  # (banks_path, expert, f32) -> [STQ x3]
_ECACHE_BYTES = [0]
# Optional L2 host-RAM cache of decoded fp16 expert weights (enabled only when EXL3_HOST_CACHE_GB > 0).
# On large-RAM CUDA hosts (e.g. H200 with 141 GB VRAM + 2 TB RAM), all 16 layers of decoded experts (~435 GB)
# exceed VRAM but fit in host RAM, avoiding repeated STQ decoding (~6.7x faster layer reload, bit-exact).
_HOST_ECACHE = {}  # (banks_path, expert) -> [(m_fp16_np, suh_fp32_np, svh_fp32_np) x3]
_HOST_ECACHE_BYTES = [0]
_POOL = []


def _cgroup_limit_bytes() -> int | None:
    """Return container memory limit in bytes on Linux cgroups v2/v1, or None if unlimited/unavailable."""
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = open(p).read().strip()
        except OSError:
            continue
        if raw and raw != "max":
            val = int(raw)
            if 0 < val < (1 << 60):  # ignore sentinel "unlimited" values (~2^63)
                return val
    return None


def _host_budget_gb() -> float:
    req = max(0.0, float(os.environ.get("EXL3_HOST_CACHE_GB", "0") or 0.0))
    if req <= 0.0:
        return 0.0
    lim = _cgroup_limit_bytes()
    if lim is not None:
        # Leave 48 GB headroom inside container cgroup for Python, MLX, entries, and page cache.
        safe = max(0.0, (lim / 1e9) - 48.0)
        return min(req, safe)
    return req


def set_fast(**kw):
    """Set fast-path flags (unknown names refused); clears the expert cache. set_fast() restores every default."""
    bad = set(kw) - set(FAST_DEFAULTS)
    if bad:
        raise ValueError(f"unknown fast flags {sorted(bad)}")
    new = dict(FAST_DEFAULTS, **kw)
    if int(new["prefetch"]) < 0 or float(new["expert_cache_gb"]) < 0:
        raise ValueError("prefetch / expert_cache_gb must be >= 0")
    FAST.clear()
    FAST.update(new)
    clear_expert_cache()
    return dict(FAST)


def clear_expert_cache():
    _ECACHE.clear()
    _ECACHE_BYTES[0] = 0
    _HOST_ECACHE.clear()
    _HOST_ECACHE_BYTES[0] = 0


# ---------- LoRA rounding mode (--lora-round). Default "trainer" = the original formula, op for op. ----------
#   trainer  y = (base_f32(x) + scale * z).astype(x.dtype)                       one rounding (spec LoRALinear)
#   sushi    y = base_f32(x).astype(x.dtype) + (scale * z).astype(x.dtype)       what sushi serves (dsv41_model.zig
#            loraAdd / loraAddZ: base = the projection rounded to x's dtype, d = astype(z * scale, x.dtype), base + d
#            in x's dtype, i.e. bf16(f32(bf16 base) + f32(bf16 d)) for bf16 x), with z = (f32(x) @ a) @ b in fp32.
#            astype is the identity in the backward (its VJP casts the cotangent back), so the gradient formula is the
#            trainer's; only the forward values (and through them the cotangents) change.
LORA_ROUNDS = ("trainer", "sushi")
LORA_ROUND = ["trainer"]


def set_lora_round(mode="trainer"):
    """Select the LoRA rounding mode for every LoRA site (lora_apply). set_lora_round() restores the default."""
    if mode not in LORA_ROUNDS:
        raise ValueError(f"lora round {mode!r} not in {LORA_ROUNDS}")
    LORA_ROUND[0] = mode
    return mode


def _tick(key, t0):
    t = time.perf_counter()
    PROF[key] = PROF.get(key, 0.0) + (t - t0)
    return t


def ev(*xs):
    STATS["evals"] += 1
    mx.eval(*xs)


class STQ:
    """A decoded frozen STQ linear (M fp16 resident, suh/svh fp32): y = had(had(x*suh) @ M) * svh, fp32 inside."""

    def __init__(self, m, suh, svh):
        self.m, self.suh, self.svh = m, suh, svh

    def __call__(self, x):
        """Spec STQLinear: fp32 inside, rounded to x.dtype."""
        return stq_base(x, self.m, self.suh, self.svh).astype(x.dtype)

    def f32(self, x):
        return stq_base(x.astype(mx.float32), self.m, self.suh, self.svh)


def lora_apply(base: STQ, x, a, b, scale):
    """Every LoRA site of the trainer goes through here (block.site, the grouped wo_a, stqtrain's comp_wkv hook and
    comp_tail). The rounding follows LORA_ROUND (see set_lora_round)."""
    z = (x.astype(mx.float32) @ a) @ b
    if LORA_ROUND[0] == "sushi":
        return base.f32(x).astype(x.dtype) + (scale * z).astype(x.dtype)
    return (base.f32(x) + scale * z).astype(x.dtype)


# ---------- LoRA sites (spec dsv41.wide / adapter.py targets) ----------
# Per-layer LoRA is a dict {site: (a, b)}: wq_a, wq_b, wkv, wo_b (a [in, r], b [r, out]); wo_a stacked over the 8 groups
# (a [8, 4096, r], b [8, r, 1024]); w1 / w3 / w2 = the shared expert (adapter targets shexp_w1/w3/w2). wq_a and wo_b are
# always present (sushi wide1 contract). Every site is the spec LoRALinear: fp32 base + scale * z, rounded once.
A1_SITES, A2_SITES, SH_SITES = ("wq_a", "wq_b", "wkv"), ("wo_a", "wo_b"), ("w1", "w3", "w2")
SITES = A1_SITES + A2_SITES + SH_SITES
LEGACY = ("wq_a", "wo_b")
XEXP = "xexp"  # per-expert LoRA on a listed subset of routed experts: {expert id: {"w1"|"w3"|"w2": (a, b)}}
XPROJ = ("w1", "w3", "w2")


def as_lora(lora):
    """Accept the legacy (aq, bq, ao, bo) tuple or a site dict; return (dict, legacy?). A site dict holds wq_a + wo_b
    (the sushi wide1 contract) plus any of SITES, OR is an xexp-only / MLP-only training tree (DESIGN_CAPACITY_RUN_v2
    1.4: c1 adapts only routed experts); sites outside SITES + {xexp} are refused."""
    if isinstance(lora, dict):
        if set(lora) - set(SITES) - {XEXP}:
            raise ValueError(f"LoRA sites must be within {SITES} + ({XEXP},): {sorted(lora)}")
        if not {"wq_a", "wo_b"} <= set(lora) and set(lora) & set(A1_SITES + A2_SITES):
            raise ValueError(f"an attention-adapted LoRA must include wq_a and wo_b: {sorted(lora)}")
        return lora, False
    aq, bq, ao, bo = lora
    return {"wq_a": (aq, bq), "wo_b": (ao, bo)}, True


def flat(lora, sites):
    out = []
    for k in sites:
        if k in lora:
            out.extend(lora[k])
    return out


def unflat(vals, lora, sites):
    d, i = {}, 0
    for k in sites:
        if k in lora:
            d[k] = (vals[i], vals[i + 1])
            i += 2
    return d


def site(base, x, lora, name, scale):
    """base(x) rounded to x.dtype, or the LoRA site when `name` is adapted."""
    if name in lora:
        a, b = lora[name]
        return lora_apply(base, x, a, b, scale)
    return base(x)


class LayerWeights:
    def __init__(self, pack_dir, layer, config, trunk_dec, expert_dec):
        tsh = f"{pack_dir}/model-trunk-{layer}.safetensors"
        self.layer, self.config = layer, config

        def lin(base, bank=0):
            tr, su, sv = stq.read_stq_linear(tsh, f"layers.{layer}.{base}", bank)
            return STQ(stq.decode(mx.array(tr), trunk_dec), mx.array(su.astype(np.float32)),
                       mx.array(sv.astype(np.float32)))
        get = lambda n: stq.read_tensor(tsh, f"layers.{layer}.{n}")
        self.wq_a, self.wq_b, self.wkv, self.wo_b = (lin(f"attn.{n}") for n in ("wq_a", "wq_b", "wkv", "wo_b"))
        self.wo_a = [lin("attn.wo_a", g) for g in range(config["o_groups"])]
        self.w1, self.w3, self.w2 = (lin(f"ffn.shared_experts.{w}") for w in ("w1", "w3", "w2"))
        self.index_source = layer in config["index_source_layer_ids"]
        if self.index_source:
            self.iq_b = lin("attn.indexer.wq_b")
            self.idx_w = get("attn.indexer.weights_proj.weight").astype(mx.bfloat16)
        self.gate = DeepSeekGate(get("ffn.gate.weight").astype(mx.bfloat16), get("ffn.gate.bias"),
                                 top_k=config["num_experts_per_tok"], route_scale=config["routed_scaling_factor"])
        self.q_norm, self.kv_norm = get("attn.q_norm.weight"), get("attn.kv_norm.weight")
        self.attn_norm, self.ffn_norm, self.sink = get("attn_norm.weight"), get("ffn_norm.weight"), get("attn.attn_sink")
        self.hc_attn = HyperConnection(get("hc_attn_fn"), get("hc_attn_scale"), get("hc_attn_base"),
                                       hc_mult=config["hc_mult"], sinkhorn_iters=config["hc_sinkhorn_iters"],
                                       eps=config["hc_eps"])
        self.hc_ffn = HyperConnection(get("hc_ffn_fn"), get("hc_ffn_scale"), get("hc_ffn_base"),
                                      hc_mult=config["hc_mult"], sinkhorn_iters=config["hc_sinkhorn_iters"],
                                      eps=config["hc_eps"])
        self.banks_path = f"{pack_dir}/model-layer-{layer}.safetensors"
        self.group_sizes = stq.layer_group_sizes(self.banks_path, layer)
        self.expert_dec = expert_dec
        self.limit = float(config["swiglu_limit"])
        ev(*[a for t in (self.wq_a, self.wq_b, self.wkv, self.wo_b, self.w1, self.w3, self.w2, *self.wo_a)
             for a in (t.m,)])

    def expert(self, e):
        return self.decode_raw(self.read_raw(e))  # w1 (gate), w3 (up), w2 (down)

    def read_raw(self, e):
        """The packed banks of expert e (numpy; the disk / page-cache read). Thread-safe (the prefetch thread)."""
        g, b = stq.expert_bank(self.group_sizes, e)
        t0 = time.perf_counter()
        raw = [stq.read_stq_linear(self.banks_path, f"model.layers.{self.layer}.mlp.switch_mlp.{p}.g{g}", b)
               for p in ("gate_proj", "up_proj", "down_proj")]
        STATS["t_read"] += time.perf_counter() - t0
        STATS["bytes_read"] += sum(t.nbytes + s.nbytes + v.nbytes for t, s, v in raw)
        return raw

    def decode_raw(self, raw):
        t0 = time.perf_counter()
        ms = [STQ(stq.decode(mx.array(t), self.expert_dec), mx.array(s.astype(np.float32)),
                  mx.array(v.astype(np.float32))) for t, s, v in raw]
        if FAST["expert_f32"]:  # exact widening, once per pass (stq_base's astype(float32) is then a no-op)
            for m in ms:
                m.m = m.m.astype(mx.float32)
        if not FAST["lazy_decode"]:
            ev(*[m.m for m in ms])
        STATS["t_decode"] += time.perf_counter() - t0
        return ms


_ACT = {}


def _act_compiled(limit, has_w):
    """--compile: the swiglu activation core of swiglu_expert, op for op, as one mx.compile(shapeless) function."""
    key = (limit, has_w)
    if key not in _ACT:
        def act(gate, up, *w):
            if limit > 0:
                gate = mx.where(gate < limit, gate, limit)
                up = mx.clip(up, -limit, limit)
            hidden = (gate * mx.sigmoid(gate)) * up
            if w:
                hidden = hidden * w[0]
            return hidden
        _ACT[key] = mx.compile(act, shapeless=True)
    return _ACT[key]


def swiglu_expert(x, w, ms, limit, lora=None, scale=0.0):
    """Spec DeepSeekExpert: gate/up outputs in x.dtype then fp32; where(<) clamp; hidden*w; cast; w2. lora (shared expert
    only, spec dsv41.wide): {w1, w3, w2: (a, b)} LoRALinear on each projection (w1/w3 before the clamp)."""
    lora = lora or {}
    gate = site(ms[0], x, lora, "w1", scale).astype(mx.float32)
    up = site(ms[1], x, lora, "w3", scale).astype(mx.float32)
    if FAST["compile"]:
        hidden = _act_compiled(float(limit), w is not None)(gate, up, *(() if w is None else (w,)))
        return site(ms[2], hidden.astype(x.dtype), lora, "w2", scale)
    if limit > 0:
        gate = mx.where(gate < limit, gate, limit)
        up = mx.clip(up, -limit, limit)
    hidden = (gate * mx.sigmoid(gate)) * up
    if w is not None:
        hidden = hidden * w
    return site(ms[2], hidden.astype(x.dtype), lora, "w2", scale)


# ---------- segments ----------
def A1(W, h, pre_lag, lora, scale, start=0):
    c = W.config
    s = h.shape[0]
    attn_pre, post, comb = W.hc_attn(h)
    x = rms_norm(hc_pre(h, pre_lag), W.attn_norm, c["rms_norm_eps"])
    qr = rms_norm(site(W.wq_a, x, lora, "wq_a", scale), W.q_norm, c["rms_norm_eps"])
    q = rope(site(W.wq_b, qr, lora, "wq_b", scale).reshape(s, c["num_attention_heads"], c["head_dim"]), c,
             start=start, compressed=True)
    window = quantize_activation(rope(rms_norm(site(W.wkv, x, lora, "wkv", scale), W.kv_norm, c["rms_norm_eps"]), c,
                                      start=start, compressed=True), "fp8")
    return q, window, attn_pre, post, comb, x, qr


def A2(W, core_out, h, post, comb, lora, scale, start=0):
    c = W.config
    s = core_out.shape[0]
    o = quantize_activation(rope(core_out, c, start=start, compressed=True, inverse=True).reshape(
        s, c["o_groups"], -1), "fp8")
    if "wo_a" in lora:
        A, B = lora["wo_a"]
        oa = mx.concatenate([lora_apply(W.wo_a[g], o[:, g], A[g], B[g], scale) for g in range(c["o_groups"])], axis=-1)
    else:
        oa = mx.concatenate([W.wo_a[g](o[:, g]) for g in range(c["o_groups"])], axis=-1)
    return hc_post(site(W.wo_b, oa, lora, "wo_b", scale), h, post, comb)


def F1(W, h_mid, attn_pre):
    ffn_pre, post2, comb2 = W.hc_ffn(h_mid)
    xf = rms_norm(hc_pre(h_mid, attn_pre), W.ffn_norm, W.config["rms_norm_eps"])
    return xf, ffn_pre, post2, comb2


def F2(moe_out, h_mid, post2, comb2):
    return hc_post(moe_out, h_mid, post2, comb2)


def shared_expert(W, xf, lora=None, scale=0.0):
    return swiglu_expert(xf, None, (W.w1, W.w3, W.w2), W.limit, lora, scale)


def gate_weights(W, xf, idx):
    return W.gate.combine(W.gate.scores(xf), idx)


def expert_slots(idx_np, n_exp):
    t, j = np.nonzero(idx_np >= 0)
    e = idx_np[t, j]
    order = np.lexsort((t, e))  # ascending expert, then token: the spec's route_plan order
    e, t, j = e[order], t[order], j[order]
    b = np.searchsorted(e, np.arange(n_exp + 1))
    return [(t[b[k]:b[k + 1]], j[b[k]:b[k + 1]]) for k in range(n_exp)]


def _env_chunk(name: str, default: int, explicit: int | None) -> int:
    val = default if explicit is None else explicit
    if explicit is None:
        raw = os.environ.get(name)
        if raw is not None and raw.strip():
            val = int(raw)
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {val}")
    return int(val)


# ---------- the layer ----------
class Layer:
    def __init__(self, W: LayerWeights, scale: float, query_chunk=None, token_chunk=None, expert_chunk=None,
                 deterministic=True, keep_ffn_side=True, keep_attn_side=False):
        qc = _env_chunk("EXL3_QUERY_CHUNK", 16, query_chunk)
        tc = _env_chunk("EXL3_TOKEN_CHUNK", 1024, token_chunk)
        ec = _env_chunk("EXL3_EXPERT_CHUNK", 8, expert_chunk)
        self.W, self.scale, self.qc, self.tc, self.ec = W, scale, qc, tc, ec
        self.deterministic = deterministic  # P1.6: atomics-free sparse-core window grads
        # keep the forward's (attn_pre, h_mid, xf, post2, comb2) for the backward instead of recomputing A1/core/A2/F1
        # (~160 MB per layer per 3k-token row; values identical: the kernels are deterministic). False = low-mem.
        self.keep_ffn_side = keep_ffn_side
        # also keep (q, window, post, comb, core_out): skips the backward's second A1 + core recompute (~400 MB per layer
        # per 3k-token row; off by default for memory)
        self.keep_attn_side = keep_attn_side
        self.n_exp = W.config["n_routed_experts"]

    def _attention_core(self, q, window, state, r, selected=None):
        shared_kv = state["shared_kv"][r]
        selected = state["selected"][r] if selected is None else selected
        return core_forward(q, window, shared_kv, selected, self.W.sink, self.W.config["sliding_window"], self.qc)

    def forward(self, hs, pres, lora, state, select=True, taped_idx=None):
        """pass 1 over the step's rows (layer-major). state: per-row shared_kv, index_keys, candidates, selected
        (selected is (re)computed here on an index source unless select=False). taped_idx: per-row route indices to
        replay instead of re-selecting (the spec's TapedMoE replay; route weights are still recomputed for them).
        Returns (h_outs, ffn_pres, store)."""
        W, n = self.W, len(hs)
        lora, _ = as_lora(lora)
        xfs, mids, idxs, wts, sels, attn_keep = [], [], [], [], [], []
        for r in range(n):
            t0 = time.perf_counter()
            q, window, attn_pre, post, comb, x, qr = A1(W, hs[r], pres[r], lora, self.scale)
            ev(q, window)
            t0 = _tick("fwd_A1", t0)
            if W.index_source and select:
                query, iw = indexer_query_weights(x, qr, W.iq_b, W.idx_w, W.config)
                state["selected"][r] = indexer_select(query, iw, state["index_keys"][r], state["candidates"][r],
                                                      W.config, W.layer)
            t0 = _tick("fwd_indexer", t0)
            sels.append(state["selected"][r])  # THIS layer's selection: a later index source overwrites the state's
            core_out = self._attention_core(q, window, state, r)
            t0 = _tick("fwd_core", t0)
            if self.keep_attn_side:
                attn_keep.append((q, window, post, comb, core_out))
            del q, window
            h_mid = A2(W, core_out, hs[r], post, comb, lora, self.scale)
            xf, ffn_pre, post2, comb2 = F1(W, h_mid, attn_pre)
            idx = W.gate.select(W.gate.scores(xf)) if taped_idx is None else taped_idx[r]
            w = gate_weights(W, xf, idx)
            ev(h_mid, xf, ffn_pre, post2, comb2, idx, w)
            t0 = _tick("fwd_A2_F1_gate", t0)
            xfs.append(xf); mids.append((h_mid, post2, comb2, ffn_pre, attn_pre)); idxs.append(idx); wts.append(w)
        qmm_bank = self._qmm_bank(lora.get(XEXP))
        slots = None if qmm_bank is not None else [expert_slots(np.array(i), self.n_exp) for i in idxs]
        t0 = time.perf_counter()
        routed = self._moe_forward(slots, xfs, wts, lora.get(XEXP), idxs=idxs)
        t0 = _tick("fwd_moe_routed", t0)
        outs, moe_outs = [], []
        for r in range(n):
            h_mid, post2, comb2 = mids[r][:3]
            moe_out = (routed[r] + shared_expert(W, xfs[r], lora, self.scale).astype(mx.float32)).astype(xfs[r].dtype)
            outs.append(F2(moe_out, h_mid, post2, comb2))
            ev(outs[-1], moe_out)
            moe_outs.append(moe_out)
            t0 = _tick("fwd_shared_F2", t0)
        store = {"moe_out": moe_outs, "idx": idxs, "w": wts, "slots": slots, "sel": sels}
        if self.keep_ffn_side:
            store["ffn_side"] = [(m[4], m[0], xfs[r], m[1], m[2]) for r, m in enumerate(mids)]
        if self.keep_attn_side:
            store["attn_side"] = attn_keep
        return outs, [m[3] for m in mids], store

    def _qmm_bank(self, xlora=None):
        if xlora is not None:
            return None
        bank = getattr(self.W, "qmm_bank", None)
        if bank is not None:
            return bank
        from . import qmm_moe
        return qmm_moe.get_or_build_stq_qmm_bank(self.W)

    def _moe_forward(self, slots, xs, ws, xlora=None, *, idxs=None):
        """xlora: {expert id: {w1, w3, w2: (a, b)}} - those experts run the spec LoRALinear on each projection (the
        down delta sees the route-weighted hidden, as the base w2 does); every other expert is unchanged."""
        bank = self._qmm_bank(xlora)
        if bank is not None and idxs is not None:
            return bank.forward(xs, idxs, ws, self.W.limit)
        outs = [mx.zeros((x.shape[0], x.shape[1]), dtype=mx.float32) for x in xs]
        if self._fast_moe(xlora):
            return self._moe_forward_fast(slots, xs, ws, outs)
        for k in range(self.n_exp):
            if not any(len(sl[k][0]) for sl in slots):
                continue
            ms = self.W.expert(k)
            xl = xlora.get(k) if xlora else None
            for r, sl in enumerate(slots):
                tok, slot = sl[k]
                if len(tok):
                    ti = mx.array(tok.astype(np.int32))
                    wk = ws[r][ti, mx.array(slot.astype(np.int32))][:, None]
                    y = (swiglu_expert(mx.take(xs[r], ti, axis=0), wk, ms, self.W.limit) if xl is None else
                         swiglu_expert(mx.take(xs[r], ti, axis=0), wk, ms, self.W.limit, xl, self.scale))
                    outs[r] = outs[r].at[ti].add(y.astype(mx.float32))
            if k % self.ec == self.ec - 1:
                ev(*outs)
        ev(*outs)
        return outs

    def _chunked_vjp(self, fn, prim, cots, param_idx=()):
        s = prim[0].shape[0]
        outs = [[] for _ in prim]
        for c0 in range(0, s, self.tc):
            c1 = min(s, c0 + self.tc)
            p_c = [p if i in param_idx else p[c0:c1] for i, p in enumerate(prim)]
            c_c = [c[c0:c1] for c in cots]
            _, g = mx.vjp(lambda *a, c0=c0: fn(c0, *a), p_c, c_c)
            ev(*g)
            for i, gi in enumerate(g):
                outs[i].append(gi)
        return [sum(o[1:], o[0]) if i in param_idx else mx.concatenate(o, axis=0) for i, o in enumerate(outs)]

    def backward(self, hs, pres, lora, state, store, d_out, d_pre_out, per_row=False):
        """pass 2 (low-memory manual chain). d_out: per-row bf16 cotangent of h_out; d_pre_out: per-row fp32
        cotangent of ffn_pre (None for the last layer before the head... the head's collapse supplies it).
        Returns (d h_in, d pre_lag, LoRA grads): grads is a {site: (da, db)} dict (fp32) for a dict lora, or the legacy
        [daq, dbq, dao, dbo] list for a legacy tuple. per_row=True (dict lora only): a list with one grads dict per
        row, unsummed, so the caller keeps its own row-order fold (layer-major sub-batches share expert reads)."""
        W, n, sc = self.W, len(hs), self.scale
        lora, legacy = as_lora(lora)
        p1, p2, p3 = flat(lora, A1_SITES), flat(lora, A2_SITES), flat(lora, SH_SITES)
        # the selection this layer's forward used (state["selected"] holds the LAST index source's after a stack forward)
        sel = store.get("sel") or [state["selected"][r] for r in range(n)]
        dkv = state.get("d_shared_kv")  # per-row fp32 accumulators: d shared_kv summed over the consumer layers
        ffn, part = [], []
        for r in range(n):  # the FFN side (kept from the forward, or recomputed); q/window/core recomputed later
            t0 = time.perf_counter()
            if "ffn_side" in store:
                attn_pre, h_mid, xf, post2, comb2 = store["ffn_side"][r]
                ffn.append((attn_pre, h_mid, xf, post2, comb2))
                dmo, dhm_a, dp2, dc2 = self._chunked_vjp(lambda c0, a, b, c, d: F2(a, b, c, d),
                                                         [store["moe_out"][r], h_mid, post2, comb2], [d_out[r]])
                part.append((dmo, dhm_a, dp2, dc2))
                t0 = _tick("bwd_ffn_side_kept", t0)
                continue
            q, window, attn_pre, post, comb, _, _ = A1(W, hs[r], pres[r], lora, sc)
            ev(q, window)
            core_out = self._attention_core(q, window, state, r, sel[r])
            del q, window
            h_mid = A2(W, core_out, hs[r], post, comb, lora, sc)
            xf, _, post2, comb2 = F1(W, h_mid, attn_pre)
            idx2 = W.gate.select(W.gate.scores(xf))  # recompute must reproduce the taped routing (flip counter)
            ev(h_mid, xf, post2, comb2, attn_pre, idx2)
            STATS["route_flips_recompute"] += int(mx.any(idx2 != store["idx"][r], axis=-1).sum().item())
            del core_out
            ffn.append((attn_pre, h_mid, xf, post2, comb2))
            dmo, dhm_a, dp2, dc2 = self._chunked_vjp(lambda c0, a, b, c, d: F2(a, b, c, d),
                                                     [store["moe_out"][r], h_mid, post2, comb2], [d_out[r]])
            part.append((dmo, dhm_a, dp2, dc2))
            t0 = _tick("bwd_recompute_ffn_side", t0)
        # MoE backward (spec _backward): dx_f32 = routed + shared + gate path, rounded once
        t0 = time.perf_counter()
        xlora = lora.get(XEXP)
        dx_routed, dws, xg = self._moe_backward(store["slots"], [f[2] for f in ffn], store["w"], [p[0] for p in part],
                                                xlora, idxs=store["idx"])
        t0 = _tick("bwd_moe_routed", t0)
        g1 = [mx.zeros(a.shape, dtype=mx.float32) for a in p1]
        g2 = [mx.zeros(a.shape, dtype=mx.float32) for a in p2]
        g3 = [mx.zeros(a.shape, dtype=mx.float32) for a in p3]
        dh_in, dpre_in, rows_g = [], [], []
        n1, n2, n3 = len(p1), len(p2), len(p3)
        for r in range(n):
            attn_pre, h_mid, xf, post2, comb2 = ffn[r]
            dmo, dhm_a, dp2, dc2 = part[r]
            outs = self._chunked_vjp(lambda c0, a, *ps: shared_expert(W, a, unflat(ps, lora, SH_SITES), sc),
                                     [xf, *p3], [dmo], param_idx=tuple(range(1, 1 + n3)))
            dxs, dsh = outs[0], outs[1:]
            idx = store["idx"][r]
            (dxg,) = self._chunked_vjp(lambda c0, a: gate_weights(W, a, idx[c0:c0 + a.shape[0]]), [xf], [dws[r]])
            dxf = (dx_routed[r] + dxs.astype(mx.float32) + dxg.astype(mx.float32)).astype(xf.dtype)
            dpo = d_pre_out[r] if d_pre_out is not None else mx.zeros(attn_pre.shape, dtype=mx.float32)
            dhm_b, dattn_pre = self._chunked_vjp(lambda c0, hm, ap: F1(W, hm, ap), [h_mid, attn_pre],
                                                 [dxf, dpo, dp2, dc2])
            dhm = dhm_a + dhm_b  # bf16 + bf16 (torch autograd sums bf16 grads in bf16)
            ev(dhm, dattn_pre)
            t0 = _tick("bwd_shared_gate_F1", t0)
            if "attn_side" in store:
                q, window, post, comb, core_out = store["attn_side"][r]
            else:
                q, window, _, post, comb, _, _ = A1(W, hs[r], pres[r], lora, sc)  # recompute the attention side
                ev(q, window, post, comb)
                core_out = self._attention_core(q, window, state, r, sel[r])
            outs = self._chunked_vjp(
                lambda c0, oo, hh, pp, cc, *ps: A2(W, oo, hh, pp, cc, {**lora, **unflat(ps, lora, A2_SITES)}, sc,
                                                   start=c0),
                [core_out, hs[r], post, comb, *p2], [dhm], param_idx=tuple(range(4, 4 + n2)))
            dcore, dh_a, dpost, dcomb, d2 = outs[0], outs[1], outs[2], outs[3], outs[4:]
            t0 = _tick("bwd_recompute_attn_A2vjp", t0)
            del core_out
            res = core_backward(dcore, q, window, state["shared_kv"][r], sel[r], W.sink, W.config["sliding_window"],
                                self.qc, deterministic=self.deterministic, need_compressed=dkv is not None)
            dq, dwin = res[0], res[1]
            if dkv is not None:
                dkv[r] = dkv[r] + res[2]
                ev(dkv[r])
            t0 = _tick("bwd_core", t0)
            del q, window
            outs = self._chunked_vjp(
                lambda c0, hh, pl, *ps: A1(W, hh, pl, {**lora, **unflat(ps, lora, A1_SITES)}, sc, start=c0)[:5],
                [hs[r], pres[r], *p1], [dq, dwin, dattn_pre, dpost, dcomb], param_idx=tuple(range(2, 2 + n1)))
            dh_b, dpre_lag, d1 = outs[0], outs[1], outs[2:]
            dh_in.append(dh_a + dh_b)
            dpre_in.append(dpre_lag)
            if per_row:
                rows_g.append({**unflat(list(d1), lora, A1_SITES), **unflat(list(d2), lora, A2_SITES),
                               **unflat(list(dsh), lora, SH_SITES), **({XEXP: xg[r]} if xlora else {})})
                ev(*d1, *d2, *dsh, dh_in[-1], dpre_in[-1])
            else:
                g1 = [a + b for a, b in zip(g1, d1)]
                g2 = [a + b for a, b in zip(g2, d2)]
                g3 = [a + b for a, b in zip(g3, dsh)]
                ev(*g1, *g2, *g3, dh_in[-1], dpre_in[-1])
            t0 = _tick("bwd_A1vjp", t0)
        if per_row:
            if legacy:
                raise ValueError("per_row needs a site-dict lora")
            return dh_in, dpre_in, rows_g
        grads = {**unflat(g1, lora, A1_SITES), **unflat(g2, lora, A2_SITES), **unflat(g3, lora, SH_SITES)}
        if xlora:  # summed over rows in row order (the per-row fold is the caller's when per_row)
            grads[XEXP] = {e: {p: tuple(sum((xg[r][e][p][i] for r in range(1, n)), xg[0][e][p][i]) for i in (0, 1))
                               for p in XPROJ} for e in xlora}
        if legacy:
            return dh_in, dpre_in, [*grads["wq_a"], *grads["wo_b"]]
        return dh_in, dpre_in, grads

    def _moe_backward(self, slots, xs, ws, cots, xlora=None, *, idxs=None):
        """Returns (dx per row, d route-weight per row, xexp grads per row). For an adapted expert the per-expert VJP
        also returns dA/dB of its three projections; they go to that expert's slot of THIS row's grads, so the
        caller's per-row fold stays in row order (bitwise rpp-2 equivalence). An expert a row never routes to gets
        exact zeros in that row's grads."""
        bank = self._qmm_bank(xlora)
        if bank is not None and idxs is not None:
            dxs, dws = bank.backward(xs, idxs, ws, cots, self.W.limit)
            return dxs, dws, None
        dxs = [mx.zeros(x.shape, dtype=mx.float32) for x in xs]
        dws = [mx.zeros(w.shape, dtype=mx.float32) for w in ws]
        xg = [{e: {p: (mx.zeros(xlora[e][p][0].shape, dtype=mx.float32), mx.zeros(xlora[e][p][1].shape,
                                                                                    dtype=mx.float32))
                   for p in XPROJ} for e in xlora} for _ in xs] if xlora else None
        if self._fast_moe(xlora):
            return self._moe_backward_fast(slots, xs, ws, cots, dxs, dws)
        for k in range(self.n_exp):
            if not any(len(sl[k][0]) for sl in slots):
                continue
            ms = self.W.expert(k)
            xl = xlora.get(k) if xlora else None
            for r, sl in enumerate(slots):
                tok, slot = sl[k]
                if len(tok):
                    ti, si = mx.array(tok.astype(np.int32)), mx.array(slot.astype(np.int32))
                    wk = ws[r][ti, si][:, None]
                    if xl is None:
                        _, (di, dr) = mx.vjp(lambda z, w_: swiglu_expert(z, w_, ms, self.W.limit),
                                             [mx.take(xs[r], ti, axis=0), wk], [mx.take(cots[r], ti, axis=0)])
                    else:
                        ps = [t for p in XPROJ for t in xl[p]]
                        _, gr = mx.vjp(
                            lambda z, w_, *pp: swiglu_expert(
                                z, w_, ms, self.W.limit, {p: (pp[2 * i], pp[2 * i + 1]) for i, p in enumerate(XPROJ)},
                                self.scale),
                            [mx.take(xs[r], ti, axis=0), wk, *ps], [mx.take(cots[r], ti, axis=0)])
                        di, dr = gr[0], gr[1]
                        xg[r][k] = {p: (gr[2 + 2 * i].astype(mx.float32), gr[3 + 2 * i].astype(mx.float32))
                                    for i, p in enumerate(XPROJ)}
                    dxs[r] = dxs[r].at[ti].add(di.astype(mx.float32))
                    dws[r] = dws[r].at[ti, si].add(dr[:, 0].astype(mx.float32))
            if k % self.ec == self.ec - 1:
                ev(*dxs, *dws, *([t for g in xg for d in g.values() for ab in d.values() for t in ab] if xg else []))
        ev(*dxs, *dws, *([t for g in xg for d in g.values() for ab in d.values() for t in ab] if xg else []))
        return dxs, dws, xg

    # ---------- fast routed-MoE paths (prefetch / expert cache); FAST all off -> never entered ----------
    # The per-row GEMMs, adds and evals are the default loop's, in the same order; only where an expert's banks come
    # from changes (prefetched bytes, or a cached decode of the same bytes).
    def _fast_moe(self, xlora):
        on = bool(FAST["prefetch"]) or float(FAST["expert_cache_gb"]) > 0 or _host_budget_gb() > 0
        if on and xlora:
            raise ValueError("fast prefetch / expert_cache_gb do not support xexp LoRA (per-row xexp grads)")
        return on

    def _experts(self, ks):
        """Yield (k, [w1, w3, w2]) for the experts ks in order. Banks come from the L1 GPU cache (expert_cache_gb),
        optional L2 host-RAM decoded fp16 cache (EXL3_HOST_CACHE_GB), or W.expert; with prefetch N the next N uncached
        experts' packed banks are read by a background thread (numpy; the same bytes as W.read_raw in the main thread)
        while the GPU works."""
        W = self.W
        budget = float(FAST["expert_cache_gb"]) * 1e9
        hbudget = _host_budget_gb() * 1e9
        pf = int(FAST["prefetch"]) if hasattr(W, "read_raw") else 0
        path = (getattr(W, "banks_path", None) or f"id{id(W)}", bool(FAST["expert_f32"]))
        hpath = path[0]
        todo = [
            k for k in ks
            if not ((budget > 0 and (path, k) in _ECACHE) or (hbudget > 0 and (hpath, k) in _HOST_ECACHE))
        ]
        it, futs = iter(todo), {}
        pool = _pool() if pf else None

        def submit():
            while len(futs) < pf:
                nk = next(it, None)
                if nk is None:
                    return
                futs[nk] = pool.submit(W.read_raw, nk)

        try:
            for k in ks:
                key = (path, k)
                ms = _ECACHE.get(key) if budget > 0 else None
                if ms is not None:
                    _ECACHE.move_to_end(key)
                    STATS["cache_hits"] = STATS.get("cache_hits", 0) + 1
                    yield k, ms
                    continue
                hkey = (hpath, k)
                hmats = _HOST_ECACHE.get(hkey) if hbudget > 0 else None
                if hmats is not None:
                    ms = [STQ(mx.array(a), mx.array(b), mx.array(c)) for a, b, c in hmats]
                    if FAST["expert_f32"]:
                        for m in ms:
                            m.m = m.m.astype(mx.float32)
                    STATS["host_cache_hits"] = STATS.get("host_cache_hits", 0) + 1
                    if budget > 0:
                        _cache_put(key, ms, budget)
                    yield k, ms
                    continue
                if pf:
                    submit()
                    fut = futs.pop(k, None)
                    t0 = time.perf_counter()
                    raw = fut.result() if fut is not None else W.read_raw(k)
                    STATS["t_read_wait"] = STATS.get("t_read_wait", 0.0) + (time.perf_counter() - t0)
                    submit()
                    ms = W.decode_raw(raw)
                else:
                    ms = W.expert(k)
                if hbudget > 0:
                    m_fp16 = [m.m if m.m.dtype == mx.float16 else m.m.astype(mx.float16) for m in ms]
                    mx.eval(*m_fp16)
                    hmats_new = [(np.array(mf), np.array(m.suh), np.array(m.svh)) for mf, m in zip(m_fp16, ms)]
                    nb = sum(a.nbytes + b.nbytes + c.nbytes for a, b, c in hmats_new)
                    if _HOST_ECACHE_BYTES[0] + nb <= hbudget:
                        _HOST_ECACHE[hkey] = hmats_new
                        _HOST_ECACHE_BYTES[0] += nb
                if budget > 0:
                    _cache_put(key, ms, budget)
                yield k, ms
        finally:
            for f in futs.values():
                f.result()  # let in-flight reads finish (no dangling thread work into the next pass)

    def _moe_forward_fast(self, slots, xs, ws, outs):
        ks = [k for k in range(self.n_exp) if any(len(sl[k][0]) for sl in slots)]
        for k, ms in self._experts(ks):
            for r, sl in enumerate(slots):
                tok, slot = sl[k]
                if len(tok):
                    ti = mx.array(tok.astype(np.int32))
                    wk = ws[r][ti, mx.array(slot.astype(np.int32))][:, None]
                    y = swiglu_expert(mx.take(xs[r], ti, axis=0), wk, ms, self.W.limit)
                    outs[r] = outs[r].at[ti].add(y.astype(mx.float32))
            if k % self.ec == self.ec - 1:
                ev(*outs)
        ev(*outs)
        return outs

    def _moe_backward_fast(self, slots, xs, ws, cots, dxs, dws):
        ks = [k for k in range(self.n_exp) if any(len(sl[k][0]) for sl in slots)]
        for k, ms in self._experts(ks):
            for r, sl in enumerate(slots):
                tok, slot = sl[k]
                if len(tok):
                    ti, si = mx.array(tok.astype(np.int32)), mx.array(slot.astype(np.int32))
                    wk = ws[r][ti, si][:, None]
                    _, (di, dr) = mx.vjp(lambda z, w_: swiglu_expert(z, w_, ms, self.W.limit),
                                         [mx.take(xs[r], ti, axis=0), wk], [mx.take(cots[r], ti, axis=0)])
                    dxs[r] = dxs[r].at[ti].add(di.astype(mx.float32))
                    dws[r] = dws[r].at[ti, si].add(dr[:, 0].astype(mx.float32))
            if k % self.ec == self.ec - 1:
                ev(*dxs, *dws)
        ev(*dxs, *dws)
        return dxs, dws, None


def _pool():
    if not _POOL:
        _POOL.append(ThreadPoolExecutor(max_workers=1, thread_name_prefix="b20fast-prefetch"))
    return _POOL[0]


def _cache_put(key, ms, budget):
    """Insert a decoded bank; evict least-recently-used banks of OTHER layer files first. A bank is not cached when only
    banks of its own layer pass could make room (evicting the pass's not-yet-reached cached banks would defeat reuse)."""
    nb = sum(int(m.m.nbytes) + int(m.suh.nbytes) + int(m.svh.nbytes) for m in ms)
    if nb > budget:
        return False
    while _ECACHE_BYTES[0] + nb > budget:
        victim = next((kk for kk in _ECACHE if kk[0] != key[0]), None)
        if victim is None:
            return False
        old = _ECACHE.pop(victim)
        _ECACHE_BYTES[0] -= sum(int(m.m.nbytes) + int(m.suh.nbytes) + int(m.svh.nbytes) for m in old)
    _ECACHE[key] = ms
    _ECACHE_BYTES[0] += nb
    return True
