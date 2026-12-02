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


def bora_delta(x, a, b_mat, sigma):
    """Block-diagonal / cross-block BoRA delta in fp32:
      x: [T, in_d], a: [in_d, r], b_mat: [r, out_d], sigma: [b, b, r] -> [T, out_d] fp32.
    Equivalent to:
      h = einsum('tju,juk->tjk', x.reshape(T, b, in_d//b), a.reshape(b, in_d//b, r))
      z = einsum('ijk,tjk->tik', sigma, h)
      y = einsum('tik,ikv->tiv', z, b_mat.reshape(r, b, out_d//b).transpose(1, 0, 2)).reshape(T, out_d)
    """
    t = x.shape[0]
    b = int(sigma.shape[0])
    in_d, r = int(a.shape[0]), int(a.shape[1])
    out_d = int(b_mat.shape[1])
    if in_d % b != 0 or out_d % b != 0:
        raise ValueError(f"BoRA blocks={b} must divide in={in_d} and out={out_d}")
    xf = x.astype(mx.float32).reshape(t, b, in_d // b).transpose(1, 0, 2)           # [b, T, u]
    af = a.astype(mx.float32).reshape(b, in_d // b, r)                              # [b, u, r]
    h = mx.matmul(xf, af)                                                           # [b, T, r]
    sf = sigma.astype(mx.float32).transpose(2, 0, 1)                                # [r, b_out, b_in]
    z = mx.matmul(sf, h.transpose(2, 0, 1)).transpose(1, 2, 0)                      # [b_out, T, r]
    bf = b_mat.astype(mx.float32).reshape(r, b, out_d // b).transpose(1, 0, 2)      # [b_out, r, v]
    return mx.matmul(z, bf).transpose(1, 0, 2).reshape(t, out_d)


def lora_apply(base: STQ, x, a, b, scale, sigma=None):
    """Every LoRA site of the trainer goes through here (block.site, the grouped wo_a, stqtrain's comp_wkv hook and
    comp_tail). The rounding follows LORA_ROUND (see set_lora_round)."""
    z = (x.astype(mx.float32) @ a) @ b if sigma is None else bora_delta(x, a, b, sigma)
    if LORA_ROUND[0] == "sushi":
        return base.f32(x).astype(x.dtype) + (scale * z).astype(x.dtype)
    return (base.f32(x) + scale * z).astype(x.dtype)


def loop_mlp_forward(xf, w_gate, w_up, w_down):
    """Pass-1+ LoopSwiGLU side-branch in fp32: (silu(xf @ w_gate) * (xf @ w_up)) @ w_down."""
    x32 = xf.astype(mx.float32)
    g = x32 @ w_gate.astype(mx.float32)
    u = x32 @ w_up.astype(mx.float32)
    return ((g * mx.sigmoid(g)) * u) @ w_down.astype(mx.float32)


# ---------- LoRA sites (spec dsv41.wide / adapter.py targets) ----------
# Per-layer LoRA is a dict {site: (a, b)}: wq_a, wq_b, wkv, wo_b (a [in, r], b [r, out]); wo_a stacked over the 8 groups
# (a [8, 4096, r], b [8, r, 1024]); w1 / w3 / w2 = the shared expert (adapter targets shexp_w1/w3/w2). wq_a and wo_b are
# always present (sushi wide1 contract). Every site is the spec LoRALinear: fp32 base + scale * z, rounded once.
A1_SITES, A2_SITES, SH_SITES = ("wq_a", "wq_b", "wkv"), ("wo_a", "wo_b"), ("w1", "w3", "w2")
SITES = A1_SITES + A2_SITES + SH_SITES
LEGACY = ("wq_a", "wo_b")
XEXP = "xexp"  # per-expert LoRA on a listed subset of routed experts: {expert id: {"w1"|"w3"|"w2": (a, b)}}
XPROJ = ("w1", "w3", "w2")

# Optional v2 per-layer hooks (all zero-init, active on adapted passes)
ROUTER_BIAS = "router_bias"
ROUTER_LORA = "router_lora"
ATTN_NORM_DELTA = "attn_norm_delta"
FFN_NORM_DELTA = "ffn_norm_delta"
MHC_ATTN_BASE_DELTA = "mhc_attn_base_delta"
MHC_ATTN_SCALE_DELTA = "mhc_attn_scale_delta"
MHC_FFN_BASE_DELTA = "mhc_ffn_base_delta"
MHC_FFN_SCALE_DELTA = "mhc_ffn_scale_delta"
INDEXER_WEIGHTS_PROJ = "indexer_weights_proj"
TAU_LORA_SCALE = "tau_lora_scale"
LOOP_MLP = "loop_mlp"
Q_TEMP = "q_temp"
LAYERSCALE = "layerscale"
V2_PAIR_SITES = (ROUTER_LORA, INDEXER_WEIGHTS_PROJ)
V2_TRIPLE_SITES = (LOOP_MLP,)
V2_TENSOR_SITES = (
    ROUTER_BIAS,
    ATTN_NORM_DELTA,
    FFN_NORM_DELTA,
    MHC_ATTN_BASE_DELTA,
    MHC_ATTN_SCALE_DELTA,
    MHC_FFN_BASE_DELTA,
    MHC_FFN_SCALE_DELTA,
    TAU_LORA_SCALE,
    Q_TEMP,
    LAYERSCALE,
)
ALL_V2_SITES = V2_PAIR_SITES + V2_TRIPLE_SITES + V2_TENSOR_SITES
A1_V2_TENSORS = (ATTN_NORM_DELTA, MHC_ATTN_BASE_DELTA, MHC_ATTN_SCALE_DELTA, Q_TEMP)
F1_V2_TENSORS = (FFN_NORM_DELTA, MHC_FFN_BASE_DELTA, MHC_FFN_SCALE_DELTA)


def as_lora(lora, *, strict_attn=True):
    """Accept the legacy (aq, bq, ao, bo) tuple or a site dict; return (dict, legacy?). A site dict holds wq_a + wo_b
    (the sushi wide1 contract) plus any of SITES (or arbitrary subsets when strict_attn=False), optional v2 layer
    hooks, OR is an xexp-only / MLP-only training tree (DESIGN_CAPACITY_RUN_v2 1.4: c1 adapts only routed experts);
    unknown sites are refused."""
    if isinstance(lora, dict):
        if set(lora) - set(SITES) - {XEXP} - set(ALL_V2_SITES):
            raise ValueError(f"LoRA sites must be within {SITES} + ({XEXP},) + v2 sites: {sorted(lora)}")
        if strict_attn and not {"wq_a", "wo_b"} <= set(lora) and set(lora) & set(A1_SITES + A2_SITES):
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
            m = len(lora[k])
            d[k] = tuple(vals[i:i + m])
            i += m
    return d


def flat_tensors(lora, sites):
    return [lora[k] for k in sites if k in lora]


def unflat_tensors(vals, lora, sites):
    d, i = {}, 0
    for k in sites:
        if k in lora:
            d[k] = vals[i]
            i += 1
    return d


def site(base, x, lora, name, scale):
    """base(x) rounded to x.dtype, or the LoRA/BoRA site when `name` is adapted."""
    if name in lora:
        val = lora[name]
        if len(val) == 3:
            return lora_apply(base, x, val[0], val[1], scale, sigma=val[2])
        return lora_apply(base, x, val[0], val[1], scale)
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
    attn_pre, post, comb = W.hc_attn(
        h,
        scale_delta=lora.get(MHC_ATTN_SCALE_DELTA),
        bias_delta=lora.get(MHC_ATTN_BASE_DELTA),
    )
    an = (W.attn_norm.astype(mx.float32) * (1.0 + lora[ATTN_NORM_DELTA].astype(mx.float32))
          if ATTN_NORM_DELTA in lora else W.attn_norm)
    x = rms_norm(hc_pre(h, pre_lag), an, c["rms_norm_eps"])
    qr = rms_norm(site(W.wq_a, x, lora, "wq_a", scale), W.q_norm, c["rms_norm_eps"])
    q = rope(site(W.wq_b, qr, lora, "wq_b", scale).reshape(s, c["num_attention_heads"], c["head_dim"]), c,
             start=start, compressed=True)
    if Q_TEMP in lora:
        qt = 1.0 + lora[Q_TEMP].astype(mx.float32)
        q = (q.astype(mx.float32) * qt[None, :, None]).astype(q.dtype)
    window = quantize_activation(rope(rms_norm(site(W.wkv, x, lora, "wkv", scale), W.kv_norm, c["rms_norm_eps"]), c,
                                      start=start, compressed=True), "fp8")
    return q, window, attn_pre, post, comb, x, qr


def A2(W, core_out, h, post, comb, lora, scale, start=0, attn_ls=None):
    c = W.config
    s = core_out.shape[0]
    o = quantize_activation(rope(core_out, c, start=start, compressed=True, inverse=True).reshape(
        s, c["o_groups"], -1), "fp8")
    if "wo_a" in lora:
        A, B = lora["wo_a"]
        oa = mx.concatenate([lora_apply(W.wo_a[g], o[:, g], A[g], B[g], scale) for g in range(c["o_groups"])], axis=-1)
    else:
        oa = mx.concatenate([W.wo_a[g](o[:, g]) for g in range(c["o_groups"])], axis=-1)
    val = site(W.wo_b, oa, lora, "wo_b", scale)
    ls = lora[LAYERSCALE][0] if (attn_ls is None and LAYERSCALE in lora) else attn_ls
    if ls is not None:
        val = (val.astype(mx.float32) * (1.0 + ls.astype(mx.float32))).astype(val.dtype)
    return hc_post(val, h, post, comb)


def F1(W, h_mid, attn_pre, lora=None):
    lora = lora or {}
    ffn_pre, post2, comb2 = W.hc_ffn(
        h_mid,
        scale_delta=lora.get(MHC_FFN_SCALE_DELTA),
        bias_delta=lora.get(MHC_FFN_BASE_DELTA),
    )
    fn = (W.ffn_norm.astype(mx.float32) * (1.0 + lora[FFN_NORM_DELTA].astype(mx.float32))
          if FFN_NORM_DELTA in lora else W.ffn_norm)
    xf = rms_norm(hc_pre(h_mid, attn_pre), fn, W.config["rms_norm_eps"])
    return xf, ffn_pre, post2, comb2


def F2(moe_out, h_mid, post2, comb2, ffn_ls=None):
    if ffn_ls is not None:
        moe_out = (moe_out.astype(mx.float32) * (1.0 + ffn_ls.astype(mx.float32))).astype(moe_out.dtype)
    return hc_post(moe_out, h_mid, post2, comb2)


def shared_expert(W, xf, lora=None, scale=0.0):
    return swiglu_expert(xf, None, (W.w1, W.w3, W.w2), W.limit, lora, scale)


def router_logits(W, xf, lora=None, scale=0.0):
    logits = xf.astype(mx.float32) @ W.gate.weight.astype(mx.float32).T
    if lora:
        if ROUTER_BIAS in lora:
            logits = logits + lora[ROUTER_BIAS].astype(mx.float32)
        if ROUTER_LORA in lora:
            ra, rb = lora[ROUTER_LORA]
            logits = logits + float(scale) * ((xf.astype(mx.float32) @ ra) @ rb)
    return logits


def gate_scores(W, xf, lora=None, scale=0.0):
    if not lora or (ROUTER_BIAS not in lora and ROUTER_LORA not in lora):
        return W.gate.scores(xf)
    logits = router_logits(W, xf, lora, scale)
    return mx.sqrt(mx.logaddexp(logits / W.gate.gate_temp, mx.zeros((), dtype=mx.float32)))


def gate_weights(W, xf, idx, lora=None, scale=0.0):
    return W.gate.combine(gate_scores(W, xf, lora, scale), idx)


def expert_slots(idx_np, n_exp):
    t, j = np.nonzero(idx_np >= 0)
    e = idx_np[t, j]
    order = np.lexsort((t, e))  # ascending expert, then token: the spec's route_plan order
    e, t, j = e[order], t[order], j[order]
    b = np.searchsorted(e, np.arange(n_exp + 1))
    return [(t[b[k]:b[k + 1]], j[b[k]:b[k + 1]]) for k in range(n_exp)]


# ---------- the layer ----------
class Layer:
    def __init__(self, W: LayerWeights, scale: float, query_chunk=None, token_chunk=None, expert_chunk=None,
                 deterministic=True, keep_ffn_side=True, keep_attn_side=False, *,
                 strict_attn=True, tau=0.0, save_router_logits=False):
        if query_chunk is None:
            query_chunk = int(os.environ.get("EXL3_QUERY_CHUNK", "16"))
        if token_chunk is None:
            token_chunk = int(os.environ.get("EXL3_TOKEN_CHUNK", "1024"))
        if expert_chunk is None:
            expert_chunk = int(os.environ.get("EXL3_EXPERT_CHUNK", "8"))
        self.W, self.scale, self.qc, self.tc, self.ec = W, scale, query_chunk, token_chunk, expert_chunk
        self.deterministic = deterministic  # P1.6: atomics-free sparse-core window grads
        # keep the forward's (attn_pre, h_mid, xf, post2, comb2) for the backward instead of recomputing A1/core/A2/F1
        # (~160 MB per layer per 3k-token row; values identical: the kernels are deterministic). False = low-mem.
        self.keep_ffn_side = keep_ffn_side
        # also keep (q, window, post, comb, core_out): skips the backward's second A1 + core recompute (~400 MB per layer
        # per 3k-token row; off by default for memory)
        self.keep_attn_side = keep_attn_side
        self.strict_attn = strict_attn
        self.tau = float(tau)
        self.save_router_logits = bool(save_router_logits)
        self.n_exp = W.config["n_routed_experts"]

    def _eff_scale(self, lora):
        if TAU_LORA_SCALE in lora:
            ts = lora[TAU_LORA_SCALE]
            t = self.tau
            mult = 1.0 + (1.0 - t) * float(ts[0].item()) + t * float(ts[1].item())
            return float(self.scale) * mult
        return float(self.scale)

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
        lora, _ = as_lora(lora, strict_attn=self.strict_attn)
        sc = self._eff_scale(lora)
        xfs, mids, idxs, wts, sels, attn_keep, rlogs = [], [], [], [], [], [], []
        for r in range(n):
            t0 = time.perf_counter()
            q, window, attn_pre, post, comb, x, qr = A1(W, hs[r], pres[r], lora, sc)
            ev(q, window)
            t0 = _tick("fwd_A1", t0)
            if W.index_source and select:
                query, iw = indexer_query_weights(
                    x, qr, W.iq_b, W.idx_w, W.config,
                    weights_proj_lora=lora.get(INDEXER_WEIGHTS_PROJ), lora_scale=sc,
                )
                state["selected"][r] = indexer_select(query, iw, state["index_keys"][r], state["candidates"][r],
                                                      W.config, W.layer)
            t0 = _tick("fwd_indexer", t0)
            sels.append(state["selected"][r])  # THIS layer's selection: a later index source overwrites the state's
            core_out = self._attention_core(q, window, state, r)
            t0 = _tick("fwd_core", t0)
            if self.keep_attn_side:
                attn_keep.append((q, window, post, comb, core_out))
            del q, window
            h_mid = A2(W, core_out, hs[r], post, comb, lora, sc)
            xf, ffn_pre, post2, comb2 = F1(W, h_mid, attn_pre, lora)
            if self.save_router_logits:
                rl = router_logits(W, xf, lora, sc)
                sc_g = mx.sqrt(mx.logaddexp(rl / W.gate.gate_temp, mx.zeros((), dtype=mx.float32)))
                rlogs.append(rl)
            else:
                sc_g = gate_scores(W, xf, lora, sc)
            idx = W.gate.select(sc_g) if taped_idx is None else taped_idx[r]
            w = W.gate.combine(sc_g, idx)
            ev(h_mid, xf, ffn_pre, post2, comb2, idx, w, *(rlogs[-1:] if self.save_router_logits else ()))
            t0 = _tick("fwd_A2_F1_gate", t0)
            xfs.append(xf); mids.append((h_mid, post2, comb2, ffn_pre, attn_pre)); idxs.append(idx); wts.append(w)
        qmm_bank = self._qmm_bank(lora.get(XEXP))
        slots = None if qmm_bank is not None else [expert_slots(np.array(i), self.n_exp) for i in idxs]
        t0 = time.perf_counter()
        routed = self._moe_forward(slots, xfs, wts, lora.get(XEXP), idxs=idxs, scale=sc)
        t0 = _tick("fwd_moe_routed", t0)
        outs, moe_outs = [], []
        ffn_ls = lora[LAYERSCALE][1] if LAYERSCALE in lora else None
        for r in range(n):
            h_mid, post2, comb2 = mids[r][:3]
            sh_out = shared_expert(W, xfs[r], lora, sc).astype(mx.float32)
            if LOOP_MLP in lora:
                wg, wu, wd = lora[LOOP_MLP]
                sh_out = sh_out + loop_mlp_forward(xfs[r], wg, wu, wd)
            moe_out = (routed[r] + sh_out).astype(xfs[r].dtype)
            outs.append(F2(moe_out, h_mid, post2, comb2, ffn_ls=ffn_ls))
            ev(outs[-1], moe_out)
            moe_outs.append(moe_out)
            t0 = _tick("fwd_shared_F2", t0)
        store = {"moe_out": moe_outs, "idx": idxs, "w": wts, "slots": slots, "sel": sels}
        if self.keep_ffn_side:
            store["ffn_side"] = [(m[4], m[0], xfs[r], m[1], m[2]) for r, m in enumerate(mids)]
        if self.keep_attn_side:
            store["attn_side"] = attn_keep
        if self.save_router_logits:
            store["router_logits"] = rlogs
        return outs, [m[3] for m in mids], store

    def _qmm_bank(self, xlora=None):
        if xlora is not None:
            return None
        bank = getattr(self.W, "qmm_bank", None)
        if bank is not None:
            return bank
        from . import qmm_moe
        return qmm_moe.get_or_build_stq_qmm_bank(self.W)

    def _moe_forward(self, slots, xs, ws, xlora=None, *, idxs=None, scale=None):
        """xlora: {expert id: {w1, w3, w2: (a, b)}} - those experts run the spec LoRALinear on each projection (the
        down delta sees the route-weighted hidden, as the base w2 does); every other expert is unchanged."""
        eff_sc = self.scale if scale is None else scale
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
                         swiglu_expert(mx.take(xs[r], ti, axis=0), wk, ms, self.W.limit, xl, eff_sc))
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

    def backward(self, hs, pres, lora, state, store, d_out, d_pre_out, per_row=False, *, d_router_logits=None):
        """pass 2 (low-memory manual chain). d_out: per-row bf16 cotangent of h_out; d_pre_out: per-row fp32
        cotangent of ffn_pre (None for the last layer before the head... the head's collapse supplies it).
        Returns (d h_in, d pre_lag, LoRA grads): grads is a {site: (da, db)} dict (fp32) for a dict lora, or the legacy
        [daq, dbq, dao, dbo] list for a legacy tuple. per_row=True (dict lora only): a list with one grads dict per
        row, unsummed, so the caller keeps its own row-order fold (layer-major sub-batches share expert reads)."""
        W, n = self.W, len(hs)
        lora, legacy = as_lora(lora, strict_attn=self.strict_attn)
        sc = self._eff_scale(lora)
        p1, p2, p3 = flat(lora, A1_SITES), flat(lora, A2_SITES), flat(lora, SH_SITES)
        p_a1_v2 = flat_tensors(lora, A1_V2_TENSORS)
        p_f1_v2 = flat_tensors(lora, F1_V2_TENSORS)
        p_rb = [lora[ROUTER_BIAS]] if ROUTER_BIAS in lora else []
        p_rl = list(lora[ROUTER_LORA]) if ROUTER_LORA in lora else []
        p_lm = list(lora[LOOP_MLP]) if LOOP_MLP in lora else []
        has_ls = LAYERSCALE in lora
        # the selection this layer's forward used (state["selected"] holds the LAST index source's after a stack forward)
        sel = store.get("sel") or [state["selected"][r] for r in range(n)]
        dkv = state.get("d_shared_kv")  # per-row fp32 accumulators: d shared_kv summed over the consumer layers
        ffn, part = [], []
        for r in range(n):  # the FFN side (kept from the forward, or recomputed); q/window/core recomputed later
            t0 = time.perf_counter()
            if "ffn_side" in store:
                attn_pre, h_mid, xf, post2, comb2 = store["ffn_side"][r]
                ffn.append((attn_pre, h_mid, xf, post2, comb2))
                if has_ls:
                    dmo, dhm_a, dp2, dc2, d_ffn_ls = self._chunked_vjp(
                        lambda c0, a, b, c, d, ls: F2(a, b, c, d, ls),
                        [store["moe_out"][r], h_mid, post2, comb2, lora[LAYERSCALE][1]], [d_out[r]],
                        param_idx=(4,),
                    )
                else:
                    dmo, dhm_a, dp2, dc2 = self._chunked_vjp(lambda c0, a, b, c, d: F2(a, b, c, d),
                                                             [store["moe_out"][r], h_mid, post2, comb2], [d_out[r]])
                    d_ffn_ls = None
                part.append((dmo, dhm_a, dp2, dc2, d_ffn_ls))
                t0 = _tick("bwd_ffn_side_kept", t0)
                continue
            q, window, attn_pre, post, comb, _, _ = A1(W, hs[r], pres[r], lora, sc)
            ev(q, window)
            core_out = self._attention_core(q, window, state, r, sel[r])
            del q, window
            h_mid = A2(W, core_out, hs[r], post, comb, lora, sc)
            xf, _, post2, comb2 = F1(W, h_mid, attn_pre, lora)
            idx2 = W.gate.select(gate_scores(W, xf, lora, sc))  # recompute must reproduce the taped routing
            ev(h_mid, xf, post2, comb2, attn_pre, idx2)
            STATS["route_flips_recompute"] += int(mx.any(idx2 != store["idx"][r], axis=-1).sum().item())
            del core_out
            ffn.append((attn_pre, h_mid, xf, post2, comb2))
            if has_ls:
                dmo, dhm_a, dp2, dc2, d_ffn_ls = self._chunked_vjp(
                    lambda c0, a, b, c, d, ls: F2(a, b, c, d, ls),
                    [store["moe_out"][r], h_mid, post2, comb2, lora[LAYERSCALE][1]], [d_out[r]],
                    param_idx=(4,),
                )
            else:
                dmo, dhm_a, dp2, dc2 = self._chunked_vjp(lambda c0, a, b, c, d: F2(a, b, c, d),
                                                         [store["moe_out"][r], h_mid, post2, comb2], [d_out[r]])
                d_ffn_ls = None
            part.append((dmo, dhm_a, dp2, dc2, d_ffn_ls))
            t0 = _tick("bwd_recompute_ffn_side", t0)
        # MoE backward (spec _backward): dx_f32 = routed + shared + gate path, rounded once
        t0 = time.perf_counter()
        xlora = lora.get(XEXP)
        dx_routed, dws, xg = self._moe_backward(store["slots"], [f[2] for f in ffn], store["w"], [p[0] for p in part],
                                                xlora, idxs=store["idx"], scale=sc)
        t0 = _tick("bwd_moe_routed", t0)
        g1 = [mx.zeros(a.shape, dtype=mx.float32) for a in p1]
        g2 = [mx.zeros(a.shape, dtype=mx.float32) for a in p2]
        g3 = [mx.zeros(a.shape, dtype=mx.float32) for a in p3]
        g_a1_v2 = [mx.zeros(a.shape, dtype=mx.float32) for a in p_a1_v2]
        g_f1_v2 = [mx.zeros(a.shape, dtype=mx.float32) for a in p_f1_v2]
        g_rb = [mx.zeros(a.shape, dtype=mx.float32) for a in p_rb]
        g_rl = [mx.zeros(a.shape, dtype=mx.float32) for a in p_rl]
        g_lm = [mx.zeros(a.shape, dtype=mx.float32) for a in p_lm]
        g_ls = mx.zeros(lora[LAYERSCALE].shape, dtype=mx.float32) if has_ls else None
        g_tau = mx.zeros(lora[TAU_LORA_SCALE].shape, dtype=mx.float32) if TAU_LORA_SCALE in lora else None
        dh_in, dpre_in, rows_g = [], [], []
        n1, n2, n3 = len(p1), len(p2), len(p3)
        na1v, nf1v = len(p_a1_v2), len(p_f1_v2)
        nrb, nrl, nlm = len(p_rb), len(p_rl), len(p_lm)
        for r in range(n):
            attn_pre, h_mid, xf, post2, comb2 = ffn[r]
            dmo, dhm_a, dp2, dc2, d_ffn_ls = part[r]
            outs = self._chunked_vjp(lambda c0, a, *ps: shared_expert(W, a, unflat(ps, lora, SH_SITES), sc),
                                     [xf, *p3], [dmo], param_idx=tuple(range(1, 1 + n3)))
            dxs, dsh = outs[0], outs[1:]
            if nlm:
                lm_outs = self._chunked_vjp(
                    lambda c0, a, wg, wu, wd: loop_mlp_forward(a, wg, wu, wd).astype(a.dtype),
                    [xf, *p_lm], [dmo], param_idx=(1, 2, 3),
                )
                dx_lm = lm_outs[0]
                dlm = [x.astype(mx.float32) for x in lm_outs[1:]]
            else:
                dx_lm, dlm = None, []
            idx = store["idx"][r]
            drl_r = None if d_router_logits is None else d_router_logits[r]
            if nrb or nrl or drl_r is not None:
                p_g = [*p_rb, *p_rl]
                ng = len(p_g)

                def _gate_fn(c0, a, *ps, _idx=idx, _want_rl=drl_r is not None):
                    gl = {}
                    j = 0
                    if nrb:
                        gl[ROUTER_BIAS] = ps[j]
                        j += 1
                    if nrl:
                        gl[ROUTER_LORA] = (ps[j], ps[j + 1])
                    gw = gate_weights(W, a, _idx[c0:c0 + a.shape[0]], gl, sc)
                    if _want_rl:
                        return gw, router_logits(W, a, gl, sc)
                    return gw

                g_cots = [dws[r], drl_r] if drl_r is not None else [dws[r]]
                g_outs = self._chunked_vjp(_gate_fn, [xf, *p_g], g_cots, param_idx=tuple(range(1, 1 + ng)))
                dxg = g_outs[0]
                drb = [x.astype(mx.float32) for x in g_outs[1:1 + nrb]]
                drl = [x.astype(mx.float32) for x in g_outs[1 + nrb:1 + nrb + nrl]]
            else:
                (dxg,) = self._chunked_vjp(lambda c0, a: gate_weights(W, a, idx[c0:c0 + a.shape[0]]), [xf], [dws[r]])
                drb, drl = [], []
            dxf_f32 = dx_routed[r] + dxs.astype(mx.float32) + dxg.astype(mx.float32)
            if dx_lm is not None:
                dxf_f32 = dxf_f32 + dx_lm.astype(mx.float32)
            dxf = dxf_f32.astype(xf.dtype)
            dpo = d_pre_out[r] if d_pre_out is not None else mx.zeros(attn_pre.shape, dtype=mx.float32)
            if nf1v:
                f1_outs = self._chunked_vjp(
                    lambda c0, hm, ap, *ps: F1(W, hm, ap, {**lora, **unflat_tensors(ps, lora, F1_V2_TENSORS)}),
                    [h_mid, attn_pre, *p_f1_v2], [dxf, dpo, dp2, dc2],
                    param_idx=tuple(range(2, 2 + nf1v)),
                )
                dhm_b, dattn_pre = f1_outs[0], f1_outs[1]
                df1v = [x.astype(mx.float32) for x in f1_outs[2:]]
            else:
                dhm_b, dattn_pre = self._chunked_vjp(lambda c0, hm, ap: F1(W, hm, ap), [h_mid, attn_pre],
                                                     [dxf, dpo, dp2, dc2])
                df1v = []
            dhm = dhm_a + dhm_b  # bf16 + bf16 (torch autograd sums bf16 grads in bf16)
            ev(dhm, dattn_pre)
            t0 = _tick("bwd_shared_gate_F1", t0)
            if "attn_side" in store:
                q, window, post, comb, core_out = store["attn_side"][r]
            else:
                q, window, _, post, comb, _, _ = A1(W, hs[r], pres[r], lora, sc)  # recompute the attention side
                ev(q, window, post, comb)
                core_out = self._attention_core(q, window, state, r, sel[r])
            if has_ls:
                outs = self._chunked_vjp(
                    lambda c0, oo, hh, pp, cc, *ps: A2(
                        W, oo, hh, pp, cc, {**lora, **unflat(ps[:n2], lora, A2_SITES)}, sc,
                        start=c0, attn_ls=ps[n2],
                    ),
                    [core_out, hs[r], post, comb, *p2, lora[LAYERSCALE][0]], [dhm],
                    param_idx=tuple(range(4, 5 + n2)),
                )
                dcore, dh_a, dpost, dcomb = outs[0], outs[1], outs[2], outs[3]
                d2 = outs[4:4 + n2]
                d_attn_ls = outs[4 + n2]
                d_ls = mx.stack([d_attn_ls.astype(mx.float32), d_ffn_ls.astype(mx.float32)])
            else:
                outs = self._chunked_vjp(
                    lambda c0, oo, hh, pp, cc, *ps: A2(W, oo, hh, pp, cc, {**lora, **unflat(ps, lora, A2_SITES)}, sc,
                                                       start=c0),
                    [core_out, hs[r], post, comb, *p2], [dhm], param_idx=tuple(range(4, 4 + n2)))
                dcore, dh_a, dpost, dcomb, d2 = outs[0], outs[1], outs[2], outs[3], outs[4:]
                d_ls = None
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
            if na1v:
                outs = self._chunked_vjp(
                    lambda c0, hh, pl, *ps: A1(
                        W, hh, pl,
                        {**lora, **unflat(ps[:n1], lora, A1_SITES), **unflat_tensors(ps[n1:], lora, A1_V2_TENSORS)},
                        sc, start=c0,
                    )[:5],
                    [hs[r], pres[r], *p1, *p_a1_v2], [dq, dwin, dattn_pre, dpost, dcomb],
                    param_idx=tuple(range(2, 2 + n1 + na1v)),
                )
                dh_b, dpre_lag = outs[0], outs[1]
                d1 = outs[2:2 + n1]
                da1v = [x.astype(mx.float32) for x in outs[2 + n1:]]
            else:
                outs = self._chunked_vjp(
                    lambda c0, hh, pl, *ps: A1(W, hh, pl, {**lora, **unflat(ps, lora, A1_SITES)}, sc, start=c0)[:5],
                    [hs[r], pres[r], *p1], [dq, dwin, dattn_pre, dpost, dcomb], param_idx=tuple(range(2, 2 + n1)))
                dh_b, dpre_lag, d1 = outs[0], outs[1], outs[2:]
                da1v = []
            dh_in.append(dh_a + dh_b)
            dpre_in.append(dpre_lag)
            row_d = {
                **unflat(list(d1), lora, A1_SITES),
                **unflat(list(d2), lora, A2_SITES),
                **unflat(list(dsh), lora, SH_SITES),
                **unflat_tensors(da1v, lora, A1_V2_TENSORS),
                **unflat_tensors(df1v, lora, F1_V2_TENSORS),
                **({ROUTER_BIAS: drb[0]} if nrb else {}),
                **({ROUTER_LORA: (drl[0], drl[1])} if nrl else {}),
                **({LOOP_MLP: (dlm[0], dlm[1], dlm[2])} if nlm else {}),
                **({LAYERSCALE: d_ls} if d_ls is not None else {}),
                **({INDEXER_WEIGHTS_PROJ: (mx.zeros_like(lora[INDEXER_WEIGHTS_PROJ][0]),
                                           mx.zeros_like(lora[INDEXER_WEIGHTS_PROJ][1]))}
                   if INDEXER_WEIGHTS_PROJ in lora else {}),
                **({XEXP: xg[r]} if xlora else {}),
            }
            if TAU_LORA_SCALE in lora:
                # Exact chain rule via Euler's identity on bilinear c * (x @ A @ B) and BoRA c * bora(x, A, B, sigma):
                # c * dL/dc = sum_site <dL/dB_site, B_site>
                if abs(sc) > 1e-12:
                    inner = mx.zeros((), dtype=mx.float32)
                    for site_name in (*A1_SITES, *A2_SITES, *SH_SITES, ROUTER_LORA):
                        if site_name in row_d and site_name in lora:
                            inner = inner + mx.sum(
                                row_d[site_name][1].astype(mx.float32) * lora[site_name][1].astype(mx.float32)
                            )
                    d_eff = inner / mx.array(sc, dtype=mx.float32)
                    base_sc = mx.array(float(self.scale), dtype=mx.float32)
                    row_d[TAU_LORA_SCALE] = mx.stack([
                        d_eff * base_sc * mx.array(1.0 - self.tau, dtype=mx.float32),
                        d_eff * base_sc * mx.array(self.tau, dtype=mx.float32),
                    ])
                else:
                    row_d[TAU_LORA_SCALE] = mx.zeros((2,), dtype=mx.float32)
            if per_row:
                rows_g.append(row_d)
                ev(*d1, *d2, *dsh, *da1v, *df1v, *drb, *drl, *dlm,
                   *([d_ls] if d_ls is not None else []),
                   *([row_d[TAU_LORA_SCALE]] if TAU_LORA_SCALE in row_d else []), dh_in[-1], dpre_in[-1])
            else:
                g1 = [a + b for a, b in zip(g1, d1)]
                g2 = [a + b for a, b in zip(g2, d2)]
                g3 = [a + b for a, b in zip(g3, dsh)]
                g_a1_v2 = [a + b for a, b in zip(g_a1_v2, da1v)]
                g_f1_v2 = [a + b for a, b in zip(g_f1_v2, df1v)]
                g_rb = [a + b for a, b in zip(g_rb, drb)]
                g_rl = [a + b for a, b in zip(g_rl, drl)]
                g_lm = [a + b for a, b in zip(g_lm, dlm)]
                if g_ls is not None:
                    g_ls = g_ls + d_ls
                if g_tau is not None:
                    g_tau = g_tau + row_d[TAU_LORA_SCALE]
                ev(*g1, *g2, *g3, *g_a1_v2, *g_f1_v2, *g_rb, *g_rl, *g_lm,
                   *([g_ls] if g_ls is not None else []),
                   *([g_tau] if g_tau is not None else []), dh_in[-1], dpre_in[-1])
            t0 = _tick("bwd_A1vjp", t0)
        if per_row:
            if legacy:
                raise ValueError("per_row needs a site-dict lora")
            return dh_in, dpre_in, rows_g
        grads = {
            **unflat(g1, lora, A1_SITES),
            **unflat(g2, lora, A2_SITES),
            **unflat(g3, lora, SH_SITES),
            **unflat_tensors(g_a1_v2, lora, A1_V2_TENSORS),
            **unflat_tensors(g_f1_v2, lora, F1_V2_TENSORS),
            **({ROUTER_BIAS: g_rb[0]} if nrb else {}),
            **({ROUTER_LORA: (g_rl[0], g_rl[1])} if nrl else {}),
            **({LOOP_MLP: (g_lm[0], g_lm[1], g_lm[2])} if nlm else {}),
            **({LAYERSCALE: g_ls} if g_ls is not None else {}),
            **({INDEXER_WEIGHTS_PROJ: (mx.zeros_like(lora[INDEXER_WEIGHTS_PROJ][0]),
                                       mx.zeros_like(lora[INDEXER_WEIGHTS_PROJ][1]))}
               if INDEXER_WEIGHTS_PROJ in lora else {}),
            **({TAU_LORA_SCALE: g_tau} if g_tau is not None else {}),
        }
        if xlora:  # summed over rows in row order (the per-row fold is the caller's when per_row)
            grads[XEXP] = {e: {p: tuple(sum((xg[r][e][p][i] for r in range(1, n)), xg[0][e][p][i]) for i in (0, 1))
                               for p in XPROJ} for e in xlora}
        if legacy:
            return dh_in, dpre_in, [*grads["wq_a"], *grads["wo_b"]]
        return dh_in, dpre_in, grads

    def _moe_backward(self, slots, xs, ws, cots, xlora=None, *, idxs=None, scale=None):
        """Returns (dx per row, d route-weight per row, xexp grads per row). For an adapted expert the per-expert VJP
        also returns dA/dB of its three projections; they go to that expert's slot of THIS row's grads, so the
        caller's per-row fold stays in row order (bitwise rpp-2 equivalence). An expert a row never routes to gets
        exact zeros in that row's grads."""
        eff_sc = self.scale if scale is None else scale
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
                                eff_sc),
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
