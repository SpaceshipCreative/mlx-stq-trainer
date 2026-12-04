"""Looped core for the boundary-20 trainer: a span of the ratio-1 consumer layers 21-39 runs T times.

Why this span loops cleanly: every layer >= 21 reads the ONE compressed KV that the frozen layers <= 20 wrote (plus its
own 128-row window and the top-512 selection of the latest index source). Re-running a core span changes no KV: a pass
only re-reads it, and an index source inside the core (24, 28, 32, 36) re-selects from the refined state.

Chain for T passes over core [c, e) inside the trained layers (prelude = layers < c, coda = layers >= e):

    h_c = prelude(load_row(entry))                     anchor = (h_c, pre_c)        pass 0: s_0 = core(anchor)
    pass p >= 1:  x_p = Entry_p(anchor_h, s_{p-1})     pre_lag = anchor's pre       s_p = core_p(x_p, pre_c)
    head(coda(s_{T-1}))

Entry_p is the looped-Qwen v2 WorkspaceEntry applied per hyper-connection stream (fp32 inside, rounded once):
    s_hat = rms_match(rms_norm(s), a);  delta = (concat[rms_norm(s), rms_norm(a)] @ A) @ B
    x = a + tanh(gs) * (s_hat - a) + gm * delta              gs, gm: [hc, D] zero-init; A [2D, r], B [r, D] small
With gs = gm = 0 the entry returns the anchor bit for bit (the forward short-circuits to it), so pass p >= 1 repeats pass
0's computation exactly and the loop at init is the model it wraps, bitwise (tests/test_loop.py). dL/dgs != 0 at step 0.

Adapter layouts (spec.lora_mode):
  tied      every visit uses the layer's own (B20) LoRA; the gradient sums over passes (B20 + loop arm)
  separate  passes >= 1 of the core use their own copy of the core LoRA
  stem      the looped-Qwen layout: prelude and pass 0 carry NO adapter and are not trained (T = 1 is the stock model
            bit for bit; the stem is detached, so the backward stops at the entries), passes >= 1 share one core LoRA,
            and the coda LoRA is active only when T > 1. The T = 1 teacher (stock logits) comes free from s_0 through
            the frozen coda (teacher_states).
Pass p >= T_trained reuses the last trained pass's entry (looped-Qwen _clamp_slot: depth extrapolation at eval).

The backward is the manual layer-major chain of block.Layer (per-visit stores keep each visit's routes and selection),
with back-propagation through passes: d s_{p-1} comes from Entry_p's VJP, d anchor sums pass 0's and every entry's
(not in stem mode, where anchor and s_0 are detached).
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import block
from . import stqtrain as T
from .block import Layer
from .hc import final_collapse
from .suffix import row_head_tokens

ENTRY_EPS = 1e-6
ENTRY_NAMES = ("gs", "gm", "a", "b")
ENTRY_NAMES_V2 = ("gs", "a", "b", "h_loop", "norm_s", "norm_a", "pre_beta", "tau_gs_delta")
ENTRY_NAMES_V2_ALL = ("gs", "a", "a_up", "b", "h_loop", "norm_s", "norm_a", "pre_beta", "tau_gs_delta")
LOOP_FORMAT = "exl3-mlx-dsv41-loop-v1"
LOOP_FORMAT_V2 = "exl3-mlx-dsv41-loop-v2"
SUPPORTED_LOOP_FORMATS = (LOOP_FORMAT, LOOP_FORMAT_V2)
DEFAULT_RLT_GS_BIAS = -3.0
DEFAULT_SINKHORN_ITERS = 10
ENTRY_GATE_MODES = ("tanh", "rlt")
R6_DEFAULT_TARGETS = ("wq_a", "wkv", "wo_b", "w1", "w3")
ENTRY_TOKEN_CHUNK = 512
MODES = ("tied", "separate", "stem")

PRESETS = {
    "12m": {
        "loop_version": 2,
        "entry_gate_mode": "rlt",
        "entry_gs_bias": DEFAULT_RLT_GS_BIAS,
        "sinkhorn_iters": DEFAULT_SINKHORN_ITERS,
        "entry_rank": 32,
        "entry_swiglu": False,
        "entry_ortho_inj": False,
        "targets": R6_DEFAULT_TARGETS,
        "lora_ranks": "24-31:8,32-39:24",
        "lora_rank": 16,
        "bora_blocks": 1,
        "pass_split_b": False,
        "loop_mlp_dim": 0,
        "router_bias": True,
        "per_pass_router_bias": True,
        "router_lora_rank": 8,
        "router_pass_split_b": False,
        "iter_adaln": True,
        "mhc_deltas": True,
        "indexer_lora_rank": 8,
        "tau_lora_scale": True,
        "halt_probe": True,
        "use_q_temp": False,
        "use_layerscale_p": False,
        "preset": "12m",
    },
    "41m": {
        "loop_version": 2,
        "entry_gate_mode": "rlt",
        "entry_gs_bias": DEFAULT_RLT_GS_BIAS,
        "sinkhorn_iters": DEFAULT_SINKHORN_ITERS,
        "entry_rank": 64,
        "entry_swiglu": True,
        "entry_ortho_inj": True,
        "targets": R6_DEFAULT_TARGETS,
        "lora_ranks": "24-31:16,32-39:48",
        "lora_rank": 48,
        "bora_blocks": 4,
        "pass_split_b": True,
        "loop_mlp_dim": 64,
        "router_bias": True,
        "per_pass_router_bias": True,
        "router_lora_rank": 24,
        "router_pass_split_b": True,
        "iter_adaln": True,
        "mhc_deltas": True,
        "indexer_lora_rank": 16,
        "tau_lora_scale": True,
        "halt_probe": True,
        "use_q_temp": True,
        "use_layerscale_p": True,
        "preset": "41m",
    },
    "53m": {
        "loop_version": 2,
        "entry_gate_mode": "rlt",
        "entry_gs_bias": DEFAULT_RLT_GS_BIAS,
        "sinkhorn_iters": DEFAULT_SINKHORN_ITERS,
        "entry_rank": 64,
        "entry_swiglu": True,
        "entry_ortho_inj": True,
        "targets": R6_DEFAULT_TARGETS,
        "lora_ranks": "24-31:16,32-39:48",
        "lora_rank": 48,
        "bora_blocks": 4,
        "pass_split_b": True,
        "loop_mlp_dim": 128,
        "router_bias": True,
        "per_pass_router_bias": True,
        "router_lora_rank": 24,
        "router_pass_split_b": True,
        "iter_adaln": True,
        "mhc_deltas": True,
        "indexer_lora_rank": 16,
        "tau_lora_scale": True,
        "halt_probe": True,
        "use_q_temp": True,
        "use_layerscale_p": True,
        "preset": "53m",
    },
}


def preset_spec_kwargs(preset: str) -> dict:
    """Return LoopSpec keyword arguments for a named R6 v2 preset ('12m', '41m', '53m')."""
    p = str(preset).lower().strip()
    if p not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}")
    return dict(PRESETS[p])


_PASS_ROUTER_BIAS_KEY_RE = re.compile(r"^blocks\.(\d+)\.ffn\.gate\.p(\d+)\.router_bias$")
_PASS_ROUTER_BIAS_SITE_RE = re.compile(r"^router_bias_p(\d+)$")
_PASS_Q_TEMP_KEY_RE = re.compile(r"^blocks\.(\d+)\.attn\.p(\d+)\.q_temp$")
_PASS_Q_TEMP_SITE_RE = re.compile(r"^q_temp_p(\d+)$")
_PASS_LAYERSCALE_KEY_RE = re.compile(r"^blocks\.(\d+)\.p(\d+)\.layerscale$")
_PASS_LAYERSCALE_SITE_RE = re.compile(r"^layerscale_p(\d+)$")

_V2_TENSOR_KEY_MAP = (
    (block.ROUTER_BIAS, "ffn.gate.router_bias"),
    (block.ATTN_NORM_DELTA, "attn_norm.delta_weight"),
    (block.FFN_NORM_DELTA, "ffn_norm.delta_weight"),
    (block.MHC_ATTN_BASE_DELTA, "mhc.attn_base_delta"),
    (block.MHC_ATTN_SCALE_DELTA, "mhc.attn_scale_delta"),
    (block.MHC_FFN_BASE_DELTA, "mhc.ffn_base_delta"),
    (block.MHC_FFN_SCALE_DELTA, "mhc.ffn_scale_delta"),
    (block.TAU_LORA_SCALE, "tau_lora_scale"),
)
_V2_PAIR_KEY_MAP = (
    (block.ROUTER_LORA, "ffn.gate"),
    (block.INDEXER_WEIGHTS_PROJ, "attn.indexer.weights_proj"),
)


def parse_targets(raw):
    """Parse a target specification (comma string or iterable) into canonical internal block.SITES names."""
    if raw is None:
        return None
    items = [x.strip() for x in raw.split(",") if x.strip()] if isinstance(raw, str) else [str(x).strip() for x in raw]
    out = []
    for item in items:
        site = T.SITE_OF.get(item, item)
        if site not in block.SITES:
            raise ValueError(f"unknown LoRA target {item!r}; valid targets: {sorted(set(block.SITES) | set(T.SITE_OF))}")
        if site not in out:
            out.append(site)
    return tuple(out)


def parse_lora_ranks(raw):
    """Parse per-layer LoRA ranks ('24-31:8,32-39:24' or dict/pairs) into a sorted tuple of (layer_id, rank) pairs."""
    if not raw:
        return ()
    d = {}
    if isinstance(raw, str):
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                raise ValueError(f"lora_ranks entry {part!r} must have 'span:rank' format")
            span, r_str = part.split(":", 1)
            r = int(r_str.strip())
            if r < 1:
                raise ValueError(f"lora_ranks rank must be >= 1, got {r}")
            span = span.strip()
            if "-" in span:
                lo, hi = (int(x.strip()) for x in span.split("-", 1))
                if hi < lo:
                    raise ValueError(f"invalid lora_ranks span {span!r}")
                for L in range(lo, hi + 1):
                    d[L] = r
            else:
                d[int(span)] = r
    elif isinstance(raw, dict):
        for k, v in raw.items():
            r = int(v)
            if r < 1:
                raise ValueError(f"lora_ranks rank must be >= 1, got {r}")
            d[int(k)] = r
    else:
        for k, v in raw:
            r = int(v)
            if r < 1:
                raise ValueError(f"lora_ranks rank must be >= 1, got {r}")
            d[int(k)] = r
    return tuple(sorted(d.items()))


def parse_layer_ids(layers):
    """Parse layer IDs from '38,39', '38-39', or an iterable of ints -> sorted unique tuple[int, ...]."""
    if not layers:
        return ()
    if isinstance(layers, str):
        out = set()
        for part in layers.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = (int(x.strip()) for x in part.split("-", 1))
                out.update(range(lo, hi + 1))
            else:
                out.add(int(part))
        return tuple(sorted(out))
    return tuple(sorted({int(x) for x in layers}))


# ---------------------------------------------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class LoopSpec:
    core_start: int
    core_end: int  # exclusive
    passes: int = 2  # trained passes (T >= 2)
    lora_mode: str = "tied"  # tied | separate | stem
    entry_rank: int = 64
    seed: int = 4242
    lora_rank: int = 16  # stem mode: default rank of the core / coda LoRA
    loop_version: int = 1
    entry_gate_mode: str | None = None  # None -> "rlt" if loop_version >= 2 else "tanh"
    entry_gs_bias: float = DEFAULT_RLT_GS_BIAS
    sinkhorn_iters: int = DEFAULT_SINKHORN_ITERS
    targets: tuple[str, ...] | None = None
    lora_ranks: tuple[tuple[int, int], ...] = ()
    router_bias: bool = False
    per_pass_router_bias: bool = True
    router_lora_rank: int = 0
    router_lora_scale: float = 1.0
    iter_adaln: bool = False
    mhc_deltas: bool = False
    indexer_lora_rank: int = 0
    tau_lora_scale: bool = False
    halt_probe: bool = False
    entry_swiglu: bool = False
    entry_ortho_inj: bool = False
    bora_blocks: int = 1
    pass_split_b: bool = False
    router_pass_split_b: bool = False
    loop_mlp_dim: int = 0
    use_q_temp: bool = False
    use_layerscale_p: bool = False
    freeze_coda_layers: tuple[int, ...] = ()
    preset: str | None = None

    def __post_init__(self):
        lv = int(self.loop_version)
        mode = self.entry_gate_mode
        if mode is None:
            mode = "rlt" if lv >= 2 else "tanh"
        mode = str(mode).lower()
        if mode not in ENTRY_GATE_MODES:
            raise ValueError(f"entry_gate_mode {mode!r}: one of {ENTRY_GATE_MODES}")
        if mode == "rlt" and lv < 2:
            lv = 2
        object.__setattr__(self, "loop_version", lv)
        object.__setattr__(self, "entry_gate_mode", mode)
        object.__setattr__(self, "entry_gs_bias", float(self.entry_gs_bias))
        object.__setattr__(self, "sinkhorn_iters", int(self.sinkhorn_iters))
        object.__setattr__(self, "targets", parse_targets(self.targets) if self.targets is not None else None)
        object.__setattr__(self, "lora_ranks", parse_lora_ranks(self.lora_ranks))
        object.__setattr__(self, "router_bias", bool(self.router_bias))
        object.__setattr__(self, "per_pass_router_bias", bool(self.per_pass_router_bias))
        object.__setattr__(self, "router_lora_rank", int(self.router_lora_rank))
        object.__setattr__(self, "router_lora_scale", float(self.router_lora_scale))
        object.__setattr__(self, "iter_adaln", bool(self.iter_adaln))
        object.__setattr__(self, "mhc_deltas", bool(self.mhc_deltas))
        object.__setattr__(self, "indexer_lora_rank", int(self.indexer_lora_rank))
        object.__setattr__(self, "tau_lora_scale", bool(self.tau_lora_scale))
        object.__setattr__(self, "halt_probe", bool(self.halt_probe))
        object.__setattr__(self, "entry_swiglu", bool(self.entry_swiglu))
        object.__setattr__(self, "entry_ortho_inj", bool(self.entry_ortho_inj))
        object.__setattr__(self, "bora_blocks", int(self.bora_blocks))
        object.__setattr__(self, "pass_split_b", bool(self.pass_split_b))
        object.__setattr__(self, "router_pass_split_b", bool(self.router_pass_split_b))
        object.__setattr__(self, "loop_mlp_dim", int(self.loop_mlp_dim))
        object.__setattr__(self, "use_q_temp", bool(self.use_q_temp))
        object.__setattr__(self, "use_layerscale_p", bool(self.use_layerscale_p))
        object.__setattr__(self, "freeze_coda_layers", parse_layer_ids(self.freeze_coda_layers))
        object.__setattr__(self, "preset", None if self.preset is None else str(self.preset).lower().strip())

    @property
    def core(self):
        return tuple(range(int(self.core_start), int(self.core_end)))

    @property
    def is_v2(self):
        return int(self.loop_version) >= 2 or self.entry_gate_mode == "rlt"

    @property
    def effective_targets(self):
        return tuple(self.targets) if self.targets is not None else block.SITES

    @property
    def lora_ranks_dict(self):
        return {int(L): int(r) for L, r in self.lora_ranks}

    def rank_for_layer(self, layer_id):
        return self.lora_ranks_dict.get(int(layer_id), int(self.lora_rank))

    @property
    def has_v2_options(self):
        return (
            self.is_v2
            or self.targets is not None
            or bool(self.lora_ranks)
            or self.router_bias
            or self.router_lora_rank > 0
            or self.iter_adaln
            or self.mhc_deltas
            or self.indexer_lora_rank > 0
            or self.tau_lora_scale
            or self.halt_probe
            or self.entry_swiglu
            or self.entry_ortho_inj
            or self.bora_blocks > 1
            or self.pass_split_b
            or self.router_pass_split_b
            or self.loop_mlp_dim > 0
            or self.use_q_temp
            or self.use_layerscale_p
            or bool(self.freeze_coda_layers)
            or self.preset is not None
        )

    def check(self, layers):
        layers = tuple(int(L) for L in layers)
        if self.lora_mode not in MODES:
            raise ValueError(f"lora_mode {self.lora_mode!r}: one of {MODES}")
        if int(self.passes) < 2:
            raise ValueError("a loop trains at least 2 passes")
        if int(self.entry_rank) < 1 or int(self.lora_rank) < 1:
            raise ValueError("entry_rank and lora_rank >= 1")
        if int(self.sinkhorn_iters) < 1:
            raise ValueError("sinkhorn_iters >= 1")
        if int(self.router_lora_rank) < 0 or int(self.indexer_lora_rank) < 0:
            raise ValueError("router_lora_rank and indexer_lora_rank >= 0")
        if int(self.bora_blocks) < 1:
            raise ValueError("bora_blocks >= 1")
        if int(self.loop_mlp_dim) < 0:
            raise ValueError("loop_mlp_dim >= 0")
        if not self.core or any(L not in layers for L in self.core):
            raise ValueError(f"core {self.core_start}..{self.core_end - 1} must lie inside the trained layers {layers}")
        return self

    def active_coda(self, coda):
        frozen = set(self.freeze_coda_layers)
        return tuple(int(L) for L in coda if int(L) not in frozen)

    def split(self, layers):
        layers = tuple(int(L) for L in layers)
        return (tuple(L for L in layers if L < self.core_start), self.core,
                tuple(L for L in layers if L >= self.core_end))

    def to_json(self):
        base = {
            "core_start": int(self.core_start),
            "core_end": int(self.core_end),
            "passes": int(self.passes),
            "lora_mode": self.lora_mode,
            "entry_rank": int(self.entry_rank),
            "seed": int(self.seed),
            "lora_rank": int(self.lora_rank),
        }
        if not self.has_v2_options:
            return base
        base.update({
            "loop_version": int(self.loop_version),
            "entry_gate_mode": self.entry_gate_mode,
            "entry_gs_bias": float(self.entry_gs_bias),
            "sinkhorn_iters": int(self.sinkhorn_iters),
            "targets": list(self.targets) if self.targets is not None else None,
            "lora_ranks": {str(L): int(r) for L, r in self.lora_ranks},
            "router_bias": bool(self.router_bias),
            "per_pass_router_bias": bool(self.per_pass_router_bias),
            "router_lora_rank": int(self.router_lora_rank),
            "router_lora_scale": float(self.router_lora_scale),
            "iter_adaln": bool(self.iter_adaln),
            "mhc_deltas": bool(self.mhc_deltas),
            "indexer_lora_rank": int(self.indexer_lora_rank),
            "tau_lora_scale": bool(self.tau_lora_scale),
            "halt_probe": bool(self.halt_probe),
            "entry_swiglu": bool(self.entry_swiglu),
            "entry_ortho_inj": bool(self.entry_ortho_inj),
            "bora_blocks": int(self.bora_blocks),
            "pass_split_b": bool(self.pass_split_b),
            "router_pass_split_b": bool(self.router_pass_split_b),
            "loop_mlp_dim": int(self.loop_mlp_dim),
            "use_q_temp": bool(self.use_q_temp),
            "use_layerscale_p": bool(self.use_layerscale_p),
            "freeze_coda_layers": list(self.freeze_coda_layers),
            "preset": self.preset,
        })
        return base

    @classmethod
    def from_json(cls, d):
        keys = (
            "core_start", "core_end", "passes", "lora_mode", "entry_rank", "seed", "lora_rank",
            "loop_version", "entry_gate_mode", "entry_gs_bias", "sinkhorn_iters", "targets", "lora_ranks",
            "router_bias", "per_pass_router_bias", "router_lora_rank", "router_lora_scale",
            "iter_adaln", "mhc_deltas", "indexer_lora_rank", "tau_lora_scale", "halt_probe",
            "entry_swiglu", "entry_ortho_inj", "bora_blocks", "pass_split_b", "router_pass_split_b",
            "loop_mlp_dim", "use_q_temp", "use_layerscale_p", "freeze_coda_layers", "preset",
        )
        return cls(**{k: d[k] for k in keys if k in d})


# ---------------------------------------------------------------------------------------------------------------- entry
def _rms(x):
    return mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + ENTRY_EPS)


def sinkhorn_birkhoff(logits, iters: int = DEFAULT_SINKHORN_ITERS, eps: float = 1e-8):
    """Project unconstrained [hc, hc] logits onto the doubly-stochastic Birkhoff polytope (matches spark_ds41)."""
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError(f"sinkhorn_birkhoff expects square 2D [hc, hc] tensor, got {tuple(logits.shape)}")
    x = logits.astype(mx.float32)
    x = mx.exp(x - mx.max(x))
    for _ in range(int(iters)):
        x = x / (mx.sum(x, axis=-1, keepdims=True) + eps)
        x = x / (mx.sum(x, axis=-2, keepdims=True) + eps)
    return x


def entry_apply(anchor, s, gs, gm, a, b, *, entry_gate_mode="tanh", gs_bias=DEFAULT_RLT_GS_BIAS,
                h_loop=None, h_loop_logits=None, sinkhorn_iters=DEFAULT_SINKHORN_ITERS,
                norm_s=None, norm_a=None, tau_gs_delta=None, tau=0.0,
                a_up=None, entry_ortho_inj=False, force_carry=False):
    """Workspace entry per stream: anchor, s [S, hc, D] (bf16) -> [S, hc, D] in anchor's dtype (fp32 inside).
    Supports both v1 (tanh + gm) and v2 (rlt sigmoid + Birkhoff h_loop + norm_s/a + tau_gs_delta + optional
    SwiGLU a_up + optional OrthoInj s_orth), matching spark_ds41/model/loop.py op for op.
    force_carry=True (Anchor-Carry Dropout): overrides the carry gate (alpha or tanh(gs)) to 1.0."""
    af, sf = anchor.astype(mx.float32), s.astype(mx.float32)
    rms_af = _rms(af)
    rms_sf = _rms(sf)
    ns, na = sf / rms_sf, af / rms_af
    if norm_s is not None:
        ns = ns * norm_s.astype(mx.float32)
    if norm_a is not None:
        na = na * norm_a.astype(mx.float32)
    s_hat = ns * (rms_af / _rms(ns))
    if h_loop_logits is not None:
        H = sinkhorn_birkhoff(h_loop_logits, iters=sinkhorn_iters)
        s_mixed = mx.einsum("ij,tjd->tid", H, s_hat)
    elif h_loop is not None:
        s_mixed = mx.einsum("ij,tjd->tid", h_loop.astype(mx.float32), s_hat)
    else:
        s_mixed = s_hat
    cat = mx.concatenate([ns, na], axis=-1)
    if a_up is not None:
        hg = cat @ a.astype(mx.float32)
        hu = cat @ a_up.astype(mx.float32)
        delta = ((hg * mx.sigmoid(hg)) * hu) @ b.astype(mx.float32)
    else:
        delta = (cat @ a.astype(mx.float32)) @ b.astype(mx.float32)
    gs_eff = gs.astype(mx.float32)
    if tau_gs_delta is not None and float(tau) != 0.0:
        gs_eff = gs_eff + float(tau) * tau_gs_delta.astype(mx.float32)
    if entry_gate_mode == "rlt":
        alpha = 1.0 if force_carry else mx.sigmoid(gs_eff + float(gs_bias))
        if entry_ortho_inj:
            proj = mx.sum(s_mixed * af, axis=-1, keepdims=True) / (mx.sum(af * af, axis=-1, keepdims=True) + ENTRY_EPS)
            s_orth = s_mixed - proj * af
            out = af + alpha * s_orth + delta
        else:
            out = af + alpha * (s_mixed - af) + delta
    else:
        if gm is None:
            raise ValueError("entry_gate_mode='tanh' requires gm tensor")
        carry = 1.0 if force_carry else mx.tanh(gs_eff)
        out = af + carry * (s_mixed - af) + gm.astype(mx.float32) * delta
    return out.astype(anchor.dtype)


def entry_pre_apply(anchor_pre, s_pre, pre_beta):
    """Pre-mix residual update: pre_in = (1 - sigmoid(pre_beta)) * anchor_pre + sigmoid(pre_beta) * s_pre."""
    beta = mx.sigmoid(pre_beta.astype(mx.float32))
    return (1.0 - beta) * anchor_pre.astype(mx.float32) + beta * s_pre.astype(mx.float32)


def rms_match(src, ref):
    """src with its RMS over the last axis matched to ref's per row (fp32 in, as the caller casts)."""
    return src * (_rms(ref) / _rms(src))


def loop_cd(final, ref, omega):
    """LoopCD-Hidden (looped-Qwen _apply_loop_cd, arXiv:2610.02185), inference only: the last pass's output pushed omega
    further from a reference pass's, final + omega * (final - ref) in fp32, its RMS matched to final's per (token,
    stream) over the hidden axis, rounded once to final's dtype. sushi's --loopcd-omega (dsv41_model.loopCd) op for op."""
    mf, rf = final.astype(mx.float32), ref.astype(mx.float32)
    return rms_match(mf + float(omega) * (mf - rf), mf).astype(final.dtype)


def loop_cd_pass(omega, ref, passes):
    """The pass (from 0) whose output LoopCD extrapolates from: 0 (ref "first") or passes - 2 ("prev"); None when it is
    off (omega 0 or one pass)."""
    if ref not in ("first", "prev"):
        raise ValueError(f"loop_cd_ref {ref!r}: first | prev")
    if float(omega) == 0.0 or int(passes) < 2:
        return None
    return 0 if ref == "first" else int(passes) - 2


def entry_is_zero(e, *, zero_flag=False):
    if zero_flag:
        return True
    if "gm" in e:
        return not (bool(mx.any(e["gs"] != 0).item()) or bool(mx.any(e["gm"] != 0).item()))
    return False


def _entry_mode(e, entry_gate_mode=None):
    if entry_gate_mode is not None:
        return entry_gate_mode
    return "rlt" if "gm" not in e else "tanh"


def entry_forward(anchor, s, e, *, zero=None, chunk=ENTRY_TOKEN_CHUNK, entry_gate_mode=None,
                  gs_bias=DEFAULT_RLT_GS_BIAS, sinkhorn_iters=DEFAULT_SINKHORN_ITERS, tau=0.0,
                  entry_ortho_inj=False, force_carry=False):
    """Token-chunked entry (every op is per token). zero=True returns the anchor itself (exact identity)."""
    if (not force_carry) and (zero if zero is not None else entry_is_zero(e)):
        return anchor
    mode = _entry_mode(e, entry_gate_mode)
    gm = e.get("gm")
    a_up = e.get("a_up")
    h_loop_logits = e.get("h_loop")
    norm_s = e.get("norm_s")
    norm_a = e.get("norm_a")
    tau_gs_delta = e.get("tau_gs_delta")
    parts = [
        entry_apply(
            anchor[c0:c0 + chunk], s[c0:c0 + chunk], e["gs"], gm, e["a"], e["b"],
            entry_gate_mode=mode, gs_bias=gs_bias, h_loop_logits=h_loop_logits,
            sinkhorn_iters=sinkhorn_iters, norm_s=norm_s, norm_a=norm_a,
            tau_gs_delta=tau_gs_delta, tau=tau, a_up=a_up, entry_ortho_inj=entry_ortho_inj,
            force_carry=force_carry,
        )
        for c0 in range(0, anchor.shape[0], chunk)
    ]
    out = mx.concatenate(parts, axis=0)
    mx.eval(out)
    return out


def entry_pre_forward(anchor_pre, s_pre, e, *, zero=False):
    """Apply pre_beta residual update when present; zero=True returns anchor_pre bitwise untouched."""
    if zero or s_pre is None or "pre_beta" not in e:
        return anchor_pre
    out = entry_pre_apply(anchor_pre, s_pre, e["pre_beta"])
    mx.eval(out)
    return out


def entry_vjp(anchor, s, e, d_out, *, chunk=ENTRY_TOKEN_CHUNK, entry_gate_mode=None,
              gs_bias=DEFAULT_RLT_GS_BIAS, sinkhorn_iters=DEFAULT_SINKHORN_ITERS, tau=0.0,
              entry_ortho_inj=False, force_carry=False):
    """(d anchor, d s, {name: d param fp32}) of entry_apply given d_out (anchor's dtype), token-chunked; the parameter
    grads are summed over chunks in fp32. Differentiates all present v1 or v2 parameters."""
    mode = _entry_mode(e, entry_gate_mode)
    param_keys = [k for k in ("gs", "gm", "a", "a_up", "b", "h_loop", "norm_s", "norm_a", "tau_gs_delta") if k in e]
    p_vals = [e[k] for k in param_keys]
    da_parts, ds_parts, acc = [], [], None
    for c0 in range(0, anchor.shape[0], chunk):
        prim = [anchor[c0:c0 + chunk], s[c0:c0 + chunk], *p_vals]

        def _f(a_, s_, *ps):
            pm = dict(zip(param_keys, ps))
            return entry_apply(
                a_, s_, pm["gs"], pm.get("gm"), pm["a"], pm["b"],
                entry_gate_mode=mode, gs_bias=gs_bias,
                h_loop_logits=pm.get("h_loop"), sinkhorn_iters=sinkhorn_iters,
                norm_s=pm.get("norm_s"), norm_a=pm.get("norm_a"),
                tau_gs_delta=pm.get("tau_gs_delta"), tau=tau,
                a_up=pm.get("a_up"), entry_ortho_inj=entry_ortho_inj,
                force_carry=force_carry,
            )

        _, g = mx.vjp(_f, prim, [d_out[c0:c0 + chunk]])
        mx.eval(*g)
        da_parts.append(g[0])
        ds_parts.append(g[1])
        pg = [x.astype(mx.float32) for x in g[2:]]
        acc = pg if acc is None else [x + y for x, y in zip(acc, pg)]
    mx.eval(*acc)
    gp = dict(zip(param_keys, acc))
    if "pre_beta" in e:
        gp["pre_beta"] = mx.zeros(e["pre_beta"].shape, dtype=mx.float32)
    return mx.concatenate(da_parts, axis=0), mx.concatenate(ds_parts, axis=0), gp


def entry_pre_vjp(anchor_pre, s_pre, pre_beta, d_pre_out):
    """(d anchor_pre, d s_pre, d pre_beta) fp32 of entry_pre_apply."""
    _, (da, ds, dpb) = mx.vjp(entry_pre_apply, [anchor_pre, s_pre, pre_beta], [d_pre_out.astype(mx.float32)])
    mx.eval(da, ds, dpb)
    return da.astype(mx.float32), ds.astype(mx.float32), dpb.astype(mx.float32)


def _site_prefix(layer, site):
    return T.adapter_key(layer, site, "a")[:-len(".lora_a")]


def _bora_eye(bora_blocks, rank):
    eye = np.eye(int(bora_blocks), dtype=np.float32)[:, :, None]
    return np.broadcast_to(eye, (int(bora_blocks), int(bora_blocks), int(rank))).copy()


# ---------------------------------------------------------------------------------------------------------------- params
def init_lora_any(weights, layers, sites, rank, seed, *, lora_ranks=None, bora_blocks=1, pass_split_b=False, passes=2):
    """stqtrain.init_lora's contract (A ~ U(+-1/sqrt(in)), B = 0, numpy PCG64(seed) in (layer, site, group) order) with
    the wo_a group count read from the weights (stqtrain assumes the release's 8), optional per-layer ranks, optional
    BoRA block-diagonal mixing (bora_blocks > 1), and optional pass-split B_p (HydraLoRA)."""
    g = np.random.default_rng(int(seed))
    ranks_map = dict(lora_ranks) if lora_ranks else {}
    b_blk = int(bora_blocks)
    out = {}
    for L in layers:
        W, d = weights[L], {}
        r_L = int(ranks_map.get(int(L), rank))
        for s in block.SITES:
            if s not in sites:
                continue
            if s == "wo_a":
                din, dout = W.wo_a[0].m.shape
                a = np.stack([g.uniform(-1, 1, (din, r_L)).astype(np.float32) / np.float32(math.sqrt(din))
                              for _ in range(len(W.wo_a))])
                d[s] = (mx.array(a), mx.zeros((len(W.wo_a), r_L, dout), dtype=mx.float32))
            else:
                din, dout = getattr(W, s).m.shape
                if b_blk > 1 and (din % b_blk != 0 or dout % b_blk != 0):
                    raise ValueError(f"layer {L} site {s} ({din}x{dout}) not divisible by bora_blocks={b_blk}")
                a = g.uniform(-1, 1, (din, r_L)).astype(np.float32) / np.float32(math.sqrt(din))
                if pass_split_b:
                    entry = {
                        "a": mx.array(a),
                        "b": {q: mx.zeros((r_L, dout), dtype=mx.float32) for q in range(1, int(passes))},
                    }
                    if b_blk > 1:
                        entry["sigma"] = {q: mx.array(_bora_eye(b_blk, r_L)) for q in range(1, int(passes))}
                    d[s] = entry
                elif b_blk > 1:
                    d[s] = (mx.array(a), mx.zeros((r_L, dout), dtype=mx.float32), mx.array(_bora_eye(b_blk, r_L)))
                else:
                    d[s] = (mx.array(a), mx.zeros((r_L, dout), dtype=mx.float32))
        out[L] = d
    return out


def _init_v2_layer_hooks(weights, layers, spec, *, is_core, seed):
    """Initialize optional v2 per-layer trainable parameters (all zero-init except LoRA A / LoopSwiGLU gate&up)."""
    g = np.random.default_rng(int(seed))
    out = {}
    for L in layers:
        W = weights[L]
        d = {}
        n_exp = int(W.gate.weight.shape[0])
        hidden = int(W.attn_norm.shape[0])
        if spec.router_bias:
            if is_core and spec.per_pass_router_bias:
                for q in range(1, int(spec.passes)):
                    d[f"router_bias_p{q}"] = mx.zeros((n_exp,), dtype=mx.float32)
            else:
                d[block.ROUTER_BIAS] = mx.zeros((n_exp,), dtype=mx.float32)
        if is_core and spec.router_lora_rank > 0:
            rg = int(spec.router_lora_rank)
            a = g.uniform(-1, 1, (hidden, rg)).astype(np.float32) / np.float32(math.sqrt(hidden))
            if spec.router_pass_split_b:
                d[block.ROUTER_LORA] = {
                    "a": mx.array(a),
                    "b": {q: mx.zeros((rg, n_exp), dtype=mx.float32) for q in range(1, int(spec.passes))},
                }
            else:
                d[block.ROUTER_LORA] = (mx.array(a), mx.zeros((rg, n_exp), dtype=mx.float32))
        if spec.iter_adaln:
            d[block.ATTN_NORM_DELTA] = mx.zeros((hidden,), dtype=mx.float32)
            d[block.FFN_NORM_DELTA] = mx.zeros((hidden,), dtype=mx.float32)
        if spec.mhc_deltas:
            mixes = int(W.hc_attn.bias.shape[0])
            sc_n = int(W.hc_attn.scale.shape[0])
            d[block.MHC_ATTN_BASE_DELTA] = mx.zeros((mixes,), dtype=mx.float32)
            d[block.MHC_ATTN_SCALE_DELTA] = mx.zeros((sc_n,), dtype=mx.float32)
            d[block.MHC_FFN_BASE_DELTA] = mx.zeros((mixes,), dtype=mx.float32)
            d[block.MHC_FFN_SCALE_DELTA] = mx.zeros((sc_n,), dtype=mx.float32)
        if is_core and spec.indexer_lora_rank > 0 and getattr(W, "index_source", False):
            ri = int(spec.indexer_lora_rank)
            h_idx = int(W.idx_w.shape[0])
            a = g.uniform(-1, 1, (hidden, ri)).astype(np.float32) / np.float32(math.sqrt(hidden))
            d[block.INDEXER_WEIGHTS_PROJ] = (mx.array(a), mx.zeros((ri, h_idx), dtype=mx.float32))
        if is_core and spec.tau_lora_scale:
            d[block.TAU_LORA_SCALE] = mx.zeros((2,), dtype=mx.float32)
        if is_core and spec.loop_mlp_dim > 0:
            d_mid = int(spec.loop_mlp_dim)
            wg = (g.standard_normal((hidden, d_mid)) / math.sqrt(hidden)).astype(np.float32)
            wu = (g.standard_normal((hidden, d_mid)) / math.sqrt(hidden)).astype(np.float32)
            wd = np.zeros((d_mid, hidden), dtype=np.float32)
            d[block.LOOP_MLP] = (mx.array(wg), mx.array(wu), mx.array(wd))
        if is_core and spec.use_q_temp:
            num_heads = int(W.config["num_attention_heads"])
            for q in range(1, int(spec.passes)):
                d[f"q_temp_p{q}"] = mx.zeros((num_heads,), dtype=mx.float32)
        if is_core and spec.use_layerscale_p:
            for q in range(1, int(spec.passes)):
                d[f"layerscale_p{q}"] = mx.zeros((2,), dtype=mx.float32)
        out[L] = d
    return out


def init_loop(spec, lora, hidden, hc_mult=4, *, weights=None, coda=(), sites=None):
    """Fresh loop parameters from numpy PCG64(spec.seed) (B20's own init draw is untouched).
    v1 (entry_gate_mode='tanh'): per extra pass q, gs = gm = 0 [hc, D], A ~ N(0, 1/(2D)) [2D, r], B ~ N(0, 1e-6) [r, D].
    v2 (entry_gate_mode='rlt'): per extra pass q, gs = 0 [hc, D], A ~ N(0, 1/(2D)) [2D, r], optional A_up ~ N(0, 1/(2D)),
      B = 0 [r, D] (no gm), h_loop = 4*I [hc, hc], norm_s = norm_a = 1 [D], pre_beta = -4 [hc], tau_gs_delta = 0 [hc, D].
    stem: core_lora + coda_lora (with optional per-layer ranks, arbitrary target subsets, BoRA, pass-split B_p,
      LoopSwiGLU, Q-Temp, LayerScale_p, v2 layer hooks, and HaltProbe)."""
    g = np.random.default_rng(int(spec.seed))
    r = int(spec.entry_rank)
    entry = {}
    for q in range(1, int(spec.passes)):
        a = (g.standard_normal((2 * hidden, r)) / math.sqrt(2 * hidden)).astype(np.float32)
        if spec.is_v2:
            eq = {
                "gs": mx.zeros((hc_mult, hidden), dtype=mx.float32),
                "a": mx.array(a),
                "b": mx.zeros((r, hidden), dtype=mx.float32),
                "h_loop": mx.array((4.0 * np.eye(hc_mult, dtype=np.float32))),
                "norm_s": mx.ones((hidden,), dtype=mx.float32),
                "norm_a": mx.ones((hidden,), dtype=mx.float32),
                "pre_beta": mx.full((hc_mult,), -4.0, dtype=mx.float32),
                "tau_gs_delta": mx.zeros((hc_mult, hidden), dtype=mx.float32),
            }
            if spec.entry_swiglu:
                a_up = (g.standard_normal((2 * hidden, r)) / math.sqrt(2 * hidden)).astype(np.float32)
                eq["a_up"] = mx.array(a_up)
            entry[q] = eq
        else:
            b = (g.standard_normal((r, hidden)) * 1e-3).astype(np.float32)
            entry[q] = {"gs": mx.zeros((hc_mult, hidden), dtype=mx.float32),
                        "gm": mx.zeros((hc_mult, hidden), dtype=mx.float32), "a": mx.array(a), "b": mx.array(b)}
    loop = {"entry": entry}
    if spec.lora_mode == "separate":
        loop["lora"] = {q: {L: {s: tuple(mx.array(np.array(x)) for x in ab) for s, ab in lora[L].items()}
                            for L in spec.core} for q in range(1, int(spec.passes))}
    if spec.lora_mode == "stem":
        if weights is None:
            raise ValueError("stem mode needs the layer weights to size its LoRA")
        eff_sites = spec.effective_targets if sites is None else parse_targets(sites)
        ranks_map = spec.lora_ranks_dict
        coda_active = spec.active_coda(coda)
        core_l = init_lora_any(weights, spec.core, eff_sites, int(spec.lora_rank), int(spec.seed) + 1,
                               lora_ranks=ranks_map, bora_blocks=int(spec.bora_blocks),
                               pass_split_b=bool(spec.pass_split_b), passes=int(spec.passes))
        coda_l = init_lora_any(weights, coda_active, eff_sites, int(spec.lora_rank), int(spec.seed) + 2,
                               lora_ranks=ranks_map, bora_blocks=int(spec.bora_blocks),
                               pass_split_b=False, passes=int(spec.passes))
        if spec.has_v2_options:
            core_v2 = _init_v2_layer_hooks(weights, spec.core, spec, is_core=True, seed=int(spec.seed) + 3)
            coda_v2 = _init_v2_layer_hooks(weights, coda_active, spec, is_core=False, seed=int(spec.seed) + 4)
            for L in spec.core:
                core_l[L].update(core_v2[L])
            for L in coda_active:
                coda_l[L].update(coda_v2[L])
        loop["core_lora"] = core_l
        loop["coda_lora"] = coda_l
    if spec.halt_probe:
        loop["halt"] = {
            "proj_w": mx.zeros((hidden, 1), dtype=mx.float32),
            "proj_b": mx.zeros((1,), dtype=mx.float32),
        }
    return loop


def loop_layer_to_tensors(layer_map):
    """{layer: {site: ...}} -> {blocks.{L}.* : fp32 numpy} supporting standard LoRA sites, BoRA, pass-split B_p,
    xexp, LoopSwiGLU, Q-Temp, LayerScale_p, and all v2 layer hooks."""
    out = {}
    tensor_key_of = dict(_V2_TENSOR_KEY_MAP)
    pair_key_of = dict(_V2_PAIR_KEY_MAP)
    for L, d in (layer_map or {}).items():
        std = {}
        for s, v in d.items():
            if s in block.SITES:
                if isinstance(v, dict):
                    pfx = _site_prefix(L, s)
                    out[f"{pfx}.lora_a"] = np.array(v["a"], np.float32)
                    for q, bq in sorted(v["b"].items()):
                        out[f"{pfx}.p{int(q)}.lora_b"] = np.array(bq, np.float32)
                    for q, sq in sorted((v.get("sigma") or {}).items()):
                        out[f"{pfx}.p{int(q)}.bora_sigma"] = np.array(sq, np.float32)
                elif len(v) == 3:
                    pfx = _site_prefix(L, s)
                    out[f"{pfx}.lora_a"] = np.array(v[0], np.float32)
                    out[f"{pfx}.lora_b"] = np.array(v[1], np.float32)
                    out[f"{pfx}.bora_sigma"] = np.array(v[2], np.float32)
                else:
                    std[s] = v
            elif s == block.XEXP or s == T.COMP:
                std[s] = v
            elif s in pair_key_of:
                sub = pair_key_of[s]
                if isinstance(v, dict):
                    out[f"blocks.{L}.{sub}.lora_a"] = np.array(v["a"], np.float32)
                    for q, bq in sorted(v["b"].items()):
                        out[f"blocks.{L}.{sub}.p{int(q)}.lora_b"] = np.array(bq, np.float32)
                else:
                    out[f"blocks.{L}.{sub}.lora_a"] = np.array(v[0], np.float32)
                    out[f"blocks.{L}.{sub}.lora_b"] = np.array(v[1], np.float32)
            elif s == block.LOOP_MLP:
                out[f"blocks.{L}.loop_mlp.w_gate"] = np.array(v[0], np.float32)
                out[f"blocks.{L}.loop_mlp.w_up"] = np.array(v[1], np.float32)
                out[f"blocks.{L}.loop_mlp.w_down"] = np.array(v[2], np.float32)
            elif s in tensor_key_of:
                out[f"blocks.{L}.{tensor_key_of[s]}"] = np.array(v, np.float32)
            else:
                m = _PASS_ROUTER_BIAS_SITE_RE.match(s)
                if m is not None:
                    out[f"blocks.{L}.ffn.gate.p{int(m.group(1))}.router_bias"] = np.array(v, np.float32)
                    continue
                m = _PASS_Q_TEMP_SITE_RE.match(s)
                if m is not None:
                    out[f"blocks.{L}.attn.p{int(m.group(1))}.q_temp"] = np.array(v, np.float32)
                    continue
                m = _PASS_LAYERSCALE_SITE_RE.match(s)
                if m is not None:
                    out[f"blocks.{L}.p{int(m.group(1))}.layerscale"] = np.array(v, np.float32)
                    continue
                raise ValueError(f"unknown layer adapter site {s!r} on layer {L}")
        if std:
            out.update(T.lora_to_tensors({L: std}))
    return out


def loop_to_tensors(loop):
    """{flat key: fp32 numpy}: loop.entry.p<q>.<...>, (separate) loop.p<q>.<adapter key>, (stem)
    loop.core.<adapter key> / loop.coda.<adapter key>, optional loop.halt.proj_{w,b}."""
    out = {}
    for q, e in loop["entry"].items():
        keys = ENTRY_NAMES if "gm" in e else tuple(k for k in ENTRY_NAMES_V2_ALL if k in e)
        for k in keys:
            out[f"loop.entry.p{int(q)}.{k}"] = np.array(e[k], np.float32)
    for q, d in (loop.get("lora") or {}).items():
        for k, v in loop_layer_to_tensors(d).items():
            out[f"loop.p{int(q)}.{k}"] = v
    for part in ("core", "coda"):
        for k, v in loop_layer_to_tensors(loop.get(f"{part}_lora") or {}).items():
            out[f"loop.{part}.{k}"] = v
    if loop.get("halt"):
        out["loop.halt.proj_w"] = np.array(loop["halt"]["proj_w"], np.float32)
        out["loop.halt.proj_b"] = np.array(loop["halt"]["proj_b"], np.float32)
    return out


def _collect_pass_keys(tensors, prefix, suffix):
    """Find all `{prefix}.p{q}.{suffix}` keys in tensors -> {int(q): mx.array}."""
    out = {}
    head = f"{prefix}.p"
    tail = f".{suffix}"
    for k, v in tensors.items():
        if k.startswith(head) and k.endswith(tail):
            mid = k[len(head):-len(tail)]
            if mid.isdigit():
                out[int(mid)] = mx.array(v)
    return out


def lora_from_flat(tensors, layers):
    """{adapter key: array} -> {L: {site: ...}} for attention + shared-expert LoRA/BoRA/pass-split sites and v2 hooks."""
    out = {}
    for L in layers:
        d = {}
        for s in block.SITES:
            if s == "wo_a":
                pre = f"blocks.{L}.attn.linears.wo_a.g"
                gs = sorted({int(k[len(pre):].split(".")[0]) for k in tensors if k.startswith(pre)})
                if gs:
                    d[s] = (mx.array(np.stack([tensors[T.adapter_key(L, s, "a", g)] for g in gs])),
                            mx.array(np.stack([tensors[T.adapter_key(L, s, "b", g)] for g in gs])))
            else:
                ka = T.adapter_key(L, s, "a")
                if ka in tensors:
                    pfx = _site_prefix(L, s)
                    kb = f"{pfx}.lora_b"
                    if kb in tensors:
                        ksig = f"{pfx}.bora_sigma"
                        if ksig in tensors:
                            d[s] = (mx.array(tensors[ka]), mx.array(tensors[kb]), mx.array(tensors[ksig]))
                        else:
                            d[s] = (mx.array(tensors[ka]), mx.array(tensors[kb]))
                    else:
                        b_map = _collect_pass_keys(tensors, pfx, "lora_b")
                        if b_map:
                            entry = {"a": mx.array(tensors[ka]), "b": b_map}
                            s_map = _collect_pass_keys(tensors, pfx, "bora_sigma")
                            if s_map:
                                entry["sigma"] = s_map
                            d[s] = entry
        for s, sub in _V2_PAIR_KEY_MAP:
            pfx = f"blocks.{L}.{sub}"
            ka, kb = f"{pfx}.lora_a", f"{pfx}.lora_b"
            if ka in tensors and kb in tensors:
                d[s] = (mx.array(tensors[ka]), mx.array(tensors[kb]))
            elif ka in tensors:
                b_map = _collect_pass_keys(tensors, pfx, "lora_b")
                if b_map:
                    d[s] = {"a": mx.array(tensors[ka]), "b": b_map}
        kg = f"blocks.{L}.loop_mlp.w_gate"
        if kg in tensors:
            d[block.LOOP_MLP] = (
                mx.array(tensors[kg]),
                mx.array(tensors[f"blocks.{L}.loop_mlp.w_up"]),
                mx.array(tensors[f"blocks.{L}.loop_mlp.w_down"]),
            )
        for s, sub in _V2_TENSOR_KEY_MAP:
            k = f"blocks.{L}.{sub}"
            if k in tensors:
                d[s] = mx.array(tensors[k])
        for k, v in tensors.items():
            m = _PASS_ROUTER_BIAS_KEY_RE.match(k)
            if m is not None and int(m.group(1)) == int(L):
                d[f"router_bias_p{int(m.group(2))}"] = mx.array(v)
                continue
            m = _PASS_Q_TEMP_KEY_RE.match(k)
            if m is not None and int(m.group(1)) == int(L):
                d[f"q_temp_p{int(m.group(2))}"] = mx.array(v)
                continue
            m = _PASS_LAYERSCALE_KEY_RE.match(k)
            if m is not None and int(m.group(1)) == int(L):
                d[f"layerscale_p{int(m.group(2))}"] = mx.array(v)
        out[L] = d
    return out


def _layers_of(keys):
    return sorted({int(k.split(".")[1]) for k in keys if k.startswith("blocks.")})


def tensors_to_loop(tensors, spec, sites=None):
    """Inverse of loop_to_tensors for `spec`; refuses a missing or extra tensor."""
    entry = {}
    for q in range(1, int(spec.passes)):
        if spec.is_v2:
            e = {}
            for k in ("gs", "a", "b"):
                e[k] = mx.array(tensors[f"loop.entry.p{q}.{k}"])
            for k in ("a_up", "h_loop", "norm_s", "norm_a", "pre_beta", "tau_gs_delta"):
                fk = f"loop.entry.p{q}.{k}"
                if fk in tensors:
                    e[k] = mx.array(tensors[fk])
            entry[q] = e
        else:
            entry[q] = {k: mx.array(tensors[f"loop.entry.p{q}.{k}"]) for k in ENTRY_NAMES}
    loop = {"entry": entry}
    if spec.lora_mode == "separate":
        loop["lora"] = {}
        for q in range(1, int(spec.passes)):
            pre = f"loop.p{q}."
            sub = {k[len(pre):]: v for k, v in tensors.items() if k.startswith(pre)}
            loop["lora"][q] = lora_from_flat(sub, spec.core)
    if spec.lora_mode == "stem":
        for part in ("core", "coda"):
            pre = f"loop.{part}."
            sub = {k[len(pre):]: v for k, v in tensors.items() if k.startswith(pre)}
            loop[f"{part}_lora"] = lora_from_flat(sub, spec.core if part == "core" else _layers_of(sub))
    if "loop.halt.proj_w" in tensors or "loop.halt.proj_b" in tensors:
        loop["halt"] = {
            "proj_w": mx.array(tensors["loop.halt.proj_w"]),
            "proj_b": mx.array(tensors["loop.halt.proj_b"]),
        }
    if set(loop_to_tensors(loop)) != set(tensors):
        raise ValueError(f"loop tensors do not match spec {spec}: extra/missing "
                         f"{sorted(set(tensors) ^ set(loop_to_tensors(loop)))[:6]}")
    return loop


def is_loop_key(k):
    return k.startswith("loop.")


def is_gate_key(k):
    """The 1-D-like gate/norm/mix entry parameters (no weight decay, gate lr)."""
    return k.startswith("loop.entry.") and k.rsplit(".", 1)[-1] in (
        "gs", "gm", "h_loop", "norm_s", "norm_a", "pre_beta", "tau_gs_delta",
    )


def is_router_or_adaln_key(k):
    """Per-layer v2 zero-WD hooks (router_bias, IterAdaLN, mHC deltas, tau_lora_scale, q_temp, layerscale,
    bora_sigma, halt probe)."""
    return (
        k.endswith(".router_bias")
        or k.endswith(".delta_weight")
        or ".mhc." in k
        or k.endswith(".tau_lora_scale")
        or k.endswith(".q_temp")
        or k.endswith(".layerscale")
        or k.endswith(".bora_sigma")
        or k.startswith("loop.halt.")
    )


def is_no_wd_key(k):
    return is_gate_key(k) or is_router_or_adaln_key(k)


def is_lora_b_key(k):
    return k.endswith(".lora_b")


def is_muon_2d_key(k, arr):
    """True for 2D matrix weights updated with LoRA-Muon / Muon (LoRA A/B, WorkspaceEntry A/A_up/B, LoopSwiGLU)."""
    if arr.ndim != 2 or is_no_wd_key(k):
        return False
    if k.endswith(".lora_a") or k.endswith(".lora_b"):
        return True
    if k.endswith(".loop_mlp.w_gate") or k.endswith(".loop_mlp.w_up") or k.endswith(".loop_mlp.w_down"):
        return True
    if k.startswith("loop.entry.") and k.rsplit(".", 1)[-1] in ("a", "a_up", "b"):
        return True
    return False


def entry_stats(loop):
    out = {}
    for q, e in loop["entry"].items():
        gs = np.array(e["gs"], np.float32)
        st = {
            "gs_absmax": float(np.abs(gs).max()),
            "gs_mean_abs": float(np.abs(gs).mean()),
            "b_norm": float(np.linalg.norm(np.array(e["b"], np.float32))),
        }
        if "gm" in e:
            gm = np.array(e["gm"], np.float32)
            st["gm_absmax"] = float(np.abs(gm).max())
            st["gm_mean_abs"] = float(np.abs(gm).mean())
        else:
            if "tau_gs_delta" in e:
                tg = np.array(e["tau_gs_delta"], np.float32)
                st["tau_gs_absmax"] = float(np.abs(tg).max())
            if "pre_beta" in e:
                pb = np.array(e["pre_beta"], np.float32)
                st["pre_beta_mean"] = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(pb, -40.0, 40.0)))))
            if "h_loop" in e:
                H = np.array(sinkhorn_birkhoff(e["h_loop"]), np.float32)
                st["h_loop_diag"] = float(np.mean(np.diag(H)))
        out[f"p{q}"] = st
    return out


def save_loop(directory, spec, loop, *, training=None):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=False)
    tensors = loop_to_tensors(loop)
    for k, t in tensors.items():
        if not np.isfinite(t).all():
            raise ValueError(f"{k}: loop tensors must be finite")
    sha = T.save_tensors(tensors, d / "loop.safetensors")
    fmt = LOOP_FORMAT_V2 if spec.is_v2 else LOOP_FORMAT
    entry_desc = (
        "per hc stream (v2 rlt): x = a + sigmoid(gs + gs_bias + tau*tau_gs_delta) * (H_loop @ s_hat - a) + "
        "(concat[ns, na] @ A @ B); pre_in = (1 - sigmoid(pre_beta)) * a_pre + sigmoid(pre_beta) * s_pre"
        if spec.is_v2
        else "per hc stream: x = a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + gm * (concat[rms_norm(s), "
             "rms_norm(a)] @ A @ B); pre_lag of every pass = the anchor's"
    )
    cfg = {"format": fmt, "loop_sha256": sha, "spec": spec.to_json(), "training": training or {},
           "entry": entry_desc, "pass_lora": spec.lora_mode}
    (d / "loop_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


def load_loop(directory, sites=None):
    d = Path(directory)
    cfg = json.loads((d / "loop_config.json").read_text())
    if cfg.get("format") not in SUPPORTED_LOOP_FORMATS:
        raise ValueError(f"{d}: format {cfg.get('format')} not in {SUPPORTED_LOOP_FORMATS}")
    if T.file_sha256(d / "loop.safetensors") != cfg["loop_sha256"]:
        raise ValueError(f"{d}: loop.safetensors sha256 mismatch")
    spec = LoopSpec.from_json(cfg["spec"])
    return spec, tensors_to_loop(T.load_tensors(d / "loop.safetensors"), spec, sites)


def zero_loop(loop):
    """The same structure with the entry gates at zero (references / ablations)."""
    out = dict(loop)
    ent = {}
    is_v2 = False
    for q, e in loop["entry"].items():
        if "gm" in e:
            ent[q] = dict(e, gs=mx.zeros(e["gs"].shape, dtype=mx.float32),
                          gm=mx.zeros(e["gm"].shape, dtype=mx.float32))
        else:
            is_v2 = True
            ne = dict(e, gs=mx.zeros(e["gs"].shape, dtype=mx.float32),
                      b=mx.zeros(e["b"].shape, dtype=mx.float32))
            if "tau_gs_delta" in e:
                ne["tau_gs_delta"] = mx.zeros(e["tau_gs_delta"].shape, dtype=mx.float32)
            ent[q] = ne
    out["entry"] = ent
    if is_v2:
        out["_zero_entries"] = True
    return out


def anchor_only_loop(loop):
    """The entries with the looped state cut out: gs off (0 for tanh, -100 for rlt) and the state half of the mixer
    (a[:D], and a_up[:D] when SwiGLU is enabled) = 0, keeping the anchor half a[D:] and b."""
    out = dict(loop)
    out.pop("_zero_entries", None)
    ent = {}
    for q, e in loop["entry"].items():
        a = e["a"]
        d = a.shape[0] // 2
        a_anc = mx.concatenate([mx.zeros((d, a.shape[1]), dtype=a.dtype), a[d:]], axis=0)
        if "gm" in e:
            ent[q] = dict(e, gs=mx.zeros(e["gs"].shape, dtype=mx.float32), a=a_anc)
        else:
            ne = dict(e, gs=mx.full(e["gs"].shape, -100.0, dtype=mx.float32), a=a_anc)
            if "a_up" in e:
                au = e["a_up"]
                ne["a_up"] = mx.concatenate([mx.zeros((d, au.shape[1]), dtype=au.dtype), au[d:]], axis=0)
            if "tau_gs_delta" in e:
                ne["tau_gs_delta"] = mx.zeros(e["tau_gs_delta"].shape, dtype=mx.float32)
            if "pre_beta" in e:
                ne["pre_beta"] = mx.full(e["pre_beta"].shape, -100.0, dtype=mx.float32)
            ent[q] = ne
    out["entry"] = ent
    return out


# ---------------------------------------------------------------------------------------------------------------- optimizer
def cosine_lr(step, steps, warmup_frac=0.05, min_ratio=0.1):
    """looped-Qwen train_loop.lr_at: linear warmup over warmup_frac of the steps, then cosine to min_ratio."""
    w = max(1, int(steps * warmup_frac))
    if step < w:
        return (step + 1) / w
    t = (step - w) / max(1, steps - w)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


def clip_and_adam_groups(params, grads_sum, n_div, opt, *, lr_of, group_of=None, wd_of=None,
                         frozen_of=None, step_of=None, clip=1.0, clip_of=None,
                         b1=0.9, b2=0.999, eps=1e-8):
    """T.clip_and_adam with a per-key learning rate (lr_of(key)), optional per-group clipping (group_of(key) ->
    hashable; None = one global norm), optional decoupled weight decay (wd_of(key), AdamW), optional frozen_of(key)
    (skip param/grad/moment updates), and optional step_of(key, t) for per-group bias-correction step."""
    keys = sorted(params)
    frozen = (lambda k: False) if frozen_of is None else frozen_of
    active_keys = [k for k in keys if not frozen(k)]
    g = {k: (grads_sum[k] / np.float32(n_div)).astype(np.float32) for k in active_keys}
    if not all(np.isfinite(g[k]).all() for k in active_keys):
        raise FloatingPointError("non-finite gradient; optimizer not updated")
    raw = dict(g)
    total = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in active_keys))
    grp = (lambda k: None) if group_of is None else group_of
    scales, group_norms = {}, {}
    for gk in sorted({grp(k) for k in active_keys}, key=str):
        ks = [k for k in active_keys if grp(k) == gk]
        norm = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in ks))
        group_norms[str(gk)] = norm
        c_max = float(clip_of(gk)) if clip_of is not None else float(clip)
        scales[gk] = min(c_max / (norm + 1e-6), 1.0)
        if scales[gk] < 1.0:
            for k in ks:
                g[k] = (g[k] * np.float32(scales[gk])).astype(np.float32)
    scale = scales.get(False, scales.get(None, 1.0))
    t = opt["t"] + 1
    new = {}
    for k in keys:
        if frozen(k):
            new[k] = params[k].copy()
            continue
        tk = max(1, int(step_of(k, t))) if step_of is not None else t
        c1 = np.float32(lr_of(k)) / (np.float32(1) - np.float32(b1) ** np.float32(tk))
        c2 = np.float32(1) / np.sqrt(np.float32(1) - np.float32(b2) ** np.float32(tk))
        m = opt["m"][k] * np.float32(b1) + np.float32(1 - b1) * g[k]
        v = opt["v"][k] * np.float32(b2) + np.float32(1 - b2) * (g[k] * g[k])
        opt["m"][k], opt["v"][k] = m.astype(np.float32), v.astype(np.float32)
        new[k] = (params[k] - (c1 * m) / (np.sqrt(v) * c2 + np.float32(eps))).astype(np.float32)
        wd = 0.0 if wd_of is None else float(wd_of(k))
        if wd > 0:
            new[k] = (new[k] - np.float32(lr_of(k) * wd) * params[k]).astype(np.float32)
        if not np.isfinite(new[k]).all():
            raise FloatingPointError(f"non-finite updated parameter {k}")
    opt["t"] = t
    sq = {is_l: math.sqrt(sum(float(np.sum(raw[k] * raw[k], dtype=np.float32)) for k in active_keys
                              if is_loop_key(k) == is_l))
          for is_l in (False, True)}
    return new, opt, {"grad_norm": total, "clip_scale": scale, "clip_scale_loop": scales.get(True),
                      "grad_norm_lora": sq[False], "grad_norm_loop": sq[True],
                      "group_grad_norms": group_norms,
                      "group_clip_scales": {str(k): v for k, v in scales.items()}}


def newton_schulz5(G, steps: int = 5, eps: float = 1e-7):
    """Quintic Newton-Schulz orthogonalization in MLX: approximates U V^T from SVD(G) = U S V^T."""
    x = G if isinstance(G, mx.array) else mx.array(np.asarray(G, dtype=np.float32))
    x = x.astype(mx.float32)
    if x.ndim != 2:
        raise ValueError(f"newton_schulz5 expects a 2D matrix, got shape {tuple(x.shape)}")
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = mx.sqrt(mx.sum(x * x)) + float(eps)
    x = x / norm
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(int(steps)):
        A = x @ x.T
        B = b * A + c * (A @ A)
        x = a * x + B @ x
    if transposed:
        x = x.T
    return x


def _lora_pair_base(k: str) -> str | None:
    """Return the shared prefix for a LoRA A/B key (handling both `.lora_b` and `.p{q}.lora_b`)."""
    if k.endswith(".lora_a"):
        return k[:-len(".lora_a")]
    if k.endswith(".lora_b"):
        stem = k[:-len(".lora_b")]
        parts = stem.rsplit(".", 1)
        if len(parts) == 2 and parts[1].startswith("p") and parts[1][1:].isdigit():
            return parts[0]
        return stem
    return None


def step_lora_muon(params, grads_sum, n_div, opt, *, lr_of, group_of=None, wd_of=None,
                   frozen_of=None, step_of=None, clip=1.0, clip_of=None,
                   muon_beta=0.95, ns_steps=5, b1=0.9, b2=0.999, eps=1e-8):
    """Hybrid LoRA-Muon + Muon + AdamW optimizer step:
      - 2D LoRA (A, B) pairs: spectral steepest descent via MLX newton_schulz5 with Nesterov momentum, RMS-matched
        scaling (0.2 * sqrt(max(m, n))), and split decoupled weight decay.
      - 2D WorkspaceEntry (a, a_up, b) and LoopSwiGLU (w_gate, w_up, w_down) matrices: Muon (NS5 + Nesterov + WD).
      - All 1D / vector / gate / norm / mHC / q_temp / layerscale / bora_sigma / halt params: AdamW.
    Supports optional frozen_of(key) and step_of(key, t) matching clip_and_adam_groups.
    Returns (new_params, opt, stats) matching clip_and_adam_groups."""
    keys = sorted(params)
    frozen = (lambda k: False) if frozen_of is None else frozen_of
    active_keys = [k for k in keys if not frozen(k)]
    g = {k: (grads_sum[k] / np.float32(n_div)).astype(np.float32) for k in active_keys}
    if not all(np.isfinite(g[k]).all() for k in active_keys):
        raise FloatingPointError("non-finite gradient; optimizer not updated")
    raw = dict(g)
    total = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in active_keys))
    grp = (lambda k: None) if group_of is None else group_of
    scales, group_norms = {}, {}
    for gk in sorted({grp(k) for k in active_keys}, key=str):
        ks = [k for k in active_keys if grp(k) == gk]
        norm = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in ks))
        group_norms[str(gk)] = norm
        c_max = float(clip_of(gk)) if clip_of is not None else float(clip)
        scales[gk] = min(c_max / (norm + 1e-6), 1.0)
        if scales[gk] < 1.0:
            for k in ks:
                g[k] = (g[k] * np.float32(scales[gk])).astype(np.float32)
    scale = scales.get(False, scales.get(None, 1.0))
    t = opt["t"] + 1
    muon_m = opt.setdefault("muon_m", {})
    mb = np.float32(muon_beta)
    new = {}
    muon_keys = 0
    for k in keys:
        if frozen(k):
            new[k] = params[k].copy()
            continue
        lr = float(lr_of(k))
        wd = 0.0 if wd_of is None else float(wd_of(k))
        if is_muon_2d_key(k, params[k]):
            muon_keys += 1
            buf = muon_m.get(k)
            if buf is None or buf.shape != g[k].shape:
                buf = np.zeros_like(g[k], dtype=np.float32)
            buf = (mb * buf + g[k]).astype(np.float32)
            muon_m[k] = buf
            u = (g[k] + mb * buf).astype(np.float32)
            gnorm = float(np.linalg.norm(u))
            if gnorm > 1e-12:
                orth = newton_schulz5(mx.array(u), steps=ns_steps)
                mx.eval(orth)
                m_dim, n_dim = u.shape
                rms_match_scale = np.float32(0.2 * math.sqrt(float(max(m_dim, n_dim))))
                upd = (rms_match_scale * np.array(orth, dtype=np.float32)).astype(np.float32)
            else:
                upd = np.zeros_like(u, dtype=np.float32)
            # Split decoupled weight decay + spectral steepest descent step
            w_new = (params[k] - np.float32(lr) * upd).astype(np.float32)
            if wd > 0.0:
                w_new = (w_new - np.float32(lr * wd) * params[k]).astype(np.float32)
            new[k] = w_new
        else:
            tk = max(1, int(step_of(k, t))) if step_of is not None else t
            c1 = np.float32(lr) / (np.float32(1) - np.float32(b1) ** np.float32(tk))
            c2 = np.float32(1) / np.sqrt(np.float32(1) - np.float32(b2) ** np.float32(tk))
            m = opt["m"][k] * np.float32(b1) + np.float32(1 - b1) * g[k]
            v = opt["v"][k] * np.float32(b2) + np.float32(1 - b2) * (g[k] * g[k])
            opt["m"][k], opt["v"][k] = m.astype(np.float32), v.astype(np.float32)
            w_new = (params[k] - (c1 * m) / (np.sqrt(v) * c2 + np.float32(eps))).astype(np.float32)
            if wd > 0.0:
                w_new = (w_new - np.float32(lr * wd) * params[k]).astype(np.float32)
            new[k] = w_new
        if not np.isfinite(new[k]).all():
            raise FloatingPointError(f"non-finite updated parameter {k}")
    opt["t"] = t
    sq = {is_l: math.sqrt(sum(float(np.sum(raw[k] * raw[k], dtype=np.float32)) for k in active_keys
                              if is_loop_key(k) == is_l))
          for is_l in (False, True)}
    return new, opt, {"grad_norm": total, "clip_scale": scale, "clip_scale_loop": scales.get(True),
                      "grad_norm_lora": sq[False], "grad_norm_loop": sq[True], "muon_keys": muon_keys,
                      "group_grad_norms": group_norms,
                      "group_clip_scales": {str(k): v for k, v in scales.items()}}


# ---------------------------------------------------------------------------------------------------------------- head
def _logits(x, head):
    return (x.astype(mx.bfloat16) @ head.T).astype(mx.float32)  # suffix._chunk_logits arithmetic


def _head_async() -> bool:
    return os.environ.get("EXL3_HEAD_ASYNC", "0").strip().lower() in ("1", "true", "yes")


def _head_chunk_default(chunk) -> int:
    if chunk is not None:
        return int(chunk)
    return int(os.environ.get("EXL3_HEAD_CHUNK", "32"))


def teacher_topk(model, h, pre, positions, k=128, extra_ids=(), chunk=None):
    """Teacher top-k token ids / log-probs at the hidden positions `positions` (numpy int), plus the log-probs of
    `extra_ids` (e.g. </think>) there: the frozen-reference half of the looped-Qwen sparse KL anchor."""
    chunk = _head_chunk_default(chunk)
    use_async = _head_async()
    hidden = final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    rows = hidden[mx.array(np.asarray(positions, np.int32))]
    idx, lp, ex = [], [], []
    for c0 in range(0, rows.shape[0], chunk):
        lg = _logits(rows[c0:c0 + chunk], model.head)
        lse = mx.logsumexp(lg, axis=-1, keepdims=True)
        top = mx.argpartition(-lg, kth=k - 1, axis=-1)[:, :k].astype(mx.int32)
        idx.append(top)
        lp.append(mx.take_along_axis(lg, top, axis=-1) - lse)
        if extra_ids:
            ex.append(lg[:, mx.array(list(extra_ids))] - lse)
        if use_async:
            mx.async_eval(idx[-1], lp[-1], *ex[-1:])
            if len(idx) >= 2:
                mx.eval(idx[-2], lp[-2], *(ex[-2:-1] if extra_ids else ()))
        else:
            mx.eval(idx[-1], lp[-1], *ex[-1:])
    if use_async and idx:
        mx.eval(*idx, *lp, *ex)
    cat = lambda xs: mx.concatenate(xs, axis=0) if xs else None  # noqa: E731
    return cat(idx), cat(lp), cat(ex)


def teacher_stats(model, h, pre, positions, *, k=128, extra_ids=(), target_ids=None, want_topk=True,
                  want_entropy=False, chunk=None):
    """Single-pass teacher head evaluation returning (idx, lp, ex, nll_np, ent_np) at `positions`."""
    chunk = _head_chunk_default(chunk)
    use_async = _head_async()
    hidden = final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    pos_arr = np.asarray(positions, np.int32)
    rows = hidden[mx.array(pos_arr)]
    tgt = None if target_ids is None else np.asarray(target_ids, np.int32)
    idx, lp, ex, nlls, ents = [], [], [], [], []
    prev_live = []
    for c0 in range(0, rows.shape[0], chunk):
        c1 = min(rows.shape[0], c0 + chunk)
        lg = _logits(rows[c0:c1], model.head)
        lse = mx.logsumexp(lg, axis=-1, keepdims=True)
        live = []
        if want_topk:
            kk = min(int(k), int(lg.shape[-1]))
            top = mx.argpartition(-lg, kth=kk - 1, axis=-1)[:, :kk].astype(mx.int32)
            idx.append(top)
            lp.append(mx.take_along_axis(lg, top, axis=-1) - lse)
            live.extend([idx[-1], lp[-1]])
        if extra_ids:
            ex.append(lg[:, mx.array(list(extra_ids))] - lse)
            live.append(ex[-1])
        if tgt is not None:
            t_c = mx.array(tgt[c0:c1])
            lp_t = mx.take_along_axis(lg, t_c[:, None], axis=-1)[:, 0] - lse[:, 0]
            nlls.append(-lp_t)
            live.append(nlls[-1])
        if want_entropy:
            logp = lg - lse
            ent = -mx.sum(mx.exp(logp) * logp, axis=-1)
            ents.append(ent)
            live.append(ents[-1])
        if live:
            if use_async:
                mx.async_eval(*live)
                if len(prev_live) >= 2:
                    mx.eval(*prev_live[-2])
                prev_live.append(live)
            else:
                mx.eval(*live)
    if use_async and prev_live:
        mx.eval(*[arr for grp in prev_live for arr in grp])
    cat = lambda xs: mx.concatenate(xs, axis=0) if xs else None  # noqa: E731
    nll_np = np.array(cat(nlls), np.float32) if nlls else None
    ent_np = np.array(cat(ents), np.float32) if ents else None
    return cat(idx), cat(lp), cat(ex), nll_np, ent_np


def head_ce_kl(model, h, pre, ids, loss_start, *, ce_w, kl=None, stop=None, chunk=None):
    """Loss and (d h, d pre) of one row's head: sum_t ce_w[t] * NLL_t over the supervised span (ids[loss_start:]) +
    kl['w'] * mean over kl['rel'] positions of the looped-Qwen sparse KL(teacher top-k || student) (with the tail mass,
    and optional per-token kl['token_w'] for selective entropy-weighted KL) + stop['w'] * mean over stop['mask']
    positions of relu(logp(stop_id) - teacher logp(stop_id))^2 (the v3 one-sided </think> guard)."""
    chunk = _head_chunk_default(chunk)
    use_async = _head_async()
    ids = [int(t) for t in ids]
    s = len(ids) - 1
    ls = int(loss_start)
    n = s - ls + 1
    hidden = final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    rows = hidden[ls - 1:s]
    tgt = np.asarray(ids[ls:], np.int32)
    ce_w = np.asarray(ce_w, np.float32)
    kl_rel = np.asarray(kl["rel"], np.int64) if kl else np.zeros(0, np.int64)
    kl_pos = {int(p): j for j, p in enumerate(kl_rel)}
    kl_tok_w = kl.get("token_w") if kl else None
    st_mask = np.asarray(stop["mask"], bool) if stop else np.zeros(n, bool)
    n_kl, n_st = max(1, len(kl_rel)), max(1, int(st_mask.sum()))
    parts, ce_parts, kl_parts, st_parts, nll_parts = [], [], [], [], []
    tot_sync = {"ce": 0.0, "kl": 0.0, "stop": 0.0, "nll": []}
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        x = rows[c0:c1]
        t_c = mx.array(tgt[c0:c1])
        w_c = mx.array(ce_w[c0:c1])
        jj = [kl_pos[p] for p in range(c0, c1) if p in kl_pos]
        rr = mx.array([p - c0 for p in range(c0, c1) if p in kl_pos], dtype=mx.int32) if jj else None
        sm = mx.array(st_mask[c0:c1].astype(np.float32)) if stop is not None else None

        def f(xx, rr=rr, jj=jj, t_c=t_c, w_c=w_c, sm=sm, c0=c0, c1=c1):
            lg = _logits(xx, model.head)
            lse = mx.logsumexp(lg, axis=-1)
            lp_t = mx.take_along_axis(lg, t_c[:, None], axis=-1)[:, 0] - lse
            ce = -mx.sum(lp_t * w_c)
            klv = mx.array(0.0)
            if rr is not None:
                j_idx = mx.array(jj)
                idx = kl["idx"][j_idx]
                rlp = kl["lp"][j_idx]
                s_top = mx.take_along_axis(lg[rr], idx, axis=-1) - lse[rr][:, None]
                p_top = mx.exp(rlp)
                kl_top = mx.sum(p_top * (rlp - s_top), axis=-1)
                p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
                q_tail = mx.maximum(1.0 - mx.minimum(mx.sum(mx.exp(s_top), axis=-1), 1.0 - 1e-7), 1e-7)
                per_tok = kl_top + mx.maximum(p_tail * (mx.log(p_tail) - mx.log(q_tail)), 0.0)
                if kl_tok_w is not None:
                    per_tok = per_tok * kl_tok_w[j_idx]
                klv = mx.sum(per_tok)
            stv = mx.array(0.0)
            if sm is not None and "ids" in stop:
                lp_s = lg[:, mx.array([int(t) for t in stop["ids"]])] - lse[:, None]
                gap = mx.maximum(lp_s - stop["ref"][c0:c1], 0.0)
                stv = mx.sum(gap * gap * sm[:, None])
            elif sm is not None:
                lp_s = lg[:, stop["id"]] - lse
                gap = mx.maximum(lp_s - stop["ref"][c0:c1], 0.0)
                stv = mx.sum(gap * gap * sm)
            loss = ce + (kl["w"] / n_kl if kl else 0.0) * klv + (stop["w"] / n_st if stop else 0.0) * stv
            return loss, ce, klv, stv, -lp_t

        outs, (dx,) = mx.vjp(lambda xx: list(f(xx)), [x],
                             [mx.array(1.0), mx.array(0.0), mx.array(0.0), mx.array(0.0), mx.zeros((c1 - c0,))])
        _, ce, klv, stv, nll = outs
        if use_async:
            mx.async_eval(dx, ce, klv, stv, nll)
            if len(parts) >= 2:
                mx.eval(parts[-2])
            parts.append(dx)
            ce_parts.append(ce)
            kl_parts.append(klv)
            st_parts.append(stv)
            nll_parts.append(nll)
        else:
            mx.eval(dx, ce, klv, stv, nll)
            parts.append(dx)
            tot_sync["ce"] += float(ce.item())
            tot_sync["kl"] += float(klv.item())
            tot_sync["stop"] += float(stv.item())
            tot_sync["nll"].append(np.array(nll, np.float32))
    if use_async:
        ce_tot_mx = sum(ce_parts[1:], ce_parts[0]) if ce_parts else mx.array(0.0)
        kl_tot_mx = sum(kl_parts[1:], kl_parts[0]) if kl_parts else mx.array(0.0)
        st_tot_mx = sum(st_parts[1:], st_parts[0]) if st_parts else mx.array(0.0)
        nll_all_mx = nll_parts[0] if len(nll_parts) == 1 else mx.concatenate(nll_parts, axis=0)
        mx.eval(*parts, ce_tot_mx, kl_tot_mx, st_tot_mx, nll_all_mx)
        tot = {
            "ce": float(ce_tot_mx.item()),
            "kl": float(kl_tot_mx.item()),
            "stop": float(st_tot_mx.item()),
            "nll": np.array(nll_all_mx, np.float32),
        }
    else:
        tot = {
            "ce": tot_sync["ce"],
            "kl": tot_sync["kl"],
            "stop": tot_sync["stop"],
            "nll": np.concatenate(tot_sync["nll"]) if tot_sync["nll"] else np.zeros((0,), np.float32),
        }
    drows = mx.concatenate(parts, axis=0).astype(hidden.dtype)
    dhidden = mx.concatenate([mx.zeros((ls - 1, *hidden.shape[1:]), dtype=hidden.dtype), drows], axis=0)
    _, (dh, dpre) = mx.vjp(lambda a, b: final_collapse(a, b, model.norm, model.cfg["rms_norm_eps"]), [h, pre],
                           [dhidden])
    mx.eval(dh, dpre)
    info = {"ce_sum": tot["ce"], "kl_mean": tot["kl"] / n_kl if kl else 0.0,
            "stop_mean": tot["stop"] / n_st if stop else 0.0, "nll": tot["nll"], "n": n}
    return dh, dpre, info


def halt_probe_loss_and_grads(s0_h, halt, ls, n, mask, nll_0, nll_T, *, lam_halt=0.1, margin=0.05):
    """BCE loss and exact FP32 grads for HaltProbe on detached s_0.mean(axis=-2) against 1[(nll_0 - nll_T) > margin]."""
    feat = np.array(mx.stop_gradient(s0_h[ls - 1:ls - 1 + n]).astype(mx.float32).mean(axis=-2), np.float32)
    pw = np.array(halt["proj_w"], np.float32)
    pb = np.array(halt["proj_b"], np.float32).reshape(1)
    logit = (feat.astype(np.float64) @ pw.astype(np.float64))[:, 0] + float(pb[0])
    y = ((np.asarray(nll_0, np.float64) - np.asarray(nll_T, np.float64)) > float(margin)).astype(np.float64)
    m = np.asarray(mask, np.float64)
    denom = max(1.0, float(m.sum()))
    bce = np.maximum(logit, 0.0) - logit * y + np.log1p(np.exp(-np.abs(logit)))
    loss_mean = float(np.sum(bce * m) / denom)
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0)))
    d_logit = (float(lam_halt) * (prob - y) * m / denom).astype(np.float32)
    d_pw = (feat.T @ d_logit[:, None]).astype(np.float32)
    d_pb = np.array([float(d_logit.sum())], np.float32)
    return loss_mean, d_pw, d_pb


def router_div_loss_and_grad(logits_p, probs_0, target=0.25, weight=0.0):
    """Cross-pass routing complementarity regularizer: penalizes excessive cosine similarity between Pass-p and
    detached Pass-0 router probability distributions. Returns (loss_float, d_logits_p fp32)."""
    def _fn(z):
        p = mx.softmax(z.astype(mx.float32), axis=-1)
        p0 = mx.stop_gradient(probs_0.astype(mx.float32))
        dot = mx.sum(p * p0, axis=-1)
        denom = mx.sqrt(mx.sum(p * p, axis=-1) + 1e-12) * mx.sqrt(mx.sum(p0 * p0, axis=-1) + 1e-12)
        cos = dot / denom
        excess = mx.maximum(cos - float(target), 0.0)
        return mx.mean(excess * excess)

    (val,), (dz,) = mx.vjp(_fn, [logits_p], [mx.array(float(weight), dtype=mx.float32)])
    mx.eval(val, dz)
    return float(val.item()), dz.astype(mx.float32)


def rld_update_norm_loss(s_curr, s_prev, *, floor=0.05, ceiling=0.50, eps=1e-6):
    """Recurrent Loop Dynamics (RLD) soft floor + ceiling on inter-pass update ratio
    r_p = ||s_p - s_{p-1}|| / (||s_{p-1}|| + eps) per token over (hc, D)."""
    sf = s_curr.astype(mx.float32)
    pf = s_prev.astype(mx.float32)
    diff = sf - pf
    axes = (-2, -1) if sf.ndim >= 3 else (-1,)
    diff_norm = mx.sqrt(mx.sum(diff * diff, axis=axes) + float(eps))
    prev_norm = mx.sqrt(mx.sum(pf * pf, axis=axes) + float(eps))
    ratio = diff_norm / (prev_norm + float(eps))
    low = mx.maximum(float(floor) - ratio, 0.0)
    high = mx.maximum(ratio - float(ceiling), 0.0)
    return mx.mean(low * low + high * high)


def rld_loss_and_grads(s_curr, s_prev, *, floor=0.05, ceiling=0.50, weight=1.0, eps=1e-6):
    """Return (loss_float, d_s_curr, d_s_prev) matching s_curr/s_prev dtypes via exact MLX VJP."""
    def _fn(sc, sp):
        return rld_update_norm_loss(sc, sp, floor=floor, ceiling=ceiling, eps=eps)

    (val,), (dsc, dsp) = mx.vjp(_fn, [s_curr, s_prev], [mx.array(float(weight), dtype=mx.float32)])
    mx.eval(val, dsc, dsp)
    return float(val.item()), dsc.astype(s_curr.dtype), dsp.astype(s_prev.dtype)


# ---------------------------------------------------------------------------------------------------------------- grads
def _add(a, b):
    if a is None:
        return b
    if isinstance(b, dict):
        return {k: _add(a.get(k), v) for k, v in b.items()} | {k: v for k, v in a.items() if k not in b}
    if isinstance(b, (tuple, list)):
        return tuple(_add(x, y) for x, y in zip(a, b))
    return a + b


# ---------------------------------------------------------------------------------------------------------------- model
class LoopModel(T.Model):
    """stqtrain.Model with the looped core. self.loop holds the loop parameters; self.passes is the forward depth (the
    trained spec.passes by default; 1 = the plain model: B20's chain in tied/separate mode, the stock model in stem
    mode). The methods the B20 trainer and its reader call (rows_grads, logprob, logprobs_batched, forward, load_row)
    keep their signatures; rows_grads_fn takes an arbitrary head objective (the SFT trainer's CE + KL)."""

    def __init__(self, pack, spec, **kw):
        super().__init__(pack, **kw)
        self._init_loop(spec)

    def _init_loop(self, spec):
        spec.check(self.layers)
        self.spec = spec
        self.prelude, self.core, self.coda = spec.split(self.layers)
        self.loop = None
        self.passes = int(spec.passes)
        self.keep_ffn_side = True
        self.control = False  # stem: the matched no-loop control (core + coda LoRA trained and used at T = 1)
        self._zero = {}
        # eval-only LoopCD-Hidden (loop_cd): forward-only chains (keep=False) at passes >= 2; omega 0 = the plain loop
        self.loop_cd_omega = 0.0
        self.loop_cd_ref = "prev"
        # optional v2 training hooks (off by default -> 100% v1 identical)
        self.lam_router_div = 0.0
        self.router_div_target = 0.25
        self.lam_rld = 0.0
        self.rld_floor = 0.05
        self.rld_ceiling = 0.50
        self.s0_jitter = None  # optional (prob, std, seed_int)

    @classmethod
    def from_parts(cls, spec, *, cfg, layers, weights, head, norm, load_row, boundary=20, spec_layers=(),
                   spec_kv_source=None, kv_ratio=1, spec_weights=None):
        """A LoopModel over in-memory weights (tests: synthetic block.Layer weights; no pack)."""
        m = cls.__new__(cls)
        m.cfg, m.layers, m.weights, m.head, m.norm = cfg, tuple(int(L) for L in layers), weights, head, norm
        m.boundary, m.kv_ratio, m.spec_layers = int(boundary), kv_ratio, tuple(spec_layers)
        m.spec_kv_source, m.spec_weights = spec_kv_source, spec_weights or {}
        m.load_row = load_row
        m.keep_attn_side = False
        m._init_loop(spec)
        return m

    # ---- parameters
    def set_loop(self, loop):
        self.loop = loop
        zflag = bool(loop.get("_zero_entries", False))
        self._zero = {q: entry_is_zero(e, zero_flag=zflag) for q, e in loop["entry"].items()}
        return self

    def new_loop(self, lora=None, sites=None):
        """init_loop for this model (stem mode sizes its LoRA from the weights)."""
        return init_loop(self.spec, lora or {}, self.cfg["hidden_size"], self.cfg["hc_mult"], weights=self.weights,
                         coda=self.coda, sites=sites)

    def _q(self, p):
        return min(int(p), int(self.spec.passes) - 1)

    @staticmethod
    def _tau(p, passes):
        if int(p) <= 0:
            return 0.0
        return float(p) / float(max(1, int(passes) - 1))

    @property
    def stem(self):
        return self.spec.lora_mode == "stem"

    def _resolve_layer_dict(self, d, p, role):
        """Map per-pass hooks (router_bias_p{q}, q_temp_p{q}, layerscale_p{q}, pass-split B_p / sigma_p) onto
        block.Layer site names for pass p."""
        if not d:
            return d
        needs = any(
            _PASS_ROUTER_BIAS_SITE_RE.match(k)
            or _PASS_Q_TEMP_SITE_RE.match(k)
            or _PASS_LAYERSCALE_SITE_RE.match(k)
            or (isinstance(v, dict) and "a" in v and "b" in v)
            for k, v in d.items()
        )
        if not needs:
            return d
        q = self._q(p) if p > 0 else 1
        out = {}
        for k, v in d.items():
            if (_PASS_ROUTER_BIAS_SITE_RE.match(k) or _PASS_Q_TEMP_SITE_RE.match(k)
                    or _PASS_LAYERSCALE_SITE_RE.match(k)):
                continue
            if isinstance(v, dict) and "a" in v and "b" in v:
                bq = v["b"][q]
                if "sigma" in v:
                    out[k] = (v["a"], bq, v["sigma"][q])
                else:
                    out[k] = (v["a"], bq)
            else:
                out[k] = v
        for pfx, dst in (("router_bias_p", block.ROUTER_BIAS), ("q_temp_p", block.Q_TEMP),
                         ("layerscale_p", block.LAYERSCALE)):
            pk = f"{pfx}{q}"
            if pk in d:
                out[dst] = d[pk]
        return out

    def _role_lora(self, lora, L, p, role):
        mode = self.spec.lora_mode
        if mode == "stem":
            if role == "core" and (p > 0 or self.control):
                return self._resolve_layer_dict(self.loop["core_lora"][L], p, role)
            if role == "coda" and (self.passes > 1 or self.control):
                return self._resolve_layer_dict(self.loop["coda_lora"].get(L, {}), p, role)
            return {}
        if role == "core" and p > 0 and mode == "separate":
            return self._resolve_layer_dict(self.loop["lora"][self._q(p)][L], p, role)
        return self._resolve_layer_dict(lora[L], p, role)

    def _trainable(self, role, p):
        if not self.stem:
            return True
        if self.control:
            return role in ("core", "coda")
        return (role == "core" and p > 0) or (role == "coda" and self.passes > 1)

    def _need_loop(self):
        if (self.passes > 1 or self.control) and self.loop is None:  # else one pass reads no loop parameter
            raise ValueError("passes > 1 needs set_loop(params)")

    def _strict_attn(self):
        return not (self.spec.is_v2 or self.spec.targets is not None)

    # ---- chain
    def _forward_rows(self, hs, pres, state, lora, scale, keep, *, save_inter=False, force_carry=False):
        """Layer-major looped chain over a sub-batch. Returns (h_last, pre_last, ctx); ctx holds the stores of the
        trainable visits (keep=True), the anchor, every pass's input s_{p-1}, and s_0 with its selection state (the T = 1
        teacher's start)."""
        self._need_loop()
        visits, m_prev, m_prev_pre = [], {}, {}
        p0_router_probs = {}
        inter_states = {}
        pass_states = {}
        strict_attn = self._strict_attn()
        fc = bool(force_carry and keep and not self.control)
        want_rdiv = keep and float(self.lam_router_div) > 0.0 and self.passes > 1
        want_rld = keep and float(self.lam_rld) > 0.0 and self.passes > 1

        def run(L, p, role, hs, pres):
            train = keep and self._trainable(role, p)
            tau = self._tau(p, self.passes) if role == "core" and (p > 0 or self.control) else 0.0
            save_rl = want_rdiv and role == "core"
            layer = Layer(self.weights[L], scale, keep_ffn_side=self.keep_ffn_side if train else False,
                          keep_attn_side=train and getattr(self, "keep_attn_side", False),
                          strict_attn=strict_attn, tau=tau, save_router_logits=save_rl)
            outs, nxt, store = layer.forward(hs, pres, self._role_lora(lora, L, p, role), state)
            if save_rl and p == 0:
                p0_router_probs[L] = [mx.stop_gradient(mx.softmax(rl, axis=-1)) for rl in store["router_logits"]]
                mx.eval(*p0_router_probs[L])
            if train:
                visits.append((L, p, role, hs, pres, store, layer))
            return outs, nxt

        for L in self.prelude:
            hs, pres = run(L, 0, "prelude", hs, pres)
        anchor = (hs, pres)
        sel0 = list(state["selected"])  # the selection the core's first layer read on pass 0
        s0 = sel_p0 = None
        cd_at = None if keep else loop_cd_pass(self.loop_cd_omega, self.loop_cd_ref, self.passes)
        cd_ref = None
        for p in range(self.passes):
            if p:
                q = self._q(p)
                if keep:
                    m_prev[p] = hs
                    m_prev_pre[p] = pres
                e = self.loop["entry"][q]
                tau = self._tau(p, self.passes)
                hs = [
                    entry_forward(
                        anchor[0][r], hs[r], e, zero=self._zero[q],
                        entry_gate_mode=self.spec.entry_gate_mode, gs_bias=self.spec.entry_gs_bias,
                        sinkhorn_iters=self.spec.sinkhorn_iters, tau=tau,
                        entry_ortho_inj=self.spec.entry_ortho_inj, force_carry=fc,
                    )
                    for r in range(len(hs))
                ]
                if "pre_beta" in e:
                    pres = [entry_pre_forward(anchor[1][r], pres[r], e, zero=self._zero[q]) for r in range(len(pres))]
                else:
                    pres = anchor[1]
                state["selected"] = list(sel0)
            for L in self.core:
                hs, pres = run(L, p, "core", hs, pres)
            if want_rld:
                pass_states[p] = hs
            if p == 0:
                s0, sel_p0 = (hs, pres), list(state["selected"])
                if keep and self.s0_jitter is not None and self.passes > 1:
                    prob, std, jseed = self.s0_jitter
                    jg = np.random.default_rng(int(jseed))
                    j_hs = []
                    for h_r in hs:
                        if float(jg.random()) < float(prob) and float(std) > 0.0:
                            hf = h_r.astype(mx.float32)
                            rms = _rms(hf)
                            eps = mx.array(jg.standard_normal(hf.shape).astype(np.float32))
                            j_hs.append((hf + eps * (float(std) * rms)).astype(h_r.dtype))
                        else:
                            j_hs.append(h_r)
                    hs = j_hs
            elif save_inter and keep and p < self.passes - 1:
                inter_states[p] = (hs, pres, list(state["selected"]))
            if p == cd_at:
                cd_ref = hs
        if cd_ref is not None:  # the coda reads the extrapolated streams; its collapse weights stay the last pass's
            hs = [loop_cd(h, r, self.loop_cd_omega) for h, r in zip(hs, cd_ref)]
        for L in self.coda:
            hs, pres = run(L, 0, "coda", hs, pres)
        return hs, pres, {"visits": visits, "anchor": anchor, "m_prev": m_prev, "m_prev_pre": m_prev_pre,
                          "s0": s0, "sel_p0": sel_p0, "sel0": sel0, "passes": self.passes,
                          "p0_router_probs": p0_router_probs, "inter_states": inter_states,
                          "pass_states": pass_states, "force_carry": fc}

    def teacher_states(self, ctx, lora, scale, state):
        """(h, pre) per row of the ONE-pass chain continued from s_0 through the coda: in stem mode the coda carries no
        adapter, so this is the stock model's final state (looped-Qwen's free T = 1 reference); otherwise the current
        adapters' T = 1."""
        strict_attn = self._strict_attn()
        if self.control:  # the control's pass 0 carries adapters: recompute the stock core from the anchor
            hs, pres = ctx["anchor"]
            state["selected"] = list(ctx["sel0"])
            for L in self.core:
                hs, pres, _ = Layer(self.weights[L], scale, keep_ffn_side=False,
                                    strict_attn=strict_attn).forward(hs, pres, {}, state)
        else:
            hs, pres = ctx["s0"]
            state["selected"] = list(ctx["sel_p0"])
        for L in self.coda:
            layer = Layer(self.weights[L], scale, keep_ffn_side=False, strict_attn=strict_attn)
            hs, pres, _ = layer.forward(hs, pres, {} if self.stem else self._resolve_layer_dict(lora[L], 0, "coda"),
                                        state)
        return hs, pres

    def _acc_grad(self, per_r, lg_r, L, p, role, g):
        if self.stem:
            part = "core" if role == "core" else "coda"
            orig = self.loop[f"{part}_lora"].get(L, {})
            if not orig or not g:
                return
            if role == "core" and orig:
                q = self._q(p) if p > 0 else 1
                gm = {}
                for k, v in g.items():
                    if k == block.ROUTER_BIAS and f"router_bias_p{q}" in orig:
                        gm[f"router_bias_p{q}"] = v
                    elif k == block.Q_TEMP and f"q_temp_p{q}" in orig:
                        gm[f"q_temp_p{q}"] = v
                    elif k == block.LAYERSCALE and f"layerscale_p{q}" in orig:
                        gm[f"layerscale_p{q}"] = v
                    elif k in orig and isinstance(orig[k], dict) and "a" in orig[k] and "b" in orig[k]:
                        if len(v) == 3:
                            gm[k] = {"a": v[0], "b": {q: v[1]}, "sigma": {q: v[2]}}
                        else:
                            gm[k] = {"a": v[0], "b": {q: v[1]}}
                    else:
                        gm[k] = v
                g = gm
            lg_r[part][L] = _add(lg_r[part].get(L), g)
        elif role == "core" and p > 0 and self.spec.lora_mode == "separate":
            d = lg_r["lora"].setdefault(self._q(p), {})
            d[L] = _add(d.get(L), g)
        else:
            per_r[L] = _add(per_r.get(L), g)

    def _backward_rows(self, ctx, lora, scale, state, d_out, d_pre, *, inter_d_states=None, router_div_cots=None,
                       rld_d_states=None):
        """Reverse of _forward_rows over the trainable visits. Returns (per-row LoRA grads {L: {site: ...}},
        per-row loop grads (nested))."""
        n = len(d_out)
        stem = self.stem
        per = [dict() for _ in range(n)]
        lg = [{"entry": {}, "lora": {}, "core": {}, "coda": {}} for _ in range(n)]
        visits = ctx["visits"]
        anchor_h, anchor_pre = ctx["anchor"]
        passes = ctx["passes"]
        idx = [len(visits)]
        rdiv = router_div_cots or {}
        rld_ds = rld_d_states or {}

        def back(role, p, d_out, d_pre):
            idx[0] -= 1
            L, p_, role_, hs, pres, store, layer = visits[idx[0]]
            if (role_, p_) != (role, p):
                raise AssertionError(f"backward visit order: got {role_}/{p_}, expected {role}/{p}")
            visits[idx[0]] = None
            drl = rdiv.get((L, p)) if role == "core" else None
            d_h, d_p, rg = layer.backward(hs, pres, self._role_lora(lora, L, p, role), state, store, d_out, d_pre,
                                          per_row=True, d_router_logits=drl)
            for r, g in enumerate(rg):
                self._acc_grad(per[r], lg[r], L, p, role, g)
            return d_h, d_p

        if self._trainable("coda", 0):
            for _ in self.coda:
                d_out, d_pre = back("coda", 0, d_out, d_pre)
        if (passes - 1) in rld_ds:
            r_last = rld_ds[passes - 1]
            d_out = [d_out[r] + r_last[r].astype(d_out[r].dtype) for r in range(n)]
        da_h, da_pre = [None] * n, [None] * n
        for p in reversed(range(passes)):
            if stem and p == 0 and not self.control:
                break
            for _ in self.core:
                d_out, d_pre = back("core", p, d_out, d_pre)
            if p == 0:
                if not stem:
                    for r in range(n):
                        da_pre[r] = d_pre[r] if da_pre[r] is None else da_pre[r] + d_pre[r]
                        da_h[r] = d_out[r] if da_h[r] is None else da_h[r] + d_out[r]
                break
            q = self._q(p)
            e = self.loop["entry"][q]
            tau = self._tau(p, passes)
            fc = bool(ctx.get("force_carry", False))
            has_pb = "pre_beta" in e and not self._zero[q]
            d_prev, d_prev_pre = [], []
            for r in range(n):
                dah, dsr, gp = entry_vjp(
                    anchor_h[r], ctx["m_prev"][p][r], e, d_out[r],
                    entry_gate_mode=self.spec.entry_gate_mode, gs_bias=self.spec.entry_gs_bias,
                    sinkhorn_iters=self.spec.sinkhorn_iters, tau=tau,
                    entry_ortho_inj=self.spec.entry_ortho_inj, force_carry=fc,
                )
                if has_pb and d_pre is not None:
                    dap, dsp, dpb = entry_pre_vjp(anchor_pre[r], ctx["m_prev_pre"][p][r], e["pre_beta"], d_pre[r])
                    gp["pre_beta"] = dpb
                    if not stem:
                        da_pre[r] = dap if da_pre[r] is None else da_pre[r] + dap
                    d_prev_pre.append(dsp)
                else:
                    if not stem and d_pre is not None:
                        da_pre[r] = d_pre[r] if da_pre[r] is None else da_pre[r] + d_pre[r]
                    d_prev_pre.append(None)
                if not stem:
                    da_h[r] = dah if da_h[r] is None else da_h[r] + dah
                lg[r]["entry"][q] = _add(lg[r]["entry"].get(q), gp)
                d_prev.append(dsr)
            if stem and p == 1:
                break  # s_0 and the anchor are detached
            if inter_d_states and (p - 1) in inter_d_states:
                ih, ip = inter_d_states[p - 1]
                for r in range(n):
                    d_prev[r] = d_prev[r] + ih[r].astype(d_prev[r].dtype)
                    if ip[r] is not None:
                        d_prev_pre[r] = ip[r] if d_prev_pre[r] is None else (d_prev_pre[r] + ip[r])
            if (p - 1) in rld_ds:
                r_prev = rld_ds[p - 1]
                for r in range(n):
                    d_prev[r] = d_prev[r] + r_prev[r].astype(d_prev[r].dtype)
            d_out = d_prev
            if all(x is None for x in d_prev_pre):
                d_pre = None
            else:
                d_pre = [mx.zeros(ctx["m_prev_pre"][p][r].shape, dtype=mx.float32) if x is None else x
                         for r, x in enumerate(d_prev_pre)]
        if not stem:
            d_out, d_pre = da_h, da_pre
            mx.eval(*d_out, *d_pre)
            for _ in self.prelude:
                d_out, d_pre = back("prelude", 0, d_out, d_pre)
        if idx[0] != 0:
            raise AssertionError(f"backward left {idx[0]} visits")
        return per, lg

    def _loop_grads_np(self, lgr):
        """A row's nested loop grads -> {flat key: fp32 numpy} with every loop key present (zeros where untouched)."""
        full = {k: np.zeros_like(v) for k, v in loop_to_tensors(self.loop).items()}
        for q, d in lgr["entry"].items():
            for k, v in d.items():
                fk = f"loop.entry.p{q}.{k}"
                if fk in full:
                    full[fk] = np.array(v, np.float32)
        for q, d in lgr["lora"].items():
            for k, v in loop_layer_to_tensors(d).items():
                full[f"loop.p{q}.{k}"] = v
        for part in ("core", "coda"):
            for k, v in loop_layer_to_tensors(lgr[part]).items():
                full[f"loop.{part}.{k}"] = v
        if lgr.get("halt"):
            if "loop.halt.proj_w" in full:
                full["loop.halt.proj_w"] = np.array(lgr["halt"]["proj_w"], np.float32)
                full["loop.halt.proj_b"] = np.array(lgr["halt"]["proj_b"], np.float32)
        return full

    # ---- the Model interface the trainers / reader use
    def forward(self, row, lora, scale, *, keep=True):
        h, pre, state = self.load_row(row["entry"], len(row["input_ids"]) - 1, self._comp_for(lora, scale))
        hs, pres, ctx = self._forward_rows([h], [pre], state, lora, scale, keep)
        return hs[0], pres[0], ctx, state

    def final_states(self, rows, lora, scale):
        """Forward-only (h_last, pre_last) per row, layer-major (the eval scorer's entry point)."""
        hs, pres, state = self._load_rows(rows, self._comp_for(lora, scale))
        hs, pres, _ = self._forward_rows(hs, pres, state, lora, scale, keep=False)
        return hs, pres

    def eval_prefix_group(self, rows, scale):
        """Exact frozen prefix for stem-mode eval (L20 spec + prelude + pass-0 stock core).
        Returns (anchor, sel0, s0, sel_p0, state) reusable across T=1, T>=2, gates0, and anchor_only arms
        with zero approximation and zero VRAM retention after the eval call returns."""
        if not self.stem or self.control:
            raise ValueError("eval_prefix_group requires stem=True and control=False")
        strict_attn = self._strict_attn()
        hs, pres, state = self._load_rows(rows, None)
        for L in self.prelude:
            hs, pres, _ = Layer(self.weights[L], scale, keep_ffn_side=False,
                                strict_attn=strict_attn).forward(hs, pres, {}, state)
        anchor = (hs, pres)
        sel0 = list(state["selected"])
        for L in self.core:
            hs, pres, _ = Layer(self.weights[L], scale, keep_ffn_side=False,
                                strict_attn=strict_attn).forward(hs, pres, {}, state)
        s0 = (hs, pres)
        sel_p0 = list(state["selected"])
        mx.eval(*anchor[0], *anchor[1], *s0[0], *s0[1])
        return {"anchor": anchor, "sel0": sel0, "s0": s0, "sel_p0": sel_p0, "state": state}

    def final_states_from_prefix(self, prefix, scale):
        """Exact continuation of final_states from a cached eval_prefix_group at self.passes / self.loop."""
        if not self.stem or self.control:
            raise ValueError("final_states_from_prefix requires stem=True and control=False")
        strict_attn = self._strict_attn()
        anchor = prefix["anchor"]
        sel0 = prefix["sel0"]
        state = dict(prefix["state"])
        hs, pres = prefix["s0"]
        state["selected"] = list(prefix["sel_p0"])
        empty_lora = {L: {} for L in self.layers}
        cd_at = loop_cd_pass(self.loop_cd_omega, self.loop_cd_ref, self.passes)
        cd_ref = hs if cd_at == 0 else None
        for p in range(1, self.passes):
            q = self._q(p)
            e = self.loop["entry"][q]
            tau = self._tau(p, self.passes)
            hs = [
                entry_forward(
                    anchor[0][r], hs[r], e, zero=self._zero[q],
                    entry_gate_mode=self.spec.entry_gate_mode, gs_bias=self.spec.entry_gs_bias,
                    sinkhorn_iters=self.spec.sinkhorn_iters, tau=tau,
                    entry_ortho_inj=self.spec.entry_ortho_inj,
                )
                for r in range(len(hs))
            ]
            if "pre_beta" in e:
                pres = [entry_pre_forward(anchor[1][r], pres[r], e, zero=self._zero[q]) for r in range(len(pres))]
            else:
                pres = anchor[1]
            state["selected"] = list(sel0)
            for L in self.core:
                layer = Layer(self.weights[L], scale, keep_ffn_side=False, strict_attn=strict_attn, tau=tau)
                hs, pres, _ = layer.forward(hs, pres, self._role_lora(empty_lora, L, p, "core"), state)
            if p == cd_at:
                cd_ref = hs
        if cd_ref is not None:
            hs = [loop_cd(h, r, self.loop_cd_omega) for h, r in zip(hs, cd_ref)]
        for L in self.coda:
            layer = Layer(self.weights[L], scale, keep_ffn_side=False, strict_attn=strict_attn, tau=0.0)
            hs, pres, _ = layer.forward(hs, pres, self._role_lora(empty_lora, L, 0, "coda"), state)
        return hs, pres

    def logprobs_from_prefix(self, rows, prefix, scale):
        """Exact continuation of logprobs_batched from a cached eval_prefix_group at self.passes / self.loop."""
        hs, pres = self.final_states_from_prefix(prefix, scale)
        out = []
        for i, r in enumerate(rows):
            nll, _, _, _, _ = row_head_tokens(hs[i], pres[i], self.norm, self.cfg["rms_norm_eps"], r["input_ids"],
                                              r["loss_start"], self.head, lambda x: np.zeros_like(x))
            out.append(-nll)
        return out

    def logprobs_batched(self, rows, lora, scale):
        hs, pres = self.final_states(rows, lora, scale)
        out = []
        for i, r in enumerate(rows):
            nll, _, _, _, _ = row_head_tokens(hs[i], pres[i], self.norm, self.cfg["rms_norm_eps"], r["input_ids"],
                                              r["loss_start"], self.head, lambda x: np.zeros_like(x))
            out.append(-nll)
        return out

    def rows_grads_fn(self, rows, lora, scale, head_fn, *, teacher=False, inter_head_fn=None, force_carry=False):
        """Generic looped rows_grads: head_fn(i, h, pre, teacher_state_or_None) -> (d h, d pre, info) per row.
        Optional inter_head_fn(i, pass_idx, h_coda, pre_coda) -> (d h, d pre, info) supports progressive deep
        supervision on intermediate passes 1..passes-2. Returns [(LoRA grads, info)] in row order with
        info['loop_grads'] = {flat key: fp32}."""
        comp = self._comp_for(lora, scale)
        hs, pres, state = self._load_rows(rows, comp)
        if comp is not None:
            state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32) for kv in state["shared_kv"]]
        want_inter = inter_head_fn is not None and self.passes >= 3
        hs, pres, ctx = self._forward_rows(
            hs, pres, state, lora, scale, keep=True, save_inter=want_inter, force_carry=force_carry,
        )
        if not ctx["visits"]:
            raise ValueError("nothing to train at this depth (stem mode at T = 1)")
        routes = {}
        for L, p, role, _, _, store, _ in ctx["visits"]:  # the last visit of a layer (the final pass) names its routes
            routes[L] = store["idx"]
        # Expose clean s0 on self during head_fn for optional HaltProbe training
        self._last_s0 = ctx["s0"]
        th, tp = self.teacher_states(ctx, lora, scale, state) if teacher else (None, None)
        d_out, d_pre, infos = [], [], []
        halt_grads = [None] * len(rows)
        try:
            for i in range(len(rows)):
                dh, dpre, info = head_fn(i, hs[i], pres[i], None if th is None else (th[i], tp[i]))
                mx.eval(dh, dpre)
                if "halt_grads" in info:
                    halt_grads[i] = info.pop("halt_grads")
                d_out.append(dh)
                d_pre.append(dpre)
                infos.append(info)
        finally:
            self._last_s0 = None
        del th, tp

        # Progressive deep supervision on intermediate passes 1 .. passes-2
        inter_d_states = {}
        inter_coda_lg = [{} for _ in range(len(rows))]
        inter_coda_per = [{} for _ in range(len(rows))]
        if want_inter and ctx["inter_states"]:
            strict_attn = self._strict_attn()
            for p_idx, (ihs, ipres, isel) in sorted(ctx["inter_states"].items()):
                state["selected"] = list(isel)
                ic_visits = []
                cur_h, cur_p = ihs, ipres
                for L in self.coda:
                    layer = Layer(self.weights[L], scale, keep_ffn_side=self.keep_ffn_side,
                                  keep_attn_side=getattr(self, "keep_attn_side", False),
                                  strict_attn=strict_attn, tau=0.0)
                    nxt_h, nxt_p, st_c = layer.forward(cur_h, cur_p, self._role_lora(lora, L, 0, "coda"), state)
                    ic_visits.append((L, cur_h, cur_p, st_c, layer))
                    cur_h, cur_p = nxt_h, nxt_p
                id_h, id_p = [], []
                for i in range(len(rows)):
                    dh_i, dp_i, _ = inter_head_fn(i, p_idx, cur_h[i], cur_p[i])
                    mx.eval(dh_i, dp_i)
                    id_h.append(dh_i)
                    id_p.append(dp_i)
                for L, ch, cp, st_c, layer in reversed(ic_visits):
                    id_h, id_p, rg = layer.backward(ch, cp, self._role_lora(lora, L, 0, "coda"), state, st_c,
                                                    id_h, id_p, per_row=True)
                    for r, g in enumerate(rg):
                        if self.stem:
                            inter_coda_lg[r][L] = _add(inter_coda_lg[r].get(L), g)
                        else:
                            inter_coda_per[r][L] = _add(inter_coda_per[r].get(L), g)
                inter_d_states[p_idx] = (id_h, id_p)

        # Cross-pass routing complementarity regularizer
        router_div_cots = {}
        rdiv_vals = [[] for _ in range(len(rows))]
        if float(self.lam_router_div) > 0.0 and self.passes > 1 and ctx["p0_router_probs"]:
            core_adapted = [(L, p, store) for L, p, role, _, _, store, _ in ctx["visits"]
                            if role == "core" and p > 0 and "router_logits" in store]
            if core_adapted:
                w_div = float(self.lam_router_div) / float(len(core_adapted))
                for L, p, store in core_adapted:
                    p0_list = ctx["p0_router_probs"].get(L)
                    if p0_list is None:
                        continue
                    cots_r = []
                    for r in range(len(rows)):
                        lv, dz = router_div_loss_and_grad(store["router_logits"][r], p0_list[r],
                                                          target=self.router_div_target, weight=w_div)
                        rdiv_vals[r].append(lv)
                        cots_r.append(dz)
                    router_div_cots[(L, p)] = cots_r

        # Recurrent Loop Dynamics (RLD) soft floor + ceiling on inter-pass update ratio
        rld_d_states = {}
        rld_vals = [[] for _ in range(len(rows))]
        if float(self.lam_rld) > 0.0 and self.passes > 1 and ctx.get("pass_states"):
            ps = ctx["pass_states"]
            w_rld = float(self.lam_rld) / float(max(1, self.passes - 1))
            for p_idx in range(1, self.passes):
                if p_idx not in ps or (p_idx - 1) not in ps:
                    continue
                for r in range(len(rows)):
                    lv, dsc, dsp = rld_loss_and_grads(
                        ps[p_idx][r], ps[p_idx - 1][r],
                        floor=self.rld_floor, ceiling=self.rld_ceiling, weight=w_rld,
                    )
                    rld_vals[r].append(lv)
                    if p_idx not in rld_d_states:
                        rld_d_states[p_idx] = [None] * len(rows)
                    rld_d_states[p_idx][r] = (
                        dsc if rld_d_states[p_idx][r] is None else (rld_d_states[p_idx][r] + dsc)
                    )
                    if (p_idx - 1) >= 1 or not self.stem:
                        if (p_idx - 1) not in rld_d_states:
                            rld_d_states[p_idx - 1] = [None] * len(rows)
                        rld_d_states[p_idx - 1][r] = (
                            dsp if rld_d_states[p_idx - 1][r] is None else (rld_d_states[p_idx - 1][r] + dsp)
                        )

        flips0 = block.STATS["route_flips_recompute"]
        per, lg = self._backward_rows(ctx, lora, scale, state, d_out, d_pre,
                                      inter_d_states=inter_d_states, router_div_cots=router_div_cots,
                                      rld_d_states=rld_d_states)
        for i in range(len(rows)):
            if inter_coda_lg[i]:
                lg[i]["coda"] = _add(lg[i]["coda"], inter_coda_lg[i])
            if inter_coda_per[i]:
                per[i] = _add(per[i], inter_coda_per[i])
            if halt_grads[i] is not None:
                lg[i]["halt"] = halt_grads[i]
        if comp is not None:
            for i in range(len(rows)):
                per[i].setdefault(self.spec_kv_source, {})[T.COMP] = self._comp_grads(comp, state["comp_x"][i],
                                                                                       state["d_shared_kv"][i])
            self.last_d_shared_kv = state.pop("d_shared_kv")
        flips = block.STATS["route_flips_recompute"] - flips0
        out = []
        for i in range(len(rows)):
            infos[i].update(
                route_flips_recompute=flips,
                loop_grads=self._loop_grads_np(lg[i]) if self.loop else {},
                route_idx={L: np.array(v[i]).astype(np.int16) for L, v in routes.items()},
            )
            if rdiv_vals[i]:
                infos[i]["router_div"] = float(np.mean(rdiv_vals[i]))
            if rld_vals[i]:
                infos[i]["rld"] = float(np.mean(rld_vals[i]))
            out.append((per[i], infos[i]))
        return out

    def rows_grads(self, rows, lora, scale, token_scale_fns):
        """Looped twin of Model.rows_grads (per-token NLL cotangents): [(LoRA grads, info)] per row."""
        def head_fn(i, h, pre, _teacher):
            r = rows[i]
            nll, nll_sum, dh, dpre, cot = row_head_tokens(h, pre, self.norm, self.cfg["rms_norm_eps"],
                                                          r["input_ids"], r["loss_start"], self.head,
                                                          token_scale_fns[i])
            return dh, dpre, {"logp": -nll, "nll_sum": nll_sum, "cot": cot}
        return self.rows_grads_fn(rows, lora, scale, head_fn)

    def row_grads(self, row, lora, scale, token_scale_fn):
        return self.rows_grads([row], lora, scale, [token_scale_fn])[0]

    def routing(self, row, lora, scale):
        raise NotImplementedError("the routing dump is not loop-aware")
