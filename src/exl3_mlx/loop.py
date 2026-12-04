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
LOOP_FORMAT = "exl3-mlx-dsv41-loop-v1"
ENTRY_TOKEN_CHUNK = 512
MODES = ("tied", "separate", "stem")


# ---------------------------------------------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class LoopSpec:
    core_start: int
    core_end: int  # exclusive
    passes: int = 2  # trained passes (T >= 2)
    lora_mode: str = "tied"  # tied | separate | stem
    entry_rank: int = 64
    seed: int = 4242
    lora_rank: int = 16  # stem mode: rank of the core / coda LoRA
    coda_lora_layers: int | None = None  # None = all coda layers; >= 0 = first N coda layers (rest stay frozen base)
    b_init_scale: float = 0.0  # 0 = legacy 1e-3; > 0 (e.g. 8.0 for --sushi-compat) -> b std = b_init_scale / sqrt(r)
    delta_rms_match: bool = False  # True = rms_match(delta, stop_gradient(af)) gated by tanh(gm)

    @property
    def core(self):
        return tuple(range(int(self.core_start), int(self.core_end)))

    def check(self, layers):
        layers = tuple(int(L) for L in layers)
        if self.lora_mode not in MODES:
            raise ValueError(f"lora_mode {self.lora_mode!r}: one of {MODES}")
        if int(self.passes) < 2:
            raise ValueError("a loop trains at least 2 passes")
        if int(self.entry_rank) < 1 or int(self.lora_rank) < 1:
            raise ValueError("entry_rank and lora_rank >= 1")
        if not self.core or any(L not in layers for L in self.core):
            raise ValueError(f"core {self.core_start}..{self.core_end - 1} must lie inside the trained layers {layers}")
        coda = tuple(L for L in layers if L >= self.core_end)
        if self.coda_lora_layers is not None and not (0 <= int(self.coda_lora_layers) <= len(coda)):
            raise ValueError(f"coda_lora_layers {self.coda_lora_layers} outside 0..{len(coda)}")
        if float(self.b_init_scale) < 0.0:
            raise ValueError(f"b_init_scale {self.b_init_scale} must be >= 0")
        return self

    def split(self, layers):
        layers = tuple(int(L) for L in layers)
        return (tuple(L for L in layers if L < self.core_start), self.core,
                tuple(L for L in layers if L >= self.core_end))

    def coda_adapted(self, coda):
        coda = tuple(int(L) for L in coda)
        return coda if self.coda_lora_layers is None else coda[:int(self.coda_lora_layers)]

    def to_json(self):
        d = asdict(self)
        if d.get("coda_lora_layers") is None:
            d.pop("coda_lora_layers", None)
        if not d.get("b_init_scale"):
            d.pop("b_init_scale", None)
        if not d.get("delta_rms_match"):
            d.pop("delta_rms_match", None)
        return d

    @classmethod
    def from_json(cls, d):
        keys = ("core_start", "core_end", "passes", "lora_mode", "entry_rank", "seed", "lora_rank",
                "coda_lora_layers", "b_init_scale", "delta_rms_match")
        return cls(**{k: d[k] for k in keys if k in d})


# ---------------------------------------------------------------------------------------------------------------- entry
def _rms(x):
    return mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + ENTRY_EPS)


def rms_match(src, ref):
    """src with its RMS over the last axis matched to ref's per row (fp32 in, as the caller casts)."""
    return src * (_rms(ref) / _rms(src))


def entry_apply(anchor, s, gs, gm, a, b, *, force_carry=False, delta_rms_match=False):
    """Workspace entry per stream: anchor, s [S, hc, D] (bf16) -> [S, hc, D] in anchor's dtype (fp32 inside).
    force_carry=True (Anchor-Carry Dropout): overrides gs_eff = 1.0 (x = s_hat + gm_term) while keeping na in [ns, na].
    delta_rms_match=True: scales delta to ref_af = stop_gradient(af) RMS and bounds gm via tanh(gm)."""
    af, sf = anchor.astype(mx.float32), s.astype(mx.float32)
    ref_af = mx.stop_gradient(af) if delta_rms_match else af
    ns, na = sf / _rms(sf), af / _rms(af)
    s_hat = ns * (_rms(ref_af) / _rms(ns))
    delta = (mx.concatenate([ns, na], axis=-1) @ a) @ b
    gs_eff = 1.0 if force_carry else mx.tanh(gs)
    gm_term = mx.tanh(gm) * rms_match(delta, ref_af) if delta_rms_match else gm * delta
    out = af + gs_eff * (s_hat - af) + gm_term
    return out.astype(anchor.dtype)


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


def entry_is_zero(e):
    return not (bool(mx.any(e["gs"] != 0).item()) or bool(mx.any(e["gm"] != 0).item()))


def entry_forward(anchor, s, e, *, zero=None, chunk=ENTRY_TOKEN_CHUNK, force_carry=False, delta_rms_match=False):
    """Token-chunked entry (every op is per token). zero=True returns the anchor itself unless force_carry=True."""
    if not force_carry and (zero if zero is not None else entry_is_zero(e)):
        return anchor
    parts = [entry_apply(anchor[c0:c0 + chunk], s[c0:c0 + chunk], e["gs"], e["gm"], e["a"], e["b"],
                         force_carry=force_carry, delta_rms_match=delta_rms_match)
             for c0 in range(0, anchor.shape[0], chunk)]
    out = mx.concatenate(parts, axis=0)
    mx.eval(out)
    return out


def entry_vjp(anchor, s, e, d_out, *, chunk=ENTRY_TOKEN_CHUNK, force_carry=False, delta_rms_match=False):
    """(d anchor, d s, {name: d param fp32}) of entry_apply given d_out (anchor's dtype), token-chunked; the parameter
    grads are summed over chunks in fp32."""
    da_parts, ds_parts, acc = [], [], None
    for c0 in range(0, anchor.shape[0], chunk):
        prim = [anchor[c0:c0 + chunk], s[c0:c0 + chunk], e["gs"], e["gm"], e["a"], e["b"]]
        _, g = mx.vjp(lambda a_, s_, gs, gm, A, B: entry_apply(a_, s_, gs, gm, A, B, force_carry=force_carry,
                                                               delta_rms_match=delta_rms_match),
                      prim, [d_out[c0:c0 + chunk]])
        mx.eval(*g)
        da_parts.append(g[0])
        ds_parts.append(g[1])
        pg = [x.astype(mx.float32) for x in g[2:]]
        acc = pg if acc is None else [x + y for x, y in zip(acc, pg)]
    mx.eval(*acc)
    return mx.concatenate(da_parts, axis=0), mx.concatenate(ds_parts, axis=0), dict(zip(ENTRY_NAMES, acc))


# ---------------------------------------------------------------------------------------------------------------- params
def init_lora_any(weights, layers, sites, rank, seed):
    """stqtrain.init_lora's contract (A ~ U(+-1/sqrt(in)), B = 0, numpy PCG64(seed) in (layer, site, group) order) with
    the wo_a group count read from the weights (stqtrain assumes the release's 8)."""
    g = np.random.default_rng(int(seed))
    out = {}
    for L in layers:
        W, d = weights[L], {}
        for s in block.SITES:
            if s not in sites:
                continue
            if s == "wo_a":
                din, dout = W.wo_a[0].m.shape
                a = np.stack([g.uniform(-1, 1, (din, rank)).astype(np.float32) / np.float32(math.sqrt(din))
                              for _ in range(len(W.wo_a))])
                d[s] = (mx.array(a), mx.zeros((len(W.wo_a), rank, dout), dtype=mx.float32))
            else:
                din, dout = getattr(W, s).m.shape
                a = g.uniform(-1, 1, (din, rank)).astype(np.float32) / np.float32(math.sqrt(din))
                d[s] = (mx.array(a), mx.zeros((rank, dout), dtype=mx.float32))
        out[L] = d
    return out


def _entry_b_std(spec):
    r = int(spec.entry_rank)
    scale = float(spec.b_init_scale)
    if spec.delta_rms_match:
        return (scale if scale > 0.0 else 1.0) / math.sqrt(r)
    if scale > 0.0:
        return scale / math.sqrt(r)
    return 1e-3


def init_loop(spec, lora, hidden, hc_mult=4, *, weights=None, coda=(), sites=block.SITES):
    """Fresh loop parameters from numpy PCG64(spec.seed) (B20's own init draw is untouched): per extra pass q, gs = gm =
    0 [hc, D], A ~ N(0, 1/(2D)) [2D, r], B ~ N(0, _entry_b_std(spec)^2) [r, D].
    separate: each pass q starts as an exact copy of the core layers' LoRA (pass q repeats pass 0 until the gates open).
    stem: a core LoRA (shared by passes >= 1) and a coda LoRA over spec.coda_adapted(coda), B = 0."""
    g = np.random.default_rng(int(spec.seed))
    r = int(spec.entry_rank)
    b_std = _entry_b_std(spec)
    entry = {}
    for q in range(1, int(spec.passes)):
        a = (g.standard_normal((2 * hidden, r)) / math.sqrt(2 * hidden)).astype(np.float32)
        b = (g.standard_normal((r, hidden)) * b_std).astype(np.float32)
        entry[q] = {"gs": mx.zeros((hc_mult, hidden), dtype=mx.float32),
                    "gm": mx.zeros((hc_mult, hidden), dtype=mx.float32), "a": mx.array(a), "b": mx.array(b)}
    loop = {"entry": entry}
    if spec.lora_mode == "separate":
        loop["lora"] = {q: {L: {s: tuple(mx.array(np.array(x)) for x in ab) for s, ab in lora[L].items()}
                            for L in spec.core} for q in range(1, int(spec.passes))}
    if spec.lora_mode == "stem":
        if weights is None:
            raise ValueError("stem mode needs the layer weights to size its LoRA")
        loop["core_lora"] = init_lora_any(weights, spec.core, sites, int(spec.lora_rank), int(spec.seed) + 1)
        loop["coda_lora"] = init_lora_any(weights, spec.coda_adapted(coda), sites, int(spec.lora_rank),
                                          int(spec.seed) + 2)
    return loop


def loop_to_tensors(loop):
    """{flat key: fp32 numpy}: loop.entry.p<q>.<gs|gm|a|b>, (separate) loop.p<q>.<adapter key>, (stem)
    loop.core.<adapter key> / loop.coda.<adapter key>."""
    out = {}
    for q, e in loop["entry"].items():
        for k in ENTRY_NAMES:
            out[f"loop.entry.p{int(q)}.{k}"] = np.array(e[k], np.float32)
    for q, d in (loop.get("lora") or {}).items():
        for k, v in T.lora_to_tensors(d).items():
            out[f"loop.p{int(q)}.{k}"] = v
    for part in ("core", "coda"):
        for k, v in T.lora_to_tensors(loop.get(f"{part}_lora") or {}).items():
            out[f"loop.{part}.{k}"] = v
    return out


def lora_from_flat(tensors, layers):
    """{adapter key: array} -> {L: {site: (a, b)}} for the attention + shared-expert sites present among the keys
    (wo_a groups counted from the keys, not assumed); the inverse of stqtrain.lora_to_tensors on those sites."""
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
            elif T.adapter_key(L, s, "a") in tensors:
                d[s] = (mx.array(tensors[T.adapter_key(L, s, "a")]), mx.array(tensors[T.adapter_key(L, s, "b")]))
        out[L] = d
    return out


def _layers_of(keys):
    return sorted({int(k.split(".")[1]) for k in keys if k.startswith("blocks.")})


def tensors_to_loop(tensors, spec, sites=None):
    """Inverse of loop_to_tensors for `spec`; refuses a missing or extra tensor."""
    entry = {}
    for q in range(1, int(spec.passes)):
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
    if set(loop_to_tensors(loop)) != set(tensors):
        raise ValueError(f"loop tensors do not match spec {spec}: extra/missing "
                         f"{sorted(set(tensors) ^ set(loop_to_tensors(loop)))[:6]}")
    return loop


def is_loop_key(k):
    return k.startswith("loop.")


def is_gate_key(k):
    """The 1-D-like gate parameters (no weight decay, gate lr): the entries' gs / gm."""
    return k.startswith("loop.entry.") and k.rsplit(".", 1)[-1] in ("gs", "gm")


def entry_stats(loop):
    out = {}
    for q, e in loop["entry"].items():
        gs, gm = np.array(e["gs"], np.float32), np.array(e["gm"], np.float32)
        th = np.tanh(gs)
        ath = np.abs(th)
        out[f"p{q}"] = {
            "gs_absmax": float(np.abs(gs).max()),
            "gs_mean_abs": float(np.abs(gs).mean()),
            "gs_tanh_mean_abs": float(ath.mean()),
            "gs_tanh_p95": float(np.percentile(ath, 95)),
            "gs_tanh_max": float(ath.max()),
            "gs_tanh_signed_mean": float(th.mean()),
            "gm_absmax": float(np.abs(gm).max()),
            "gm_mean_abs": float(np.abs(gm).mean()),
            "b_norm": float(np.linalg.norm(np.array(e["b"], np.float32))),
        }
    return out


def save_loop(directory, spec, loop, *, training=None):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=False)
    tensors = loop_to_tensors(loop)
    for k, t in tensors.items():
        if not np.isfinite(t).all():
            raise ValueError(f"{k}: loop tensors must be finite")
    sha = T.save_tensors(tensors, d / "loop.safetensors")
    entry_desc = (
        "per hc stream: x = a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + tanh(gm) * rms_match(concat[rms_norm(s), "
        "rms_norm(a)] @ A @ B, stop_grad(a)); pre_lag of every pass = the anchor's"
        if spec.delta_rms_match else
        "per hc stream: x = a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + gm * (concat[rms_norm(s), "
        "rms_norm(a)] @ A @ B); pre_lag of every pass = the anchor's"
    )
    cfg = {"format": LOOP_FORMAT, "loop_sha256": sha, "spec": spec.to_json(), "training": training or {},
           "entry": entry_desc, "pass_lora": spec.lora_mode}
    (d / "loop_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


def load_loop(directory, sites=None):
    d = Path(directory)
    cfg = json.loads((d / "loop_config.json").read_text())
    if cfg.get("format") != LOOP_FORMAT:
        raise ValueError(f"{d}: format {cfg.get('format')} != {LOOP_FORMAT}")
    if T.file_sha256(d / "loop.safetensors") != cfg["loop_sha256"]:
        raise ValueError(f"{d}: loop.safetensors sha256 mismatch")
    spec = LoopSpec.from_json(cfg["spec"])
    return spec, tensors_to_loop(T.load_tensors(d / "loop.safetensors"), spec, sites)


def zero_loop(loop):
    """The same structure with the entry gates at zero (references / ablations)."""
    out = dict(loop)
    out["entry"] = {q: dict(e, gs=mx.zeros(e["gs"].shape, dtype=mx.float32),
                            gm=mx.zeros(e["gm"].shape, dtype=mx.float32)) for q, e in loop["entry"].items()}
    return out


def anchor_only_loop(loop):
    """The entries with the looped state cut out: gs = 0 and the state half of the mixer (a[:D], the rows that read the
    normalized s) = 0, keeping gm, the anchor half a[D:] and b. Pass p >= 1 then recomputes the core from
    anchor + gm * (na @ a[D:]) @ b, an input adapter that sees no earlier pass. zero_loop removes that adapter as well, so
    nll(gates 0) - nll(trained) credits the loop with adapter capacity; nll(anchor-only) - nll(trained) is what the
    looped state itself contributes (review 2026-11-28)."""
    out = dict(loop)
    ent = {}
    for q, e in loop["entry"].items():
        a = e["a"]
        d = a.shape[0] // 2
        ent[q] = dict(e, gs=mx.zeros(e["gs"].shape, dtype=mx.float32),
                      a=mx.concatenate([mx.zeros((d, a.shape[1]), dtype=a.dtype), a[d:]], axis=0))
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


def clip_and_adam_groups(params, grads_sum, n_div, opt, *, lr_of, group_of=None, wd_of=None, frozen_of=None,
                         step_of=None, clip=1.0, b1=0.9, b2=0.999, eps=1e-8):
    """T.clip_and_adam with a per-key learning rate (lr_of(key)), optional per-group clipping (group_of(key) ->
    hashable; None = one global norm), optional decoupled weight decay (wd_of(key), AdamW), and optional frozen_of(key)
    (keys returning True are skipped completely: excluded from norm clipping, m/v untouched, params bit-identical)."""
    keys = sorted(params)
    is_froz = (lambda _k: False) if frozen_of is None else frozen_of
    active_keys = [k for k in keys if not is_froz(k)]
    g = {k: (grads_sum[k] / np.float32(n_div)).astype(np.float32) for k in keys}
    if not all(np.isfinite(g[k]).all() for k in active_keys):
        raise FloatingPointError("non-finite gradient; optimizer not updated")
    raw = dict(g)
    total = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in active_keys))
    grp = (lambda k: None) if group_of is None else group_of
    scales, group_norms = {}, {}
    for gk in sorted({grp(k) for k in keys}, key=str):
        ks = [k for k in active_keys if grp(k) == gk]
        norm = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in ks)) if ks else 0.0
        group_norms[str(gk)] = norm
        scales[gk] = min(clip / (norm + 1e-6), 1.0) if ks else 1.0
        if scales[gk] < 1.0:
            for k in ks:
                g[k] = (g[k] * np.float32(scales[gk])).astype(np.float32)
    scale = scales.get(False, scales.get(None, 1.0))
    t = opt["t"] + 1
    new = {}
    for k in keys:
        if is_froz(k):
            new[k] = params[k].copy()
            continue
        tk = int(step_of(k, t)) if step_of is not None else t
        c2 = np.float32(1) / np.sqrt(np.float32(1) - np.float32(b2) ** np.float32(tk))
        c1 = np.float32(lr_of(k)) / (np.float32(1) - np.float32(b1) ** np.float32(tk))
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


# ---------------------------------------------------------------------------------------------------------------- head
def _logits(x, head):
    return (x.astype(mx.bfloat16) @ head.T).astype(mx.float32)  # suffix._chunk_logits arithmetic


def teacher_topk(model, h, pre, positions, k=128, extra_ids=(), chunk=32):
    """Teacher top-k token ids / log-probs at the hidden positions `positions` (numpy int), plus the log-probs of
    `extra_ids` (e.g. </think>) there: the frozen-reference half of the looped-Qwen sparse KL anchor."""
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
        mx.eval(idx[-1], lp[-1], *ex[-1:])
    cat = lambda xs: mx.concatenate(xs, axis=0) if xs else None  # noqa: E731
    return cat(idx), cat(lp), cat(ex)


def head_ce_kl(model, h, pre, ids, loss_start, *, ce_w, kl=None, stop=None, chunk=32):
    """Loss and (d h, d pre) of one row's head: sum_t ce_w[t] * NLL_t over the supervised span (ids[loss_start:]) +
    kl['w'] * mean over kl['rel'] positions of the looped-Qwen sparse KL(teacher top-k || student) (with the tail mass)
    + stop['w'] * mean over stop['mask'] positions of relu(logp(stop_id) - teacher logp(stop_id))^2 (the v3 one-sided
    </think> guard). Positions are supervised-span relative. Gradients by autodiff per row chunk (the head and the KL
    are cheap next to the layers), then the VJP of the final collapse."""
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
    st_mask = np.asarray(stop["mask"], bool) if stop else np.zeros(n, bool)
    n_kl, n_st = max(1, len(kl_rel)), max(1, int(st_mask.sum()))
    parts, tot = [], {"ce": 0.0, "kl": 0.0, "stop": 0.0, "nll": np.zeros(n, np.float32)}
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
                idx = kl["idx"][mx.array(jj)]
                rlp = kl["lp"][mx.array(jj)]
                s_top = mx.take_along_axis(lg[rr], idx, axis=-1) - lse[rr][:, None]
                p_top = mx.exp(rlp)
                kl_top = mx.sum(p_top * (rlp - s_top), axis=-1)
                p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
                q_tail = mx.maximum(1.0 - mx.minimum(mx.sum(mx.exp(s_top), axis=-1), 1.0 - 1e-7), 1e-7)
                klv = mx.sum(kl_top + mx.maximum(p_tail * (mx.log(p_tail) - mx.log(q_tail)), 0.0))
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
        loss, ce, klv, stv, nll = outs
        mx.eval(dx, loss, ce, klv, stv, nll)
        parts.append(dx)
        tot["ce"] += float(ce.item())
        tot["kl"] += float(klv.item())
        tot["stop"] += float(stv.item())
        tot["nll"][c0:c1] = np.array(nll, np.float32)
    drows = mx.concatenate(parts, axis=0).astype(hidden.dtype)
    dhidden = mx.concatenate([mx.zeros((ls - 1, *hidden.shape[1:]), dtype=hidden.dtype), drows], axis=0)
    _, (dh, dpre) = mx.vjp(lambda a, b: final_collapse(a, b, model.norm, model.cfg["rms_norm_eps"]), [h, pre],
                           [dhidden])
    mx.eval(dh, dpre)
    info = {"ce_sum": tot["ce"], "kl_mean": tot["kl"] / n_kl if kl else 0.0,
            "stop_mean": tot["stop"] / n_st if stop else 0.0, "nll": tot["nll"], "n": n}
    return dh, dpre, info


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
        self._zero = {q: entry_is_zero(e) for q, e in loop["entry"].items()}
        return self

    def new_loop(self, lora=None, sites=block.SITES):
        """init_loop for this model (stem mode sizes its LoRA from the weights)."""
        return init_loop(self.spec, lora or {}, self.cfg["hidden_size"], self.cfg["hc_mult"], weights=self.weights,
                         coda=self.coda, sites=sites)

    def _q(self, p):
        return min(int(p), int(self.spec.passes) - 1)

    @property
    def stem(self):
        return self.spec.lora_mode == "stem"

    def _role_lora(self, lora, L, p, role):
        mode = self.spec.lora_mode
        if mode == "stem":
            if role == "core" and (p > 0 or self.control):
                return self.loop["core_lora"][L]
            if role == "coda" and (self.passes > 1 or self.control):
                return self.loop["coda_lora"].get(L, {})
            return {}
        if role == "core" and p > 0 and mode == "separate":
            return self.loop["lora"][self._q(p)][L]
        return lora[L]

    def _trainable(self, role, p):
        if not self.stem:
            return True
        if self.control:
            return role in ("core", "coda")
        return (role == "core" and p > 0) or (role == "coda" and self.passes > 1)

    def _need_loop(self):
        if (self.passes > 1 or self.control) and self.loop is None:  # else one pass reads no loop parameter
            raise ValueError("passes > 1 needs set_loop(params)")

    # ---- chain
    def _forward_rows(self, hs, pres, state, lora, scale, keep, *, force_carry=False):
        """Layer-major looped chain over a sub-batch. Returns (h_last, pre_last, ctx); ctx holds the stores of the
        trainable visits (keep=True), the anchor, every pass's input s_{p-1}, and s_0 with its selection state (the T = 1
        teacher's start)."""
        self._need_loop()
        visits, m_prev = [], {}
        fc = bool(force_carry and keep and not self.control)
        drm = bool(self.spec.delta_rms_match)

        def run(L, p, role, hs, pres):
            train = keep and self._trainable(role, p)
            layer = Layer(self.weights[L], scale, keep_ffn_side=self.keep_ffn_side if train else False,
                          keep_attn_side=train and getattr(self, "keep_attn_side", False))
            outs, nxt, store = layer.forward(hs, pres, self._role_lora(lora, L, p, role), state)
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
                e = self.loop["entry"][q]
                hs = [entry_forward(anchor[0][r], hs[r], e, zero=self._zero[q], force_carry=fc, delta_rms_match=drm)
                      for r in range(len(hs))]
                pres = anchor[1]
                state["selected"] = list(sel0)
            for L in self.core:
                hs, pres = run(L, p, "core", hs, pres)
            if p == 0:
                s0, sel_p0 = (hs, pres), list(state["selected"])
            if p == cd_at:
                cd_ref = hs
        if cd_ref is not None:  # the coda reads the extrapolated streams; its collapse weights stay the last pass's
            hs = [loop_cd(h, r, self.loop_cd_omega) for h, r in zip(hs, cd_ref)]
        for L in self.coda:
            hs, pres = run(L, 0, "coda", hs, pres)
        return hs, pres, {"visits": visits, "anchor": anchor, "m_prev": m_prev, "s0": s0, "sel_p0": sel_p0,
                          "sel0": sel0, "passes": self.passes, "force_carry": fc}

    def teacher_states(self, ctx, lora, scale, state):
        """(h, pre) per row of the ONE-pass chain continued from s_0 through the coda: in stem mode the coda carries no
        adapter, so this is the stock model's final state (looped-Qwen's free T = 1 reference); otherwise the current
        adapters' T = 1."""
        if self.control:  # the control's pass 0 carries adapters: recompute the stock core from the anchor
            hs, pres = ctx["anchor"]
            state["selected"] = list(ctx["sel0"])
            for L in self.core:
                hs, pres, _ = Layer(self.weights[L], scale, keep_ffn_side=False).forward(hs, pres, {}, state)
        else:
            hs, pres = ctx["s0"]
            state["selected"] = list(ctx["sel_p0"])
        for L in self.coda:
            layer = Layer(self.weights[L], scale, keep_ffn_side=False)
            hs, pres, _ = layer.forward(hs, pres, {} if self.stem else lora[L], state)
        return hs, pres

    def _acc_grad(self, per_r, lg_r, L, p, role, g):
        if self.stem:
            part = "core" if role == "core" else "coda"
            lg_r[part][L] = _add(lg_r[part].get(L), g)
        elif role == "core" and p > 0 and self.spec.lora_mode == "separate":
            d = lg_r["lora"].setdefault(self._q(p), {})
            d[L] = _add(d.get(L), g)
        else:
            per_r[L] = _add(per_r.get(L), g)

    def _backward_rows(self, ctx, lora, scale, state, d_out, d_pre):
        """Reverse of _forward_rows over the trainable visits. Returns (per-row LoRA grads {L: {site: (da, db)}},
        per-row loop grads (nested))."""
        n = len(d_out)
        stem = self.stem
        per = [dict() for _ in range(n)]
        lg = [{"entry": {}, "lora": {}, "core": {}, "coda": {}} for _ in range(n)]
        visits = ctx["visits"]
        anchor_h = ctx["anchor"][0]
        passes = ctx["passes"]
        idx = [len(visits)]

        def back(role, p, d_out, d_pre):
            idx[0] -= 1
            L, p_, role_, hs, pres, store, layer = visits[idx[0]]
            if (role_, p_) != (role, p):
                raise AssertionError(f"backward visit order: got {role_}/{p_}, expected {role}/{p}")
            visits[idx[0]] = None
            d_h, d_p, rg = layer.backward(hs, pres, self._role_lora(lora, L, p, role), state, store, d_out, d_pre,
                                          per_row=True)
            for r, g in enumerate(rg):
                self._acc_grad(per[r], lg[r], L, p, role, g)
            return d_h, d_p

        if self._trainable("coda", 0):
            for _ in self.coda:
                d_out, d_pre = back("coda", 0, d_out, d_pre)
        da_h, da_pre = [None] * n, [None] * n
        for p in reversed(range(passes)):
            if stem and p == 0 and not self.control:
                break
            for _ in self.core:
                d_out, d_pre = back("core", p, d_out, d_pre)
            if not stem:
                for r in range(n):  # pass p's input pre_lag is the anchor's
                    da_pre[r] = d_pre[r] if da_pre[r] is None else da_pre[r] + d_pre[r]
            if p == 0:
                for r in range(n):
                    da_h[r] = d_out[r] if da_h[r] is None else da_h[r] + d_out[r]
                break
            q = self._q(p)
            e = self.loop["entry"][q]
            fc = bool(ctx.get("force_carry", False))
            drm = bool(self.spec.delta_rms_match)
            d_prev = []
            for r in range(n):
                dah, dsr, gp = entry_vjp(anchor_h[r], ctx["m_prev"][p][r], e, d_out[r],
                                         force_carry=fc, delta_rms_match=drm)
                if not stem:
                    da_h[r] = dah if da_h[r] is None else da_h[r] + dah
                lg[r]["entry"][q] = _add(lg[r]["entry"].get(q), gp)
                d_prev.append(dsr)
            if stem and p == 1:
                break  # s_0 and the anchor are detached
            d_out, d_pre = d_prev, None  # pass p-1's last ffn_pre feeds nothing (every pass reads the anchor's pre)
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
            for k in ENTRY_NAMES:
                full[f"loop.entry.p{q}.{k}"] = np.array(d[k], np.float32)
        for q, d in lgr["lora"].items():
            for k, v in T.lora_to_tensors(d).items():
                full[f"loop.p{q}.{k}"] = v
        for part in ("core", "coda"):
            for k, v in T.lora_to_tensors(lgr[part]).items():
                full[f"loop.{part}.{k}"] = v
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
        """Exact frozen prefix for stem-mode eval (frozen spec + prelude + pass-0 stock core).
        Returns {anchor, sel0, s0, sel_p0, state} reusable across T=1, T>=2, gates0, anchor_only, and
        control_t1 (which reuses anchor/sel0) with zero approximation."""
        if not self.stem or self.control:
            raise ValueError("eval_prefix_group requires stem=True and control=False")
        hs, pres, state = self._load_rows(rows, None)
        for L in self.prelude:
            hs, pres, _ = Layer(self.weights[L], scale, keep_ffn_side=False).forward(hs, pres, {}, state)
        anchor = (hs, pres)
        sel0 = list(state["selected"])
        for L in self.core:
            hs, pres, _ = Layer(self.weights[L], scale, keep_ffn_side=False).forward(hs, pres, {}, state)
        s0 = (hs, pres)
        sel_p0 = list(state["selected"])
        mx.eval(*anchor[0], *anchor[1], *s0[0], *s0[1])
        return {"anchor": anchor, "sel0": sel0, "s0": s0, "sel_p0": sel_p0, "state": state}

    def final_states_from_prefix(self, prefix, scale, *, control_t1=False):
        """Exact forward-only continuation of final_states from a cached eval_prefix_group."""
        if not self.stem:
            raise ValueError("final_states_from_prefix requires stem=True")
        self._need_loop()
        ctl = bool(control_t1 or self.control)
        anchor = prefix["anchor"]
        sel0 = prefix["sel0"]
        state = prefix["state"]
        empty_lora = {L: {} for L in self.layers}
        drm = bool(self.spec.delta_rms_match)
        keep_ctl = self.control
        self.control = ctl
        try:
            if ctl:
                hs, pres = anchor
                state["selected"] = list(sel0)
                for L in self.core:
                    hs, pres, _ = Layer(self.weights[L], scale, keep_ffn_side=False).forward(
                        hs, pres, self._role_lora(empty_lora, L, 0, "core"), state
                    )
            else:
                hs, pres = prefix["s0"]
                state["selected"] = list(prefix["sel_p0"])
                cd_at = loop_cd_pass(self.loop_cd_omega, self.loop_cd_ref, self.passes)
                cd_ref = hs if cd_at == 0 else None
                for p in range(1, self.passes):
                    q = self._q(p)
                    e = self.loop["entry"][q]
                    hs = [
                        entry_forward(anchor[0][r], hs[r], e, zero=self._zero[q], delta_rms_match=drm)
                        for r in range(len(hs))
                    ]
                    pres = anchor[1]
                    state["selected"] = list(sel0)
                    for L in self.core:
                        hs, pres, _ = Layer(self.weights[L], scale, keep_ffn_side=False).forward(
                            hs, pres, self._role_lora(empty_lora, L, p, "core"), state
                        )
                    if p == cd_at:
                        cd_ref = hs
                if cd_ref is not None:
                    hs = [loop_cd(h, r, self.loop_cd_omega) for h, r in zip(hs, cd_ref)]
            for L in self.coda:
                hs, pres, _ = Layer(self.weights[L], scale, keep_ffn_side=False).forward(
                    hs, pres, self._role_lora(empty_lora, L, 0, "coda"), state
                )
            return hs, pres
        finally:
            self.control = keep_ctl

    def logprobs_from_prefix(self, rows, prefix, scale, *, control_t1=False):
        """Exact continuation of logprobs_batched from a cached eval_prefix_group."""
        hs, pres = self.final_states_from_prefix(prefix, scale, control_t1=control_t1)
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

    def rows_grads_fn(self, rows, lora, scale, head_fn, *, teacher=False, force_carry=False):
        """Generic looped rows_grads: head_fn(i, h, pre, teacher_state_or_None) -> (d h, d pre, info) per row.
        Returns [(LoRA grads, info)] in row order with info['loop_grads'] = {flat key: fp32}."""
        comp = self._comp_for(lora, scale)
        hs, pres, state = self._load_rows(rows, comp)
        if comp is not None:
            state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32) for kv in state["shared_kv"]]
        hs, pres, ctx = self._forward_rows(hs, pres, state, lora, scale, keep=True, force_carry=force_carry)
        if not ctx["visits"]:
            raise ValueError("nothing to train at this depth (stem mode at T = 1)")
        routes = {}
        for L, p, role, _, _, store, _ in ctx["visits"]:  # the last visit of a layer (the final pass) names its routes
            routes[L] = store["idx"]
        th, tp = self.teacher_states(ctx, lora, scale, state) if teacher else (None, None)
        d_out, d_pre, infos = [], [], []
        for i in range(len(rows)):
            dh, dpre, info = head_fn(i, hs[i], pres[i], None if th is None else (th[i], tp[i]))
            mx.eval(dh, dpre)
            d_out.append(dh)
            d_pre.append(dpre)
            infos.append(info)
        del th, tp
        flips0 = block.STATS["route_flips_recompute"]
        per, lg = self._backward_rows(ctx, lora, scale, state, d_out, d_pre)
        if comp is not None:
            for i in range(len(rows)):
                per[i].setdefault(self.spec_kv_source, {})[T.COMP] = self._comp_grads(comp, state["comp_x"][i],
                                                                                       state["d_shared_kv"][i])
            self.last_d_shared_kv = state.pop("d_shared_kv")
        flips = block.STATS["route_flips_recompute"] - flips0
        out = []
        for i in range(len(rows)):
            infos[i].update(route_flips_recompute=flips, loop_grads=self._loop_grads_np(lg[i]) if self.loop else {},
                            route_idx={L: np.array(v[i]).astype(np.int16) for L, v in routes.items()})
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
