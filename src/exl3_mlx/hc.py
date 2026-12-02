"""Hyper-connections, rms_norm and the final collapse, ported from the spec (dsv41/hc.py at docs/SPEC_PIN).

Dtype policy (PLAN D13): math in fp32 inside each op; outputs cast back to the input's dtype exactly where the spec
casts (`.to(x.dtype)` / `.to(streams.dtype)` / `.to(value.dtype)`), so bf16-stored activations stay bf16.
HyperConnection returns fp32 (pre, post, comb), as the spec does.
"""
from __future__ import annotations

import mlx.core as mx

DEFAULT_NORM_EPS = 1e-20


def rms_norm(x, weight, eps: float = DEFAULT_NORM_EPS):
    f = x.astype(mx.float32)
    return (f * mx.rsqrt(mx.mean(f * f, axis=-1, keepdims=True) + eps) * weight).astype(x.dtype)


def sinkhorn(logits, *, iters: int = 20, eps: float = 1e-6):
    if iters < 1 or eps <= 0:
        raise ValueError("Sinkhorn needs positive iterations and epsilon")
    comb = mx.softmax(logits.astype(mx.float32), axis=-1) + eps
    comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
    for _ in range(1, iters):
        comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + eps)
        comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
    return comb


def hc_pre(streams, pre):
    return mx.sum(streams.astype(mx.float32) * pre[..., None], axis=-2).astype(streams.dtype)


def hc_post(value, residual, post, comb):
    mixed = mx.einsum("...jk,...jd->...kd", comb, residual.astype(mx.float32))
    return (post[..., None] * value.astype(mx.float32)[..., None, :] + mixed).astype(value.dtype)


class HyperConnection:
    """One mHC site (attn or ffn) of one layer: streams -> (pre, post, comb). Frozen parameters."""

    def __init__(self, weight, scale, bias, *, hc_mult=4, norm_eps=DEFAULT_NORM_EPS, sinkhorn_iters=20, eps=1e-6):
        mixes = (2 + hc_mult) * hc_mult
        if (weight.ndim != 2 or weight.shape[0] != mixes or weight.shape[1] % hc_mult
                or tuple(bias.shape) != (mixes,) or tuple(scale.shape) != (3,)):
            raise ValueError("Invalid hyper-connection parameter shapes")
        self.weight, self.scale, self.bias = (mx.stop_gradient(t.astype(mx.float32)) for t in (weight, scale, bias))
        self.hc_mult, self.norm_eps, self.sinkhorn_iters, self.eps = hc_mult, norm_eps, sinkhorn_iters, eps

    def __call__(self, streams, *, scale_delta=None, bias_delta=None):
        h = self.hc_mult
        flat = streams.astype(mx.float32).reshape(*streams.shape[:-2], -1)
        mixes = (flat @ self.weight.T) * mx.rsqrt(mx.mean(flat * flat, axis=-1, keepdims=True) + self.norm_eps)
        scale = self.scale if scale_delta is None else self.scale + scale_delta.astype(mx.float32)
        bias = self.bias if bias_delta is None else self.bias + bias_delta.astype(mx.float32)
        pre = mx.sigmoid(mixes[..., :h] * scale[0] + bias[:h]) + self.eps
        post = 2 * mx.sigmoid(mixes[..., h:2 * h] * scale[1] + bias[h:2 * h])
        comb = (mixes[..., 2 * h:] * scale[2] + bias[2 * h:]).reshape(*flat.shape[:-1], h, h)
        return pre, post, sinkhorn(comb, iters=self.sinkhorn_iters, eps=self.eps)


def final_collapse(h, pre, norm_weight, eps: float = DEFAULT_NORM_EPS):
    return rms_norm(hc_pre(h, pre), norm_weight, eps)
