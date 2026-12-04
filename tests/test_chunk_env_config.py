"""Tests for env-configurable chunk sizes in block, sparse, loop, and loop_eval."""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from exl3_mlx import block as B  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import sparse as SP  # noqa: E402
import loop_eval as LE  # noqa: E402
from test_block_synthetic import CFG, D, SynthW  # noqa: E402


def test_layer_chunk_defaults_and_env_overrides(monkeypatch):
    W = SynthW(seed=11)
    for k in ("EXL3_QUERY_CHUNK", "EXL3_TOKEN_CHUNK", "EXL3_EXPERT_CHUNK"):
        monkeypatch.delenv(k, raising=False)
    ly = B.Layer(W, scale=2.0)
    assert (ly.qc, ly.tc, ly.ec) == (16, 1024, 8)

    monkeypatch.setenv("EXL3_QUERY_CHUNK", "128")
    monkeypatch.setenv("EXL3_TOKEN_CHUNK", "4096")
    monkeypatch.setenv("EXL3_EXPERT_CHUNK", "32")
    ly_env = B.Layer(W, scale=2.0)
    assert (ly_env.qc, ly_env.tc, ly_env.ec) == (128, 4096, 32)

    # Explicit args always win over env.
    ly_exp = B.Layer(W, scale=2.0, query_chunk=32, token_chunk=512, expert_chunk=4)
    assert (ly_exp.qc, ly_exp.tc, ly_exp.ec) == (32, 512, 4)

    monkeypatch.setenv("EXL3_QUERY_CHUNK", "0")
    with pytest.raises(ValueError):
        B.Layer(W, scale=2.0)


def test_sparse_query_chunk_env_and_numerical_parity(monkeypatch):
    rng = np.random.default_rng(7)
    s, h, d, w, k = 96, 4, 32, 16, 8
    q = mx.array(rng.standard_normal((s, h, d)).astype(np.float32)).astype(mx.bfloat16)
    win = mx.array(rng.standard_normal((s, d)).astype(np.float32)).astype(mx.bfloat16)
    comp = mx.array(rng.standard_normal((24, d)).astype(np.float32)).astype(mx.bfloat16)
    sel = mx.array(rng.integers(0, 24, size=(s, k)).astype(np.int32))
    sink = mx.array(rng.standard_normal((h,)).astype(np.float32))
    cot = mx.array(rng.standard_normal((s, h, d)).astype(np.float32)).astype(mx.bfloat16)

    monkeypatch.setenv("EXL3_QUERY_CHUNK", "16")
    out16 = SP.core_forward(q, win, comp, sel, sink, w)
    dq16, dw16, dc16 = SP.core_backward(cot, q, win, comp, sel, sink, w, need_compressed=True)

    monkeypatch.setenv("EXL3_QUERY_CHUNK", "64")
    out64 = SP.core_forward(q, win, comp, sel, sink, w)
    dq64, dw64, dc64 = SP.core_backward(cot, q, win, comp, sel, sink, w, need_compressed=True)

    mx.eval(out16, out64, dq16, dq64, dw16, dw64, dc16, dc64)
    assert float(mx.max(mx.abs(out16.astype(mx.float32) - out64.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(dq16.astype(mx.float32) - dq64.astype(mx.float32))).item()) < 1e-4
    assert float(mx.max(mx.abs(dw16.astype(mx.float32) - dw64.astype(mx.float32))).item()) < 1e-4
    assert float(mx.max(mx.abs(dc16 - dc64)).item()) < 1e-4


def test_head_chunk_env_and_parity(monkeypatch):
    rng = np.random.default_rng(19)
    seq, hc, d, v = 128, 4, D, 256
    h = mx.array(rng.standard_normal((seq, hc, d)).astype(np.float32)).astype(mx.bfloat16)
    pre = mx.array(rng.standard_normal((seq, hc)).astype(np.float32))
    norm = mx.array((1.0 + 0.05 * rng.standard_normal(d)).astype(np.float32))
    head = mx.array((0.05 * rng.standard_normal((v, d))).astype(np.float32)).astype(mx.bfloat16)
    ids = rng.integers(0, v, size=seq + 1).tolist()
    ls = 16
    n = seq - ls + 1
    ce_w = np.full(n, 1.0 / n, dtype=np.float32)

    class _DummyModel:
        cfg = {"rms_norm_eps": CFG["rms_norm_eps"]}

    m = _DummyModel()
    m.norm = norm
    m.head = head

    positions = np.arange(ls - 1, seq, dtype=np.int32)
    monkeypatch.setenv("EXL3_HEAD_CHUNK", "32")
    idx32, lp32, ex32 = LP.teacher_topk(m, h, pre, positions, k=16, extra_ids=(5,))
    kl = {"rel": np.arange(n, dtype=np.int64), "idx": idx32, "lp": lp32, "w": 0.2}
    stop = {"id": 5, "mask": np.ones(n, dtype=bool), "ref": ex32[:, 0], "w": 0.1}
    dh32, dp32, info32 = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=ce_w, kl=kl, stop=stop)
    item = {"id": "x", "task": "t", "kind": "nll", "input_ids": ids, "loss_start": ls}
    sc32 = LE.head_scores(m, h, pre, item)

    monkeypatch.setenv("EXL3_HEAD_CHUNK", "128")
    idx128, lp128, ex128 = LP.teacher_topk(m, h, pre, positions, k=16, extra_ids=(5,))
    dh128, dp128, info128 = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=ce_w, kl=kl, stop=stop)
    sc128 = LE.head_scores(m, h, pre, item)

    mx.eval(lp32, lp128, ex32, ex128, dh32, dh128, dp32, dp128)
    assert float(mx.max(mx.abs(lp32 - lp128)).item()) < 1e-5
    assert float(mx.max(mx.abs(ex32 - ex128)).item()) < 1e-5
    assert float(mx.max(mx.abs(dh32.astype(mx.float32) - dh128.astype(mx.float32))).item()) < 1e-4
    assert float(mx.max(mx.abs(dp32 - dp128)).item()) < 1e-4
    assert abs(info32["ce_sum"] - info128["ce_sum"]) < 1e-5
    assert abs(info32["kl_mean"] - info128["kl_mean"]) < 1e-5
    assert abs(info32["stop_mean"] - info128["stop_mean"]) < 1e-5
    assert abs(sc32["nll"] - sc128["nll"]) < 1e-6
