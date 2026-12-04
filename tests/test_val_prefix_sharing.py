"""Parity, caching, and memory-scope tests for stem-mode validation & loop_eval prefix sharing."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from exl3_mlx import block as B  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as S  # noqa: E402
import loop_eval as LE  # noqa: E402
import loop_sft_train as LST  # noqa: E402
from test_block_synthetic import CFG, D, NEXP, TOPK, SynthW, _inputs  # noqa: E402

LAYERS = (21, 22, 23, 24, 25)
V = 96


def _stem_model(core=(22, 24), passes=3, coda_lora_layers=1, delta_rms_match=True):
    weights = {}
    for i, L in enumerate(LAYERS):
        W = SynthW(seed=20 + i)
        W.layer = L
        t = np.arange(64)[:, None]
        fixed = mx.array(((t * 3 + np.arange(TOPK)[None, :] * 2 + i) % NEXP).astype(np.int32))
        W.gate.select = lambda scores, fixed=fixed: fixed[: scores.shape[0]]
        weights[L] = W
    g = np.random.default_rng(77)
    norm = mx.array((1.0 + 0.05 * g.standard_normal(D)).astype(np.float32))
    head = mx.array((0.05 * g.standard_normal((V, D))).astype(np.float32)).astype(mx.bfloat16)

    def load_row(entry_id, seq_len, comp=None):
        h, pre, st, _, _ = _inputs(int(entry_id), s=seq_len)
        return h, pre, st

    spec = LP.LoopSpec(
        core[0],
        core[1],
        passes=passes,
        lora_mode="stem",
        entry_rank=8,
        lora_rank=4,
        seed=42,
        coda_lora_layers=coda_lora_layers,
        b_init_scale=4.0,
        delta_rms_match=delta_rms_match,
    )
    m = LP.LoopModel.from_parts(
        spec, cfg={**CFG, "hidden_size": D}, layers=LAYERS, weights=weights, head=head, norm=norm, load_row=load_row
    )
    loop = m.new_loop()
    # Perturb entry gates and LoRA B matrices so every arm produces a distinct output.
    rg = np.random.default_rng(123)
    for q, e in loop["entry"].items():
        e["gs"] = mx.array((0.35 * rg.standard_normal(e["gs"].shape)).astype(np.float32))
        e["gm"] = mx.array((0.25 * rg.standard_normal(e["gm"].shape)).astype(np.float32))
    for part in ("core_lora", "coda_lora"):
        for L, sites in loop[part].items():
            for s, (a, b) in sites.items():
                sites[s] = (a, mx.array((0.08 * rg.standard_normal(b.shape)).astype(np.float32)))
    m.set_loop(loop)
    return m


def _make_rows():
    rng = np.random.default_rng(999)
    rows = []
    for i, seq in enumerate((12, 16, 10, 14)):
        ids = rng.integers(0, V, size=seq + 1).tolist()
        r = {"entry": 500 + i, "input_ids": ids, "loss_start": 3}
        if i == 2:
            mask = [0] * (seq + 1)
            for p in range(4, seq + 1, 2):
                mask[p] = 1
            r["loss_mask"] = mask
        rows.append(r)
    return rows


@pytest.mark.parametrize("delta_rms_match", [False, True])
def test_val_nll_all_arms_matches_legacy_bitwise_and_caches_t1(delta_rms_match):
    m = _stem_model(delta_rms_match=delta_rms_match)
    rows = _make_rows()
    depths = [1, 2, 3]

    ref_nll = S.val_nll(m, rows, depths, scale=2.0, batch=2)
    ref_ctl = S.val_nll(m, rows, [1], scale=2.0, batch=2, control_t1=True)[1]
    ref_anc = S.val_nll(m, rows, [2], scale=2.0, batch=2, ablate=LP.anchor_only_loop)

    t1_cache = {}
    nll, ctl, anc = S.val_nll_all_arms(m, rows, depths, scale=2.0, batch=2, t1_cache=t1_cache)
    assert len(t1_cache) == 1
    for t in depths:
        assert abs(nll[t] - ref_nll[t]) < 1e-12
    assert abs(ctl - ref_ctl) < 1e-12
    assert abs(anc[2] - ref_anc[2]) < 1e-12

    # Second call reuses cached T=1 and still matches exactly.
    calls = {"coda": 0}
    orig_fwd = B.Layer.forward

    def counted_fwd(self, hs, pres, lora, state, *args, **kwargs):
        if self.W.layer in m.coda:
            calls["coda"] += 1
        return orig_fwd(self, hs, pres, lora, state, *args, **kwargs)

    B.Layer.forward = counted_fwd
    try:
        nll2, ctl2, anc2 = S.val_nll_all_arms(m, rows, depths, scale=2.0, batch=2, t1_cache=t1_cache)
    finally:
        B.Layer.forward = orig_fwd
    for t in depths:
        assert abs(nll2[t] - ref_nll[t]) < 1e-12
    assert abs(ctl2 - ref_ctl) < 1e-12
    assert abs(anc2[2] - ref_anc[2]) < 1e-12
    # 2 batches × 2 coda layers × 4 non-cached arms (T=2, T=3, control_t1, anchor_only) = 16 (not 20).
    assert calls["coda"] == 2 * len(m.coda) * 4


def test_val_record_shared_prefix_schema_and_values():
    m = _stem_model()
    rows = _make_rows()
    t1_cache = {}
    rec0 = LST.val_record(m, rows, [1, 2, 3], 2.0, 0, False, step=0, t1_cache=t1_cache)
    assert list(rec0["nll_by_T"].keys()) == [1]
    assert len(t1_cache) == 1

    rec1 = LST.val_record(m, rows, [1, 2, 3], 2.0, 0, False, step=50, t1_cache=t1_cache)
    ref_nll = S.val_nll(m, rows, [1, 2, 3], 2.0, batch=2)
    ref_ctl = S.val_nll(m, rows, [1], 2.0, batch=2, control_t1=True)[1]
    ref_anc = S.val_nll(m, rows, [2], 2.0, batch=2, ablate=LP.anchor_only_loop)
    assert abs(rec1["nll_by_T"][1] - ref_nll[1]) < 1e-12
    assert abs(rec1["nll_by_T"][2] - ref_nll[2]) < 1e-12
    assert abs(rec1["nll_by_T"][3] - ref_nll[3]) < 1e-12
    assert abs(rec1["nll_t1_control"] - ref_ctl) < 1e-12
    assert abs(rec1["nll_by_T_anchor"][2] - ref_anc[2]) < 1e-12
    assert abs(rec1["state_gain_t2"] - (ref_anc[2] - ref_nll[2])) < 1e-12
    assert abs(rec1["loop_vs_t1_control_t2"] - (ref_ctl - ref_nll[2])) < 1e-12


def test_loop_eval_run_arms_shared_prefix_matches_run_arm(tmp_path):
    m = _stem_model()
    ckpt = tmp_path / "step-000010"
    LP.save_loop(ckpt / "loop", m.spec, m.loop, training={"cfg": {"scale": 2.0, "control": False}})

    rows = _make_rows()
    items = [
        {"id": f"r{i}", "task": "t", "kind": "nll", "input_ids": r["input_ids"], "loss_start": r["loss_start"]}
        for i, r in enumerate(rows)
    ]
    arms = [
        {"name": "base", "kind": "base", "path": None, "T": 1},
        {"name": "t2", "kind": "loop", "path": str(ckpt), "T": 2},
        {"name": "t3", "kind": "loop", "path": str(ckpt), "T": 3},
        {"name": "t2_anc", "kind": "loopanc", "path": str(ckpt), "T": 2},
        {"name": "t2_ctl", "kind": "loopctl", "path": str(ckpt), "T": 1},
        {"name": "t2_cd", "kind": "loopcd", "path": str(ckpt), "T": 2, "omega": 0.2, "ref": "prev"},
    ]

    logs = []
    shared = LE.run_arms_shared_prefix(m, arms, items, rows, batch=2, log=logs.append)
    assert shared is not None
    for arm in arms:
        ref = LE.run_arm(m, arm, items, rows, batch=2, log=lambda _: None)
        got = shared[arm["name"]]
        assert len(got) == len(ref)
        for g_it, r_it in zip(got, ref):
            assert abs(g_it["nll"] - r_it["nll"]) < 1e-12
