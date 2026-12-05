"""Unit tests for v4 trainer upgrades (4-group clip isolation, Phase A frozen_of/step_of, kl_stride, guard_eos,
anchor_dropout force_carry, long_row_tokens) and WP5 validation prefix sharing on v2 LoopModel."""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "tools"))

import loop_sft_train as LST  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as S  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402


def _make_synth_v2_model(tmp_path: Path):
    """Build a tiny synthetic v2 LoopModel (layers 21..25, core 22..23, coda 24..25) for fast CPU/GPU tests."""
    from tests.test_loop_r6_v2 import _synth_v2_fixture

    return _synth_v2_fixture(tmp_path)


def test_param_group_isolation_prevents_gs_throttling():
    assert S.param_group_of("loop.entry.p1.gs") == "gate_gs"
    assert S.param_group_of("loop.entry.p1.tau_gs_delta") == "gate_gs"
    assert S.param_group_of("loop.entry.p1.pre_beta") == "gate_gs"
    assert S.param_group_of("loop.entry.p1.norm_s") == "gate_other"
    assert S.param_group_of("loop.entry.p1.h_loop") == "gate_other"
    assert S.param_group_of("loop.core.blocks.24.ffn.gate.p1.router_bias") == "gate_other"
    assert S.param_group_of("loop.halt.proj_w") == "gate_other"
    assert S.param_group_of("loop.entry.p1.a") == "entry_proj"
    assert S.param_group_of("loop.entry.p1.b") == "entry_proj"
    assert S.param_group_of("loop.core.blocks.24.attn.linears.wq_a.lora_a") == "lora"

    base_params = {
        "loop.entry.p1.gs": np.zeros((4,), dtype=np.float32),
        "loop.entry.p1.norm_s": np.ones((4,), dtype=np.float32),
        "loop.entry.p1.a": np.ones((8, 4), dtype=np.float32) * 0.1,
        "loop.core.blocks.24.attn.linears.wq_a.lora_a": np.ones((4, 8), dtype=np.float32) * 0.1,
    }
    small_grads = {
        "loop.entry.p1.gs": np.full((4,), 0.1, dtype=np.float32),
        "loop.entry.p1.norm_s": np.full((4,), 0.1, dtype=np.float32),
        "loop.entry.p1.a": np.full((8, 4), 0.1, dtype=np.float32),
        "loop.core.blocks.24.attn.linears.wq_a.lora_a": np.full((4, 8), 0.1, dtype=np.float32),
    }
    huge_other_grads = dict(small_grads, **{"loop.entry.p1.norm_s": np.full((4,), 500.0, dtype=np.float32)})

    clip_of = lambda gk: 0.5 if gk in ("gate_gs", "gate_other") else 1.0  # noqa: E731
    lr_of = lambda k: 1e-3  # noqa: E731
    for fn in (LP.clip_and_adam_groups, LP.step_lora_muon):
        n1, _, st1 = fn(base_params, small_grads, 1, T.new_opt(base_params),
                        lr_of=lr_of, group_of=S.param_group_of, clip=1.0, clip_of=clip_of)
        n2, _, st2 = fn(base_params, huge_other_grads, 1, T.new_opt(base_params),
                        lr_of=lr_of, group_of=S.param_group_of, clip=1.0, clip_of=clip_of)
        np.testing.assert_allclose(n1["loop.entry.p1.gs"], n2["loop.entry.p1.gs"], atol=0.0, rtol=0.0)
        assert st1["group_clip_scales"]["gate_gs"] == pytest.approx(1.0)
        assert st2["group_clip_scales"]["gate_other"] < 0.01


def test_phase_a_frozen_of_and_step_of_in_both_optimizers():
    params = {
        "loop.entry.p1.gs": np.zeros((4,), dtype=np.float32),
        "loop.core.blocks.24.attn.linears.wq_a.lora_a": np.ones((4, 8), dtype=np.float32) * 0.25,
        "loop.core.blocks.24.ffn.gate.p1.router_bias": np.zeros((4,), dtype=np.float32),
    }
    grads = {k: np.full_like(v, 0.2) for k, v in params.items()}
    frozen_body = lambda k: k.startswith("loop.core.") or k.startswith("loop.coda.")  # noqa: E731
    step_of = lambda k, t: max(1, t - 2) if frozen_body(k) else t  # noqa: E731
    lr_of = lambda k: 1e-3  # noqa: E731

    for fn in (LP.clip_and_adam_groups, LP.step_lora_muon):
        opt = T.new_opt(params)
        p = {k: v.copy() for k, v in params.items()}
        # 2 Phase-A steps: body params & optimizer moments stay untouched
        for _ in range(2):
            p, opt, _ = fn(p, grads, 1, opt, lr_of=lr_of, group_of=S.param_group_of,
                           frozen_of=frozen_body, step_of=step_of, clip=1.0)
        assert not np.allclose(p["loop.entry.p1.gs"], params["loop.entry.p1.gs"])
        np.testing.assert_array_equal(p["loop.core.blocks.24.attn.linears.wq_a.lora_a"],
                                      params["loop.core.blocks.24.attn.linears.wq_a.lora_a"])
        np.testing.assert_array_equal(p["loop.core.blocks.24.ffn.gate.p1.router_bias"],
                                      params["loop.core.blocks.24.ffn.gate.p1.router_bias"])
        assert np.all(opt["m"]["loop.core.blocks.24.ffn.gate.p1.router_bias"] == 0.0)
        assert "loop.core.blocks.24.attn.linears.wq_a.lora_a" not in opt.get("muon_m", {})

        # Step 3 (first Phase-B step): router_bias gets exact step-1 Adam bias correction (tk = 3 - 2 = 1)
        p_after, opt_after, _ = fn(p, grads, 1, opt, lr_of=lr_of, group_of=S.param_group_of,
                                   frozen_of=None, step_of=step_of, clip=1.0)
        ref_opt = T.new_opt({"k": params["loop.core.blocks.24.ffn.gate.p1.router_bias"]})
        ref_p, _, _ = LP.clip_and_adam_groups(
            {"k": params["loop.core.blocks.24.ffn.gate.p1.router_bias"]},
            {"k": grads["loop.core.blocks.24.ffn.gate.p1.router_bias"]},
            1, ref_opt, lr_of=lr_of, clip=1.0,
        )
        np.testing.assert_allclose(p_after["loop.core.blocks.24.ffn.gate.p1.router_bias"],
                                   ref_p["k"], atol=1e-7, rtol=1e-6)


def test_kl_stride_unmasked_and_masked():
    cfg = S.SFTConfig(kl_window=10, kl_stride=64)
    r_unmasked = {"input_ids": list(range(300)), "loss_start": 20, "kind": "sup"}
    o = S.row_objective(r_unmasked, cfg)
    n = 280
    expected = np.union1d(np.arange(0, n, 64), np.arange(n - 10, n))
    np.testing.assert_array_equal(o["rel"], expected)

    mask = [0] * 20 + [1 if (i % 2 == 0) else 0 for i in range(280)]
    r_masked = {"input_ids": list(range(300)), "loss_start": 20, "kind": "sup", "loss_mask": mask}
    o_m = S.row_objective(r_masked, cfg)
    cand = np.flatnonzero(np.asarray(mask[20:]))
    expected_m = np.union1d(cand[::64], cand[-10:])
    np.testing.assert_array_equal(o_m["rel"], expected_m)


def test_entry_force_carry_v1_and_v2():
    rng = np.random.default_rng(7)
    S_len, hc, D, R = 6, 4, 16, 4
    anchor = mx.array(rng.standard_normal((S_len, hc, D)).astype(np.float32)).astype(mx.bfloat16)
    s = mx.array(rng.standard_normal((S_len, hc, D)).astype(np.float32)).astype(mx.bfloat16)
    e_v2 = {
        "gs": mx.zeros((hc, 1), dtype=mx.float32),
        "a": mx.array(rng.standard_normal((2 * D, R)).astype(np.float32) * 0.05),
        "b": mx.zeros((R, D), dtype=mx.float32),
        "h_loop": mx.eye(hc, dtype=mx.float32) * 6.0,
        "norm_s": mx.ones((hc, D), dtype=mx.float32),
        "norm_a": mx.ones((hc, D), dtype=mx.float32),
    }
    y_norm = LP.entry_forward(anchor, s, e_v2, entry_gate_mode="rlt", gs_bias=-3.0, force_carry=False)
    y_fc = LP.entry_forward(anchor, s, e_v2, entry_gate_mode="rlt", gs_bias=-3.0, force_carry=True)
    assert float(mx.max(mx.abs(y_norm.astype(mx.float32) - y_fc.astype(mx.float32))).item()) > 0.1

    d_out = mx.ones_like(y_fc)
    _, _, gp = LP.entry_vjp(anchor, s, e_v2, d_out, entry_gate_mode="rlt", gs_bias=-3.0, force_carry=True)
    # When carry is forced to 1.0, gs receives zero grad while b/norm_s still receive grad
    assert float(mx.max(mx.abs(gp["gs"])).item()) == 0.0
    assert float(mx.max(mx.abs(gp["b"])).item()) > 0.0

    # v1 tanh mode: even when gs=gm=0 (entry_is_zero True), force_carry=True must bypass zero shortcut
    e_v1 = {"gs": mx.zeros((hc, 1)), "gm": mx.zeros((hc, 1)), "a": e_v2["a"], "b": e_v2["b"]}
    y_v1_z = LP.entry_forward(anchor, s, e_v1, entry_gate_mode="tanh", force_carry=False)
    y_v1_fc = LP.entry_forward(anchor, s, e_v1, entry_gate_mode="tanh", force_carry=True)
    assert float(mx.max(mx.abs(y_v1_z.astype(mx.float32) - anchor.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(y_v1_fc.astype(mx.float32) - anchor.astype(mx.float32))).item()) > 0.1


def test_guard_eos_and_long_row_cap_and_wp5_parity(tmp_path: Path):
    sys.path.insert(0, str(TREE / "tests"))
    from test_loop import _model
    from test_loop_sft import STOP, _rows

    with mx.stream(mx.cpu):
        m = _model(core=(22, 24), passes=3, mode="stem")
        m.stop_id = STOP
        m.eos_id = 1
        m.set_loop(m.new_loop())
        rows, _ = _rows()

        # guard_eos validation check
        m.eos_id = None
        with pytest.raises(ValueError, match="guard_eos"):
            S.LoopSFT(m, rows, [], S.SFTConfig(lam_stop=0.1, guard_eos=True, steps=4), tmp_path / "bad")
        m.eos_id = 1

        # Run 2 steps with guard_eos + kl_stride + anchor_dropout + phase_a_steps + long_row_tokens
        cfg = S.SFTConfig(
            steps=6, rows_per_step=2, rows_per_pass=2, max_train_passes=3, t2_prob=0.0,
            lr=1e-3, gate_lr_mult=5.0, lora_lr=1e-4, gate_clip=0.5,
            lam_kl=0.1, kl_window=4, kl_stride=2, kl_topk=4,
            lam_stop=0.2, guard_eos=True,
            long_row_tokens=1, long_row_max_passes=2,
            phase_a_steps=1, phase_a_gate_lr_mult=10.0,
            anchor_dropout=1.0, seed=0,
        )
        tr = S.LoopSFT(m, rows, [], cfg, tmp_path / "run", log=lambda r: None)
        # Step 0: Phase A (lora_frozen=True, force_carry=False, depth capped to 2 by long_row_tokens)
        r0 = tr.train_step()
        assert r0["lora_frozen"] is True
        assert r0["force_carry"] is False
        assert r0["depths"] == [2]
        assert r0["lora_lr_mult"] == 0.0
        assert "grad_norm_gate_gs" in r0 and "clip_scales" in r0

        # Step 1: Phase B (lora_frozen=False, force_carry=True because anchor_dropout=1.0)
        r1 = tr.train_step()
        assert r1["lora_frozen"] is False
        assert r1["force_carry"] is True
        assert r1["lora_lr_mult"] > 0.0

        # WP5 val_nll_all_arms exact parity vs standalone val_nll
        t1_cache = {}
        nll_s, g0_s, anc_s = S.val_nll_all_arms(m, rows, [1, 2, 3], scale=2.0, batch=2, t1_cache=t1_cache)
        ref = S.val_nll(m, rows, [1, 2, 3], scale=2.0, batch=2)
        ref_g0 = S.val_nll(m, rows, [2], scale=2.0, batch=2, zero_gates=True)[2]
        ref_anc = S.val_nll(m, rows, [2], scale=2.0, batch=2, ablate=LP.anchor_only_loop)[2]
        for t in (1, 2, 3):
            assert nll_s[t] == pytest.approx(ref[t], abs=1e-6)
        assert g0_s == pytest.approx(ref_g0, abs=1e-6)
        assert anc_s[2] == pytest.approx(ref_anc, abs=1e-6)
        assert len(t1_cache) == 1
        # Second call hits t1_cache and matches identically
        nll_s2, g0_s2, anc_s2 = S.val_nll_all_arms(m, rows, [1, 2, 3], scale=2.0, batch=2, t1_cache=t1_cache)
        assert nll_s2[1] == nll_s[1] and nll_s2[2] == pytest.approx(nll_s[2], abs=1e-6)
        assert g0_s2 == pytest.approx(g0_s, abs=1e-6) and anc_s2[2] == pytest.approx(anc_s[2], abs=1e-6)

    # CLI flags parse cleanly
    args = LST.parse_args([
        "--pack", "p", "--entries", "e", "--rows", "r", "--out", "o",
        "--kl-stride", "64", "--guard-eos", "--anchor-dropout", "0.25",
        "--long-row-tokens", "4096", "--long-row-max-passes", "2",
        "--warmup-frac", "0.08", "--min-lr-ratio", "0.05",
        "--entry-aux-lr-mult", "3.0",
    ])
    assert args.kl_stride == 64 and args.guard_eos is True and args.anchor_dropout == 0.25
    assert args.long_row_tokens == 4096 and args.warmup_frac == 0.08 and args.min_lr_ratio == 0.05
    assert args.entry_aux_lr_mult == 3.0


def test_entry_aux_lr_mult_decouples_gs_from_norms_and_h_loop():
    # Default (0.0): legacy behavior — all is_gate_key share gate_lr_mult
    cfg_leg = S.SFTConfig(steps=150, lr=3e-4, gate_lr_mult=40.0, phase_a_steps=30, phase_a_gate_lr_mult=60.0)
    lr_leg, _ = S.lr_groups(cfg_leg, 1.0, step=0)
    assert lr_leg("loop.entry.p1.gs") == pytest.approx(3e-4 * 60.0)
    assert lr_leg("loop.entry.p1.norm_s") == pytest.approx(3e-4 * 60.0)

    # Decoupled (3.0): gs/tau_gs_delta/pre_beta get 60x (Phase A) / 40x (Phase B), while norm_s/norm_a/h_loop/gm stay 3x
    cfg = S.SFTConfig(
        steps=150, lr=3e-4, gate_lr_mult=40.0, entry_aux_lr_mult=3.0,
        phase_a_steps=30, phase_a_gate_lr_mult=60.0,
    )
    lr_a, _ = S.lr_groups(cfg, 1.0, step=10)
    assert lr_a("loop.entry.p1.gs") == pytest.approx(3e-4 * 60.0)
    assert lr_a("loop.entry.p1.tau_gs_delta") == pytest.approx(3e-4 * 60.0)
    assert lr_a("loop.entry.p1.pre_beta") == pytest.approx(3e-4 * 60.0)
    assert lr_a("loop.entry.p1.norm_s") == pytest.approx(3e-4 * 3.0)
    assert lr_a("loop.entry.p1.norm_a") == pytest.approx(3e-4 * 3.0)
    assert lr_a("loop.entry.p1.h_loop") == pytest.approx(3e-4 * 3.0)
    assert lr_a("loop.entry.p1.gm") == pytest.approx(3e-4 * 3.0)

    lr_b, _ = S.lr_groups(cfg, 1.0, step=40)
    assert lr_b("loop.entry.p1.gs") == pytest.approx(3e-4 * 40.0)
    assert lr_b("loop.entry.p1.norm_s") == pytest.approx(3e-4 * 3.0)
    # 150-step Adam budget is > 1.1 so sigmoid(gs - 2.0) can open from 0.119 up to ~0.30
    assert S.gate_budget(cfg, 150) > 1.1
