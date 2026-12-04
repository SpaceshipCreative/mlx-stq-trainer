"""CPU tests of the R6 (sushi-dsv41-loop-v2) recurrent-depth adapter, training recipe, and spark_ds41 exporter.

Proves:
1. WorkspaceEntryV2 (RLT sigmoid gate, Birkhoff Sinkhorn h_loop, learned norm_s/a, pre_beta, tau_gs_delta):
   - Forward matches spark_ds41.model.loop.entry_apply and sinkhorn_birkhoff.
   - entry_vjp and entry_pre_vjp match central finite differences across every v2 parameter.
2. Full R6 LoopModel on real block.Layer synthetic weights (kernel-safe target subset, variable per-layer ranks,
   per-pass router_bias, router_lora, IterAdaLN, mHC deltas, indexer.weights_proj LoRA, tau_lora_scale, HaltProbe):
   - T=1 bitwise stock identity and zero=True Gate-0 bitwise stock identity at T=2,3.
   - Zero-saddle proof: Step-0 non-zero gradients on all v2 parameters (and 100% escape by Step 1).
   - End-to-end BPTT central finite-difference check across all v2 per-layer hooks, WorkspaceEntryV2, deep
     supervision, and cross-pass routing divergence.
3. LoopSFT R6 training potency upgrades:
   - LoRA+ LR groups (10x lora_b, zero WD on gates/biases/AdaLN/mHC/tau/halt, independent gate clip).
   - Progressive deep supervision, Pass-0 difficulty-weighted CE, selective entropy-weighted KL, cross-pass router
     divergence, joint HaltProbe BCE, stochastic s_0 jitter, independent sup/ret cursors, depth curriculum, EMA
     tracking + exact resume.
4. Exporting sushi-dsv41-loop-v2 (normal, --ema, --zero) via tools/loop_export_sushi.py and loading bit-for-bit
   directly through spark_ds41.model.loop.load_loop_bundle.
"""
import json
import math
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block
from exl3_mlx import loop as LP
from exl3_mlx import loop_sft as S
from exl3_mlx import stqtrain as T
from test_block_synthetic import CFG, D, HD, NEXP, TOPK, SynthW, _inputs, _stq
from test_loop import LAYERS, V, _chain_grads, _chain_loss, _fd_check, _fix_routes, _rows
from test_loop_sft import STOP, _rows as _sft_rows

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import loop_export_sushi as X  # noqa: E402
import loop_sft_train as TRAIN_CLI  # noqa: E402

SPARK_PKG = ROOT.parent / "spark-ds41f" / "packages" / "spark_ds41"
if SPARK_PKG.is_dir() and str(SPARK_PKG) not in sys.path:
    sys.path.insert(0, str(SPARK_PKG))


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _r6_model(
    *,
    core=(22, 24),
    passes=3,
    fp32=False,
    fixed_routes=False,
    seed0=10,
    with_index_source=False,
    **spec_kw,
):
    cfg = dict(CFG, hidden_size=D)
    if with_index_source:
        cfg.update(
            index_n_heads=4,
            index_head_dim=64,
            index_topk=4,
            candidate_block_size=8,
            compress_ratios={L: 1 for L in LAYERS},
            index_source_layer_ids=[core[0]],
        )
    weights = {}
    for i, L in enumerate(LAYERS):
        W = SynthW(seed=seed0 + i)
        W.config = cfg
        W.layer = L
        W.seed = i
        if with_index_source and L == core[0]:
            g = np.random.default_rng(seed0 + 100 + i)
            W.index_source = True
            W.iq_b = _stq(g, 128, 4 * 64)
            W.idx_w = mx.array((0.05 * g.standard_normal((4, D))).astype(np.float32)).astype(mx.bfloat16)
        if fixed_routes:
            _fix_routes(W)
        weights[L] = W
    g = np.random.default_rng(99)
    head = mx.array((0.05 * g.standard_normal((V, D))).astype(np.float32)).astype(mx.bfloat16)
    norm = mx.ones(D)

    def load_row(entry, n, comp=None):
        h, pre, st, _, _ = _inputs(int(entry), s=n)
        if with_index_source:
            ig = np.random.default_rng(int(entry) + 77)
            st["index_keys"] = [mx.array((0.1 * ig.standard_normal((n, 64))).astype(np.float32)).astype(mx.bfloat16)]
            st["candidates"] = [mx.full((n, max(1, (n + 7) // 8)), 255, dtype=mx.uint8)]
        if fp32:
            h = h.astype(mx.float32)
            st = dict(st, shared_kv=[st["shared_kv"][0].astype(mx.float32)])
        return h, pre, st

    defaults = dict(
        passes=passes,
        lora_mode="stem",
        entry_rank=8,
        seed=7,
        lora_rank=4,
        loop_version=2,
        entry_gate_mode="rlt",
        entry_gs_bias=-3.0,
        sinkhorn_iters=10,
        targets=("wq_a", "wkv", "wo_b", "shexp_w1", "shexp_w3"),
        lora_ranks="22:4,23:8,24:6",
        router_bias=True,
        per_pass_router_bias=True,
        router_lora_rank=4,
        iter_adaln=True,
        mhc_deltas=True,
        indexer_lora_rank=4 if with_index_source else 0,
        tau_lora_scale=True,
        halt_probe=True,
    )
    defaults.update(spec_kw)
    spec = LP.LoopSpec(core[0], core[1], **defaults)
    m = LP.LoopModel.from_parts(
        spec, cfg=cfg, layers=LAYERS, weights=weights, head=head, norm=norm, load_row=load_row,
    )
    return m


def _perturb_v2_loop(loop, g, scale=0.15):
    out = {"entry": {}}
    for q, e in loop["entry"].items():
        ne = dict(e)
        for k in ("gs", "b", "tau_gs_delta"):
            if k in ne:
                ne[k] = mx.array((scale * g.standard_normal(ne[k].shape)).astype(np.float32))
        if "h_loop" in ne:
            ne["h_loop"] = ne["h_loop"] + mx.array((0.4 * g.standard_normal(ne["h_loop"].shape)).astype(np.float32))
        for k in ("norm_s", "norm_a"):
            if k in ne:
                ne[k] = mx.array((1.0 + 0.1 * g.standard_normal(ne[k].shape)).astype(np.float32))
        if "pre_beta" in ne:
            ne["pre_beta"] = mx.array((-1.0 + 0.5 * g.standard_normal(ne["pre_beta"].shape)).astype(np.float32))
        out["entry"][q] = ne
    for part in ("core_lora", "coda_lora"):
        pd = {}
        for L, d in loop[part].items():
            ld = {}
            for s, v in d.items():
                if isinstance(v, tuple):
                    ld[s] = (v[0], mx.array((scale * g.standard_normal(v[1].shape)).astype(np.float32)))
                else:
                    ld[s] = mx.array((scale * g.standard_normal(v.shape)).astype(np.float32))
            pd[L] = ld
        out[part] = pd
    if "halt" in loop:
        out["halt"] = {
            "proj_w": mx.array((scale * g.standard_normal(loop["halt"]["proj_w"].shape)).astype(np.float32)),
            "proj_b": mx.array((scale * g.standard_normal(loop["halt"]["proj_b"].shape)).astype(np.float32)),
        }
    return out


# ---------------------------------------------------------------------------- 1. WorkspaceEntryV2 forward & FD VJP
def test_workspace_entry_v2_matches_spark_ds41_and_finite_differences():
    torch = pytest.importorskip("torch")
    spark_loop = pytest.importorskip("spark_ds41.model.loop")

    g = np.random.default_rng(12)
    s_len, hc, d, r = 10, 4, 32, 8
    anchor_np = g.standard_normal((s_len, hc, d)).astype(np.float32)
    s_np = g.standard_normal((s_len, hc, d)).astype(np.float32)
    apre_np = g.uniform(0.1, 0.9, (s_len, hc)).astype(np.float32)
    spre_np = g.uniform(0.1, 0.9, (s_len, hc)).astype(np.float32)
    e_np = {
        "gs": (3.0 + 0.3 * g.standard_normal((hc, d))).astype(np.float32),
        "a": (g.standard_normal((2 * d, r)) / math.sqrt(2 * d)).astype(np.float32),
        "b": (0.2 * g.standard_normal((r, d))).astype(np.float32),
        "h_loop": (4.0 * np.eye(hc, dtype=np.float32) + 0.5 * g.standard_normal((hc, hc))).astype(np.float32),
        "norm_s": (1.0 + 0.1 * g.standard_normal((d,))).astype(np.float32),
        "norm_a": (1.0 + 0.1 * g.standard_normal((d,))).astype(np.float32),
        "pre_beta": (-1.5 + 0.5 * g.standard_normal((hc,))).astype(np.float32),
        "tau_gs_delta": (0.25 * g.standard_normal((hc, d))).astype(np.float32),
    }

    # Sinkhorn Birkhoff parity with spark_ds41
    H_mlx = np.array(LP.sinkhorn_birkhoff(mx.array(e_np["h_loop"]), iters=10), np.float32)
    H_torch = spark_loop.sinkhorn_birkhoff(torch.from_numpy(e_np["h_loop"]), iters=10).numpy()
    assert np.allclose(H_mlx, H_torch, atol=1e-6, rtol=1e-6)
    assert np.allclose(H_mlx.sum(axis=-2), 1.0, atol=1e-5)
    assert np.allclose(H_mlx.sum(axis=-1), 1.0, atol=2e-2)

    # entry_apply parity with spark_ds41 across tau = 0.5 and 1.0 (fp32 and bf16)
    e_mlx = {k: mx.array(v) for k, v in e_np.items()}
    for tau in (0.5, 1.0):
        out_mlx = np.array(
            LP.entry_forward(
                mx.array(anchor_np), mx.array(s_np), e_mlx,
                entry_gate_mode="rlt", gs_bias=-3.0, sinkhorn_iters=10, tau=tau,
            ),
            np.float32,
        )
        out_torch = spark_loop.entry_apply(
            torch.from_numpy(anchor_np), torch.from_numpy(s_np),
            torch.from_numpy(e_np["gs"]), None,
            torch.from_numpy(e_np["a"]), torch.from_numpy(e_np["b"]),
            entry_gate_mode="rlt", gs_bias=-3.0,
            h_loop=torch.from_numpy(H_torch),
            norm_s=torch.from_numpy(e_np["norm_s"]),
            norm_a=torch.from_numpy(e_np["norm_a"]),
            tau_gs_delta=torch.from_numpy(e_np["tau_gs_delta"]),
            tau=tau,
        ).numpy()
        assert np.allclose(out_mlx, out_torch, atol=1e-5, rtol=1e-5)

    # Zero short-circuit returns anchor and anchor_pre bitwise untouched
    a_bf = mx.array(anchor_np).astype(mx.bfloat16)
    s_bf = mx.array(s_np).astype(mx.bfloat16)
    assert LP.entry_forward(a_bf, s_bf, e_mlx, zero=True) is a_bf
    ap_mx = mx.array(apre_np)
    assert LP.entry_pre_forward(ap_mx, mx.array(spre_np), e_mlx, zero=True) is ap_mx

    # Central finite-difference check on entry_vjp and entry_pre_vjp for ALL v2 params
    c_out = g.standard_normal((s_len, hc, d)).astype(np.float32)
    c_pre = g.standard_normal((s_len, hc)).astype(np.float32)
    tau = 0.5
    da, ds, gp = LP.entry_vjp(
        mx.array(anchor_np), mx.array(s_np), e_mlx, mx.array(c_out),
        entry_gate_mode="rlt", gs_bias=-3.0, sinkhorn_iters=10, tau=tau,
    )
    dap, dsp, dpb = LP.entry_pre_vjp(mx.array(apre_np), mx.array(spre_np), e_mlx["pre_beta"], mx.array(c_pre))
    gp["pre_beta"] = dpb

    def eval_loss(anc_a, st_a, ent_d, apre_a, spre_a):
        o = LP.entry_forward(
            mx.array(anc_a), mx.array(st_a), {k: mx.array(v) for k, v in ent_d.items()},
            entry_gate_mode="rlt", gs_bias=-3.0, sinkhorn_iters=10, tau=tau,
        )
        po = LP.entry_pre_forward(mx.array(apre_a), mx.array(spre_a), {k: mx.array(v) for k, v in ent_d.items()})
        return float(np.sum(np.array(o, np.float32) * c_out, dtype=np.float64)
                     + np.sum(np.array(po, np.float32) * c_pre, dtype=np.float64))

    checks = [
        ("anchor", anchor_np, np.array(da, np.float32)),
        ("s", s_np, np.array(ds, np.float32)),
        ("anchor_pre", apre_np, np.array(dap, np.float32)),
        ("s_pre", spre_np, np.array(dsp, np.float32)),
    ] + [(k, e_np[k], np.array(gp[k], np.float32)) for k in LP.ENTRY_NAMES_V2]

    for name, val, grad in checks:
        assert np.linalg.norm(grad) > 1e-6, f"zero gradient on {name}"
        r_dir = g.standard_normal(val.shape).astype(np.float32)
        v = grad / np.linalg.norm(grad) + 0.3 * r_dir / np.linalg.norm(r_dir)
        v = (v / np.linalg.norm(v)).astype(np.float32)
        ds_fd = []
        for eps in (4e-2, 2e-2):
            plus_minus = []
            for sg in (1.0, -1.0):
                anc2, st2, ent2, ap2, sp2 = anchor_np, s_np, dict(e_np), apre_np, spre_np
                moved = (val + sg * eps * v).astype(np.float32)
                if name == "anchor":
                    anc2 = moved
                elif name == "s":
                    st2 = moved
                elif name == "anchor_pre":
                    ap2 = moved
                elif name == "s_pre":
                    sp2 = moved
                else:
                    ent2[name] = moved
                plus_minus.append(eval_loss(anc2, st2, ent2, ap2, sp2))
            ds_fd.append((plus_minus[0] - plus_minus[1]) / (2.0 * eps))
        fd = (4.0 * ds_fd[1] - ds_fd[0]) / 3.0
        an = float(np.sum(grad * v, dtype=np.float64))
        rel = abs(fd - an) / max(abs(fd), abs(an), 1e-8)
        assert rel < 1e-3, f"FD mismatch on {name}: fd={fd} an={an} rel={rel}"


# ---------------------------------------------------------------------------- 2. T=1 stock & zero-saddle & BPTT FD
def test_r6_t1_and_zero_gate0_are_stock_bitwise():
    m = _r6_model(passes=3, with_index_source=True)
    none = {L: {} for L in m.layers}
    rows = _rows()
    stock = T.Model.logprobs_batched(m, rows, none, 2.0)

    loop = _perturb_v2_loop(m.new_loop(), np.random.default_rng(11))
    m.set_loop(loop)
    # T=1 bypasses loop completely -> bitwise stock
    m.passes = 1
    assert all(np.array_equal(a, b) for a, b in zip(m.logprobs_batched(rows, none, 2.0), stock))
    # T=2 and T=3 with trained v2 params diverge from stock
    m.passes = 2
    t2 = m.logprobs_batched(rows, none, 2.0)
    assert not all(np.array_equal(a, b) for a, b in zip(t2, stock))

    # Gate-0 zeroed loop returns bitwise stock at T=2 and T=3
    m.set_loop(X._zeroed(loop))
    for depth in (2, 3):
        m.passes = depth
        got = m.logprobs_batched(rows, none, 2.0)
        assert all(np.array_equal(a, b) for a, b in zip(got, stock)), depth


def test_r6_zero_saddle_all_v2_params_escape_init_within_one_step(tmp_path):
    m = _r6_model(passes=3, with_index_source=False)
    m.stop_id = STOP
    m.set_loop(m.new_loop())
    sup, ret = _sft_rows()
    # Verify kernel-safe targets & variable ranks were constructed
    assert set(m.loop["core_lora"][22]) >= {"wq_a", "wkv", "wo_b", "w1", "w3"}
    assert not ({"wo_a", "wq_b", "w2"} & set(m.loop["core_lora"][22]))
    assert m.loop["core_lora"][22]["wq_a"][0].shape[1] == 4
    assert m.loop["core_lora"][23]["wq_a"][0].shape[1] == 8
    assert m.loop["coda_lora"][24]["wq_a"][0].shape[1] == 6

    cfg = S.SFTConfig(
        steps=6, rows_per_step=2, rows_per_pass=2, max_train_passes=3, t2_prob=0.2,
        ret_frac=0.0, lr=1e-2, gate_lr_mult=5.0, lora_lr=3e-3, lora_b_lr_mult=10.0,
        router_lr=5e-3, gate_clip=0.5, kl_window=8, kl_topk=16, lam_kl=0.15,
        deep_sup_weights=(0.25, 0.75), diff_ce_gamma=0.75, sel_kl_high_ent_mult=0.1,
        lam_router_div=0.02, lam_halt=0.1, halt_margin=-10.0,  # margin=-10 guarantees non-zero halt targets at step 0
        depth_curriculum="0:3=1.0",  # run T=3 so both p1 and p2 are active on step 0 & step 1
        seed=1,
    )
    tr = S.LoopSFT(m, sup, ret, cfg, tmp_path, log=lambda r: None)

    # Capture Step-0 raw gradients before update
    m.passes = 3
    m.lam_router_div = cfg.lam_router_div
    m.router_div_target = cfg.router_div_target
    res0 = m.rows_grads_fn(sup[:2], tr.none, cfg.scale, tr._head(sup[:2], [], depth=3),
                           teacher=True, inter_head_fn=tr._inter_head(sup[:2], 3))
    m.lam_router_div = 0.0
    g0 = res0[0][1]["loop_grads"]
    step0_must_be_nonzero = [
        "loop.entry.p1.gs", "loop.entry.p1.tau_gs_delta", "loop.entry.p1.h_loop",
        "loop.entry.p1.norm_s", "loop.entry.p1.pre_beta", "loop.entry.p1.b",
        "loop.entry.p2.gs", "loop.entry.p2.tau_gs_delta", "loop.entry.p2.h_loop",
        "loop.entry.p2.norm_s", "loop.entry.p2.pre_beta", "loop.entry.p2.b",
        "loop.core.blocks.22.attn.linears.wq_a.lora_b",
        "loop.core.blocks.22.ffn.gate.lora_b",
        "loop.core.blocks.22.ffn.gate.p1.router_bias",
        "loop.core.blocks.22.ffn.gate.p2.router_bias",
        "loop.core.blocks.22.attn_norm.delta_weight",
        "loop.core.blocks.22.ffn_norm.delta_weight",
        "loop.core.blocks.22.mhc.attn_base_delta",
        "loop.core.blocks.22.mhc.attn_scale_delta",
        "loop.core.blocks.22.mhc.ffn_base_delta",
        "loop.core.blocks.22.mhc.ffn_scale_delta",
        "loop.coda.blocks.24.ffn.gate.router_bias",
        "loop.coda.blocks.24.attn_norm.delta_weight",
        "loop.halt.proj_w", "loop.halt.proj_b",
    ]
    for k in step0_must_be_nonzero:
        assert np.abs(g0[k]).max() > 0, f"Step-0 saddle (zero grad) on {k}"

    # Take 1 optimizer step; on Step 1 ALL remaining parameters (entry.a, norm_a, lora_a, tau_lora_scale) escape init
    tr.train_step()
    m.passes = 3
    m.lam_router_div = cfg.lam_router_div
    res1 = m.rows_grads_fn(sup[:2], tr.none, cfg.scale, tr._head(sup[:2], [], depth=3),
                           teacher=True, inter_head_fn=tr._inter_head(sup[:2], 3))
    m.lam_router_div = 0.0
    g1 = res1[0][1]["loop_grads"]
    step1_must_be_nonzero = [
        "loop.entry.p1.a", "loop.entry.p1.norm_a",
        "loop.entry.p2.a", "loop.entry.p2.norm_a",
        "loop.core.blocks.22.attn.linears.wq_a.lora_a",
        "loop.core.blocks.22.ffn.gate.lora_a",
        "loop.core.blocks.22.tau_lora_scale",
        "loop.core.blocks.23.tau_lora_scale",
    ]
    for k in step1_must_be_nonzero:
        assert np.abs(g1[k]).max() > 0, f"Step-1 saddle (zero grad) on {k}"


def test_r6_bptt_all_v2_hooks_match_finite_differences(monkeypatch):
    monkeypatch.setattr(block, "quantize_activation", lambda x, kind="fp8": x)
    m = _r6_model(passes=3, fp32=True, fixed_routes=True, with_index_source=False)
    none = {L: {} for L in m.layers}
    rows = _rows(n=1, s=(24,))
    g = np.random.default_rng(7)
    loop = _perturb_v2_loop(m.new_loop(), g, scale=0.12)
    for q in loop["entry"]:
        loop["entry"][q]["gs"] = loop["entry"][q]["gs"] + 3.0  # open RLT gate (alpha ~ 0.5) so Pass 1 signal is O(1)
        loop["entry"][q]["h_loop"] = mx.array((1.0 * np.eye(4, dtype=np.float32) + 0.5 * g.standard_normal((4, 4))).astype(np.float32))
        loop["entry"][q]["pre_beta"] = mx.array((0.2 * g.standard_normal((4,))).astype(np.float32))
    m.set_loop(loop)
    s = len(rows[0]["input_ids"]) - 1
    c_h = [mx.array(g.standard_normal((s, 4, D)).astype(np.float32))]
    c_p = [mx.array((0.1 * g.standard_normal((s, 4))).astype(np.float32))]

    grads = _chain_grads(m, rows, none, 2.0, c_h, c_p)
    allp = LP.loop_to_tensors(loop)
    keys = [
        "loop.entry.p1.gs", "loop.entry.p1.a", "loop.entry.p1.b", "loop.entry.p1.h_loop",
        "loop.entry.p1.norm_s", "loop.entry.p1.norm_a", "loop.entry.p1.pre_beta", "loop.entry.p1.tau_gs_delta",
        "loop.entry.p2.gs", "loop.entry.p2.h_loop", "loop.entry.p2.pre_beta", "loop.entry.p2.tau_gs_delta",
        "loop.core.blocks.22.attn.linears.wq_a.lora_b",
        "loop.core.blocks.23.ffn.shared_experts.w3.lora_a",
        "loop.core.blocks.22.ffn.gate.p1.router_bias",
        "loop.core.blocks.22.ffn.gate.p2.router_bias",
        "loop.core.blocks.22.ffn.gate.lora_a",
        "loop.core.blocks.22.ffn.gate.lora_b",
        "loop.core.blocks.22.attn_norm.delta_weight",
        "loop.core.blocks.22.ffn_norm.delta_weight",
        "loop.core.blocks.22.mhc.attn_base_delta",
        "loop.core.blocks.22.mhc.attn_scale_delta",
        "loop.core.blocks.22.mhc.ffn_base_delta",
        "loop.core.blocks.22.mhc.ffn_scale_delta",
        "loop.core.blocks.22.tau_lora_scale",
        "loop.core.blocks.23.tau_lora_scale",
        "loop.coda.blocks.24.ffn.gate.router_bias",
        "loop.coda.blocks.24.attn_norm.delta_weight",
        "loop.coda.blocks.24.mhc.ffn_base_delta",
    ]
    worst = []
    for k in keys:
        x, gk = allp[k], grads[k]
        r_dir = g.standard_normal(x.shape).astype(np.float32)
        v = gk / np.linalg.norm(gk) + 0.3 * r_dir / np.linalg.norm(r_dir)
        v = (v / np.linalg.norm(v)).astype(np.float32)
        an = float(np.sum(gk * v, dtype=np.float64))
        base = max(float(np.sqrt(np.mean(x * x))), 1e-2) * math.sqrt(x.size)
        e0 = min(max(0.1 * base, 0.4 if abs(an) < 0.2 else 0.02), 0.4)
        ests = []
        for eps in (e0, 0.5 * e0, 0.25 * e0):
            outs = []
            for sg in (1.0, -1.0):
                t2 = dict(allp)
                t2[k] = (x + sg * eps * v).astype(np.float32)
                m.set_loop(LP.tensors_to_loop(t2, m.spec))
                outs.append(_chain_loss(m, rows, none, 2.0, c_h, c_p))
            ests.append((outs[0] - outs[1]) / (2.0 * eps))
        m.set_loop(loop)
        best = min(
            [ests[0], ests[1], ests[2], (4 * ests[1] - ests[0]) / 3, (4 * ests[2] - ests[1]) / 3],
            key=lambda fd: abs(fd - an),
        )
        rel = abs(best - an) / max(abs(best), abs(an), 1e-9)
        worst.append((rel, k, best, an))
        tol = 1e-2 if abs(an) < 0.1 else 4e-3
        assert rel <= tol, f"FD mismatch on {k}: best={best} an={an} rel={rel} > {tol}"


def test_r6_deep_sup_and_router_div_match_finite_differences(monkeypatch):
    monkeypatch.setattr(block, "quantize_activation", lambda x, kind="fp8": x)
    # Remove bf16 staircase quantization in _logits for smooth fp32 finite differences
    monkeypatch.setattr(LP, "_logits", lambda x, head: (x.astype(mx.float32) @ head.astype(mx.float32).T).astype(mx.float32))
    m = _r6_model(passes=3, fp32=True, fixed_routes=True, with_index_source=False)
    none = {L: {} for L in m.layers}
    rows = _rows(n=1, s=(24,))
    g = np.random.default_rng(19)
    loop = _perturb_v2_loop(m.new_loop(), g, scale=0.12)
    for q in loop["entry"]:
        loop["entry"][q]["gs"] = loop["entry"][q]["gs"] + 3.0
    m.set_loop(loop)
    m.lam_router_div = 0.2
    m.router_div_target = 0.0  # ensure active penalty on every token

    r = rows[0]
    ls = r["loss_start"]
    n = len(r["input_ids"]) - ls
    ce_w_final = np.full(n, 0.75 / n, np.float32)
    ce_w_inter = np.full(n, 0.25 / n, np.float32)

    def head_fn(i, h, pre, _t):
        dh, dp, info = LP.head_ce_kl(m, h, pre, r["input_ids"], ls, ce_w=ce_w_final)
        return dh, dp, {"ce_f": info["ce_sum"]}

    def inter_head_fn(i, p_idx, h, pre):
        dh, dp, info = LP.head_ce_kl(m, h, pre, r["input_ids"], ls, ce_w=ce_w_inter)
        return dh, dp, {"ce_i": info["ce_sum"]}

    res = m.rows_grads_fn(rows, none, 2.0, head_fn, teacher=False, inter_head_fn=inter_head_fn)
    grads = res[0][1]["loop_grads"]
    assert res[0][1]["router_div"] > 0

    def total_loss(lp_dict):
        m.set_loop(lp_dict)
        hs, pres, state = m._load_rows(rows)
        hs_f, pres_f, ctx = m._forward_rows(hs, pres, state, none, 2.0, keep=True, save_inter=True)
        _, _, info_f = LP.head_ce_kl(m, hs_f[0], pres_f[0], r["input_ids"], ls, ce_w=ce_w_final)
        # intermediate pass 1 through coda
        ihs, ipres, isel = ctx["inter_states"][1]
        state["selected"] = list(isel)
        ch, cp = ihs, ipres
        for L in m.coda:
            ch, cp, _ = block.Layer(m.weights[L], 2.0, keep_ffn_side=False, strict_attn=False).forward(
                ch, cp, m._role_lora(none, L, 0, "coda"), state,
            )
        _, _, info_i = LP.head_ce_kl(m, ch[0], cp[0], r["input_ids"], ls, ce_w=ce_w_inter)
        # router divergence across adapted core visits
        core_adapted = [(L, p, st) for L, p, role, _, _, st, _ in ctx["visits"]
                        if role == "core" and p > 0 and "router_logits" in st]
        rdiv = 0.0
        for L, p, st in core_adapted:
            lv, _ = LP.router_div_loss_and_grad(st["router_logits"][0], ctx["p0_router_probs"][L][0],
                                                target=0.0, weight=0.0)
            rdiv += lv
        rdiv = 0.2 * rdiv / len(core_adapted)
        return info_f["ce_sum"] + info_i["ce_sum"] + rdiv

    allp = LP.loop_to_tensors(loop)
    check_keys = [
        "loop.entry.p1.gs",
        "loop.core.blocks.22.ffn.gate.p1.router_bias",
        "loop.core.blocks.22.ffn.gate.lora_b",
        "loop.coda.blocks.24.attn.linears.wo_b.lora_b",
    ]
    for k in check_keys:
        x = allp[k]
        gk = grads[k]
        v = gk / np.linalg.norm(gk) + g.standard_normal(x.shape).astype(np.float32) * 0.2
        v = (v / np.linalg.norm(v)).astype(np.float32)
        eps = 3e-2
        vals = []
        for sg in (1.0, -1.0):
            t2 = dict(allp)
            t2[k] = (x + sg * eps * v).astype(np.float32)
            vals.append(total_loss(LP.tensors_to_loop(t2, m.spec)))
        fd = (vals[0] - vals[1]) / (2.0 * eps)
        an = float(np.sum(gk * v, dtype=np.float64))
        rel = abs(fd - an) / max(abs(fd), abs(an), 1e-8)
        assert rel < 3e-3, f"deep_sup+router_div FD mismatch on {k}: fd={fd} an={an} rel={rel}"


# ---------------------------------------------------------------------------- 3. LoopSFT R6 potency & EMA & resume
def test_r6_lr_groups_lora_plus_and_zero_wd():
    cfg = S.SFTConfig(
        lr=3e-4, gate_lr_mult=10.0 / 3.0, lora_lr=3e-5, lora_b_lr_mult=10.0, router_lr=5e-4, wd=0.01,
    )
    lr_of, wd_of = S.lr_groups(cfg, 1.0)
    assert lr_of("loop.core.blocks.24.attn.linears.wq_a.lora_a") == pytest.approx(3e-5)
    assert lr_of("loop.core.blocks.24.attn.linears.wq_a.lora_b") == pytest.approx(3e-4)  # 10x LoRA+
    assert lr_of("loop.entry.p1.a") == pytest.approx(3e-4)
    assert lr_of("loop.entry.p1.b") == pytest.approx(3e-4)
    assert lr_of("loop.entry.p1.gs") == pytest.approx(1e-3)
    assert lr_of("loop.entry.p1.h_loop") == pytest.approx(1e-3)
    assert lr_of("loop.entry.p1.norm_s") == pytest.approx(1e-3)
    assert lr_of("loop.entry.p1.pre_beta") == pytest.approx(1e-3)
    assert lr_of("loop.entry.p1.tau_gs_delta") == pytest.approx(1e-3)
    assert lr_of("loop.core.blocks.24.ffn.gate.p1.router_bias") == pytest.approx(5e-4)
    assert lr_of("loop.core.blocks.24.attn_norm.delta_weight") == pytest.approx(5e-4)
    assert lr_of("loop.core.blocks.24.mhc.attn_base_delta") == pytest.approx(5e-4)
    assert lr_of("loop.core.blocks.24.tau_lora_scale") == pytest.approx(5e-4)
    assert lr_of("loop.halt.proj_w") == pytest.approx(5e-4)

    # Zero WD on gates, norms, biases, IterAdaLN, mHC deltas, tau_lora_scale, halt
    for k in (
        "loop.entry.p1.gs", "loop.entry.p1.h_loop", "loop.entry.p1.norm_s", "loop.entry.p1.norm_a",
        "loop.entry.p1.pre_beta", "loop.entry.p1.tau_gs_delta",
        "loop.core.blocks.24.ffn.gate.p1.router_bias",
        "loop.core.blocks.24.attn_norm.delta_weight",
        "loop.core.blocks.24.ffn_norm.delta_weight",
        "loop.core.blocks.24.mhc.attn_base_delta",
        "loop.core.blocks.24.tau_lora_scale",
        "loop.halt.proj_w", "loop.halt.proj_b",
    ):
        assert wd_of(k) == 0.0, k
    # Non-zero WD on LoRA A/B and entry A/B
    for k in (
        "loop.entry.p1.a", "loop.entry.p1.b",
        "loop.core.blocks.24.attn.linears.wq_a.lora_a",
        "loop.core.blocks.24.attn.linears.wq_a.lora_b",
    ):
        assert wd_of(k) == pytest.approx(0.01), k


def test_r6_depth_curriculum_and_independent_cursors(tmp_path):
    cur = S.parse_depth_curriculum("r6")
    import random
    rng = random.Random(0)
    d_early = [S.sample_depth_curriculum(rng, 10, cur) for _ in range(2000)]
    d_mid = [S.sample_depth_curriculum(rng, 200, cur) for _ in range(2000)]
    d_late = [S.sample_depth_curriculum(rng, 650, cur) for _ in range(2000)]
    assert set(d_early) == {2, 3} and abs(d_early.count(3) / 2000 - 0.50) < 0.04
    assert set(d_mid) == {2, 3} and abs(d_mid.count(3) / 2000 - 0.75) < 0.04
    assert set(d_late) == {2, 3, 4} and abs(d_late.count(4) / 2000 - 0.15) < 0.04

    # Independent cursors visit every sup row once per epoch without skipping despite ret draws
    m = _r6_model(passes=3)
    m.set_loop(m.new_loop())
    sup, ret = _sft_rows()
    cfg = S.SFTConfig(
        steps=10, rows_per_step=2, rows_per_pass=2, ret_frac=0.5,
        independent_cursors=True, depth_curriculum="r6", seed=42,
    )
    tr = S.LoopSFT(m, sup, ret, cfg, tmp_path, log=lambda r: None)
    seen_sup = []
    for step in range(8):
        for grp, _ in tr.plan(step):
            for r in grp:
                if r["kind"] == "sup":
                    seen_sup.append(r["i"])
    # First len(sup) supervised picks must be an exact permutation of all sup rows (no skipped indices!)
    assert len(seen_sup) >= len(sup)
    assert sorted(seen_sup[:len(sup)]) == sorted(r["i"] for r in sup)


def test_r6_sft_trains_with_all_potency_features_ema_and_exact_resume(tmp_path):
    sup, ret = _sft_rows()
    cfg = S.SFTConfig(
        steps=8, rows_per_step=2, rows_per_pass=2, max_train_passes=3,
        ret_frac=0.25, lr=1e-2, gate_lr_mult=3.0, lora_lr=3e-3, lora_b_lr_mult=10.0,
        router_lr=5e-3, gate_clip=0.5, kl_window=8, kl_topk=16, lam_kl=0.15,
        lam_stop=0.1, stop_ce_mask_below=10,
        deep_sup_weights=(0.25, 0.75), diff_ce_gamma=0.75, sel_kl_high_ent_mult=0.1,
        lam_router_div=0.02, lam_halt=0.1, s0_jitter_prob=0.5, s0_jitter_std=0.015,
        ema_decay=0.95, independent_cursors=True, depth_curriculum="r6", seed=2,
    )

    def make_tr(sub):
        m = _r6_model(passes=3, with_index_source=True)
        m.stop_id = STOP
        m.set_loop(m.new_loop())
        return S.LoopSFT(m, sup, ret, cfg, tmp_path / sub, log=lambda r: None)

    a = make_tr("a")
    stock_t1 = S.val_nll(a.m, sup, [1])[1]
    before_t3 = S.val_nll(a.m, sup, [3])[3]
    recs = [a.train_step() for _ in range(5)]
    assert all(np.isfinite(r["grad_norm"]) for r in recs)
    assert any("router_div" in r for r in recs)
    assert any("halt" in r for r in recs)
    after = S.val_nll(a.m, sup, [1, 2, 3])
    assert after[1] == pytest.approx(stock_t1, abs=0)  # T=1 stays bitwise stock
    assert after[3] < before_t3 - 1e-3  # loss drops cleanly
    assert np.abs(np.array(a.m.loop["halt"]["proj_w"])).max() > 0  # HaltProbe trained!

    # Exact resume including EMA state
    b = make_tr("b")
    for _ in range(3):
        b.train_step()
    ckpt = b.save()
    assert (ckpt / "loop_ema" / "loop_config.json").is_file()
    c = make_tr("c")
    c.load(ckpt)
    for _ in range(2):
        c.train_step()
    pa, pc = LP.loop_to_tensors(a.m.loop), LP.loop_to_tensors(c.m.loop)
    assert all(np.array_equal(pa[k], pc[k]) for k in pa)
    assert all(np.array_equal(a.ema[k], c.ema[k]) for k in a.ema)


# ---------------------------------------------------------------------------- 4. v2 Export -> spark_ds41 bit-exact load
def test_r6_v2_export_loads_bit_for_bit_in_spark_ds41(tmp_path):
    spark_loop = pytest.importorskip("spark_ds41.model.loop")
    torch = pytest.importorskip("torch")

    m = _r6_model(passes=3, with_index_source=True)
    m.stop_id = STOP
    m.set_loop(m.new_loop())
    sup, ret = _sft_rows()
    cfg = S.SFTConfig(
        steps=4, rows_per_step=2, rows_per_pass=2, max_train_passes=3,
        lr=1e-2, gate_lr_mult=3.0, lora_lr=3e-3, lora_b_lr_mult=10.0, router_lr=5e-3,
        kl_window=8, kl_topk=16, lam_kl=0.15, deep_sup_weights=(0.25, 0.75),
        lam_router_div=0.02, lam_halt=0.1, ema_decay=0.9, depth_curriculum="0:3=1.0", seed=5,
    )
    tr = S.LoopSFT(m, sup, ret, cfg, tmp_path / "run", log=lambda r: None)
    for _ in range(3):
        tr.train_step()
    ckpt = tr.save()

    # Export regular weights, EMA weights, and zeroed weights
    out_v2 = tmp_path / "export_v2"
    meta = X.export(ckpt, out_v2)
    assert meta["format"] == "sushi-dsv41-loop-v2"
    assert meta["entry_gate_mode"] == "rlt"
    assert meta["entry_gs_bias"] == pytest.approx(-3.0)
    assert meta["entry_sinkhorn_iters"] == 10
    assert meta["lora_ranks"] == {"22": 4, "23": 8, "24": 6}
    assert meta["adapters"]["core"]["targets"] == ["shexp_w1", "shexp_w3", "wkv", "wo_b", "wq_a"]
    assert "halt_sha256" in meta and (out_v2 / "halt.safetensors").is_file()

    out_ema = tmp_path / "export_ema"
    meta_ema = X.export(ckpt, out_ema, ema=True)
    assert meta_ema["format"] == "sushi-dsv41-loop-v2" and meta_ema["source"]["ema"] is True
    assert meta_ema["entry_sha256"] != meta["entry_sha256"]

    out_zero = tmp_path / "export_zero"
    meta_z = X.export(ckpt, out_zero, zero=True)
    assert meta_z["zero_gates"] == {"p1": True, "p2": True}

    # Load BOTH exported v2 bundle AND trainer ckpt directly in spark_ds41!
    for label, path, ref_tensors in (
        ("export", out_v2, LP.loop_to_tensors(m.loop)),
        ("ema", out_ema, tr.ema),
        ("ckpt", ckpt, LP.loop_to_tensors(m.loop)),
    ):
        bundle = spark_loop.load_loop_bundle(path)
        assert bundle.core_start == 22 and bundle.core_end == 24 and bundle.passes == 3
        assert bundle.entry_gate_mode == "rlt" and bundle.entry_gs_bias == pytest.approx(-3.0)
        assert bundle.lora_scale == pytest.approx(2.0)
        assert bundle.halt_weights is not None
        assert np.array_equal(bundle.halt_weights.proj_w.numpy(), ref_tensors["loop.halt.proj_w"]), label
        assert np.array_equal(bundle.halt_weights.proj_b.numpy(), ref_tensors["loop.halt.proj_b"]), label

        for q in (1, 2):
            ew = bundle.entries[q]
            assert ew.gm is None and ew.entry_gate_mode == "rlt"
            assert np.array_equal(ew.gs.numpy(), ref_tensors[f"loop.entry.p{q}.gs"]), (label, q)
            assert np.array_equal(ew.a.numpy(), ref_tensors[f"loop.entry.p{q}.a"]), (label, q)
            assert np.array_equal(ew.b.numpy(), ref_tensors[f"loop.entry.p{q}.b"]), (label, q)
            assert np.array_equal(ew.h_loop_logits.numpy(), ref_tensors[f"loop.entry.p{q}.h_loop"]), (label, q)
            assert np.array_equal(ew.norm_s.numpy(), ref_tensors[f"loop.entry.p{q}.norm_s"]), (label, q)
            assert np.array_equal(ew.norm_a.numpy(), ref_tensors[f"loop.entry.p{q}.norm_a"]), (label, q)
            assert np.array_equal(ew.pre_beta.numpy(), ref_tensors[f"loop.entry.p{q}.pre_beta"]), (label, q)
            assert np.array_equal(ew.tau_gs_delta.numpy(), ref_tensors[f"loop.entry.p{q}.tau_gs_delta"]), (label, q)

        # Verify core layers: variable ranks, kernel-safe subset, v2 layer hooks
        for L, exp_r in ((22, 4), (23, 8)):
            ll = bundle.core_lora[L]
            assert ll.wo_a is None and ll.wq_b is None and ll.w2 is None
            assert ll.wq_a[0].shape[1] == exp_r and ll.wkv[0].shape[1] == exp_r
            assert np.array_equal(ll.wq_a[1].numpy(), ref_tensors[f"loop.core.blocks.{L}.attn.linears.wq_a.lora_b"])
            assert np.array_equal(ll.w1[1].numpy(), ref_tensors[f"loop.core.blocks.{L}.ffn.shared_experts.w1.lora_b"])
            assert ll.router_bias_by_pass is not None
            for q in (1, 2):
                assert np.array_equal(
                    ll.router_bias_by_pass[q].numpy(),
                    ref_tensors[f"loop.core.blocks.{L}.ffn.gate.p{q}.router_bias"],
                )
            assert np.array_equal(ll.router_lora[1].numpy(), ref_tensors[f"loop.core.blocks.{L}.ffn.gate.lora_b"])
            assert np.array_equal(ll.attn_norm_delta.numpy(), ref_tensors[f"loop.core.blocks.{L}.attn_norm.delta_weight"])
            assert np.array_equal(ll.ffn_norm_delta.numpy(), ref_tensors[f"loop.core.blocks.{L}.ffn_norm.delta_weight"])
            assert np.array_equal(ll.mhc_attn_base_delta.numpy(), ref_tensors[f"loop.core.blocks.{L}.mhc.attn_base_delta"])
            assert np.array_equal(ll.mhc_attn_scale_delta.numpy(), ref_tensors[f"loop.core.blocks.{L}.mhc.attn_scale_delta"])
            assert np.array_equal(ll.mhc_ffn_base_delta.numpy(), ref_tensors[f"loop.core.blocks.{L}.mhc.ffn_base_delta"])
            assert np.array_equal(ll.mhc_ffn_scale_delta.numpy(), ref_tensors[f"loop.core.blocks.{L}.mhc.ffn_scale_delta"])
            ts = ref_tensors[f"loop.core.blocks.{L}.tau_lora_scale"]
            assert ll.tau_lora_scale == pytest.approx((float(ts[0]), float(ts[1])))
        # Indexer weights_proj LoRA on index-source layer 22 only
        assert bundle.core_lora[22].indexer_weights_proj is not None
        assert np.array_equal(
            bundle.core_lora[22].indexer_weights_proj[0].numpy(),
            ref_tensors["loop.core.blocks.22.attn.indexer.weights_proj.lora_a"],
        )
        assert bundle.core_lora[23].indexer_weights_proj is None

        # Verify coda layer 24
        coda_ll = bundle.coda_lora[24]
        assert coda_ll.wq_a[0].shape[1] == 6
        assert np.array_equal(coda_ll.router_bias.numpy(), ref_tensors["loop.coda.blocks.24.ffn.gate.router_bias"])
        assert np.array_equal(coda_ll.attn_norm_delta.numpy(), ref_tensors["loop.coda.blocks.24.attn_norm.delta_weight"])

        # Verify spark_ds41 compute_halt_mask executes cleanly on exported HaltProbeWeights
        anc_t = torch.randn(6, 4, D, dtype=torch.bfloat16)
        s0_t = torch.randn(6, 4, D, dtype=torch.bfloat16)
        run_p1, skip_p1 = spark_loop.compute_halt_mask(anc_t, s0_t, 0.5, halt_weights=bundle.halt_weights)
        assert run_p1.shape == (6,) and torch.equal(skip_p1, ~run_p1)


def test_cli_parses_all_r6_v2_flags():
    a = TRAIN_CLI.parse_args([
        "--pack", "p", "--entries", "e", "--rows", "r.jsonl", "--out", "o",
        "--core", "24-35", "--loop-version", "2", "--entry-gate-mode", "rlt",
        "--entry-rank", "32", "--entry-gs-bias", "-3.0", "--sinkhorn-iters", "10",
        "--targets", "wq_a,wkv,wo_b,shexp_w1,shexp_w3",
        "--lora-ranks", "24-31:8,32-39:24",
        "--router-bias", "--router-lora-rank", "8", "--iter-adaln", "--mhc-deltas",
        "--indexer-lora-rank", "4", "--tau-lora-scale", "--halt-probe",
        "--lora-b-lr-mult", "10.0", "--router-lr", "5e-4", "--gate-clip", "0.5",
        "--deep-sup-weights", "0.25,0.75", "--diff-ce-gamma", "0.75",
        "--sel-kl-high-ent-mult", "0.1", "--lam-router-div", "0.02",
        "--lam-halt", "0.1", "--s0-jitter-prob", "0.25", "--s0-jitter-std", "0.015",
        "--ema-decay", "0.985", "--independent-cursors", "--depth-curriculum", "r6",
    ])
    assert a.loop_version == 2 and a.entry_gate_mode == "rlt" and a.entry_rank == 32
    assert a.lora_b_lr_mult == 10.0 and a.ema_decay == 0.985 and a.independent_cursors


# ============================================================================ 5. R6-53M architecture, VJPs & upgrades
def _perturb_v2_loop_full(loop, g, scale=0.12):
    """Perturb all v2 / R6-53M parameters (including a_up, BoRA sigma, pass-split B_p, LoopSwiGLU, q_temp, layerscale)."""
    out = {"entry": {}}
    for q, e in loop["entry"].items():
        ne = dict(e)
        for k in ("gs", "b", "tau_gs_delta"):
            if k in ne:
                ne[k] = mx.array((scale * g.standard_normal(ne[k].shape)).astype(np.float32))
        if "a_up" in ne:
            ne["a_up"] = mx.array((scale * g.standard_normal(ne["a_up"].shape)).astype(np.float32))
        if "h_loop" in ne:
            ne["h_loop"] = ne["h_loop"] + mx.array((0.4 * g.standard_normal(ne["h_loop"].shape)).astype(np.float32))
        for k in ("norm_s", "norm_a"):
            if k in ne:
                ne[k] = mx.array((1.0 + 0.1 * g.standard_normal(ne[k].shape)).astype(np.float32))
        if "pre_beta" in ne:
            ne["pre_beta"] = mx.array((-1.0 + 0.5 * g.standard_normal(ne["pre_beta"].shape)).astype(np.float32))
        out["entry"][q] = ne
    for part in ("core_lora", "coda_lora"):
        pd = {}
        for L, d in loop[part].items():
            ld = {}
            for s, v in d.items():
                if isinstance(v, dict) and "a" in v and "b" in v:
                    nd = {
                        "a": v["a"],
                        "b": {q: mx.array((scale * g.standard_normal(bq.shape)).astype(np.float32))
                              for q, bq in v["b"].items()},
                    }
                    if "sigma" in v:
                        nd["sigma"] = {
                            q: sq + mx.array((0.15 * g.standard_normal(sq.shape)).astype(np.float32))
                            for q, sq in v["sigma"].items()
                        }
                    ld[s] = nd
                elif isinstance(v, tuple):
                    if s == block.LOOP_MLP:
                        ld[s] = (v[0], v[1], mx.array((scale * g.standard_normal(v[2].shape)).astype(np.float32)))
                    elif len(v) == 3:
                        ld[s] = (
                            v[0],
                            mx.array((scale * g.standard_normal(v[1].shape)).astype(np.float32)),
                            v[2] + mx.array((0.15 * g.standard_normal(v[2].shape)).astype(np.float32)),
                        )
                    else:
                        ld[s] = (v[0], mx.array((scale * g.standard_normal(v[1].shape)).astype(np.float32)))
                else:
                    ld[s] = mx.array((scale * g.standard_normal(v.shape)).astype(np.float32))
            pd[L] = ld
        out[part] = pd
    if "halt" in loop:
        out["halt"] = {
            "proj_w": mx.array((scale * g.standard_normal(loop["halt"]["proj_w"].shape)).astype(np.float32)),
            "proj_b": mx.array((scale * g.standard_normal(loop["halt"]["proj_b"].shape)).astype(np.float32)),
        }
    return out


class _ShapeBox:
    def __init__(self, shape):
        self.shape = shape


class _LinBox:
    def __init__(self, din, dout):
        self.m = _ShapeBox((din, dout))


class _GateBox:
    def __init__(self, n_exp, hidden):
        self.weight = _ShapeBox((n_exp, hidden))


class _HCBox:
    def __init__(self, mixes=24, n_scale=3):
        self.bias = _ShapeBox((mixes,))
        self.scale = _ShapeBox((n_scale,))


class _FullDSV41WeightStub:
    """Zero-memory geometry stub matching full DeepSeek-V4.1 (D=5120, H=64, E=384, index sources 24/28/32)."""

    def __init__(self, layer):
        self.layer = layer
        self.config = {"num_attention_heads": 64}
        self.attn_norm = _ShapeBox((5120,))
        self.wq_a = _LinBox(5120, 1280)
        self.wkv = _LinBox(5120, 512)
        self.wo_b = _LinBox(8192, 5120)
        self.w1 = _LinBox(5120, 2304)
        self.w3 = _LinBox(5120, 2304)
        self.gate = _GateBox(384, 5120)
        self.hc_attn = _HCBox(24, 3)
        self.hc_ffn = _HCBox(24, 3)
        self.index_source = layer in (24, 28, 32)
        if self.index_source:
            self.idx_w = _ShapeBox((64, 5120))


def test_r6_preset_exact_param_counts_on_full_dsv41_geometry():
    weights = {L: _FullDSV41WeightStub(L) for L in range(24, 40)}
    expected = {"12m": 12_208_033, "41m": 41_633_745, "53m": 53_430_225}
    for preset, want_n in expected.items():
        kw = LP.preset_spec_kwargs(preset)
        spec = LP.LoopSpec(24, 36, passes=3, lora_mode="stem", seed=4242, **kw)
        loop = LP.init_loop(spec, {}, hidden=5120, hc_mult=4, weights=weights, coda=(36, 37, 38, 39))
        tensors = LP.loop_to_tensors(loop)
        got_n = int(sum(v.size for v in tensors.values()))
        assert got_n == want_n, f"preset {preset}: got {got_n:,} != expected {want_n:,}"
        # CLI preset expansion produces the exact same spec
        cli_args = TRAIN_CLI.parse_args([
            "--pack", "p", "--entries", "e", "--rows", "r.jsonl", "--out", "o", "--preset", preset,
        ])
        cli_spec = TRAIN_CLI.build_spec_from_args(cli_args)
        assert cli_spec == spec

    # Explicit CLI override on top of preset (53m with --loop-mlp-dim 64 == 41m param count)
    ov_args = TRAIN_CLI.parse_args([
        "--pack", "p", "--entries", "e", "--rows", "r.jsonl", "--out", "o",
        "--preset", "53m", "--loop-mlp-dim", "64",
    ])
    ov_spec = TRAIN_CLI.build_spec_from_args(ov_args)
    assert ov_spec.loop_mlp_dim == 64 and ov_spec.entry_swiglu and ov_spec.pass_split_b


def _central_fd_rel(fn, x_np, grad_np, rng, eps=5e-3):
    assert np.linalg.norm(grad_np) > 1e-7, "zero analytical gradient"
    r = rng.standard_normal(x_np.shape).astype(np.float32)
    v = grad_np / np.linalg.norm(grad_np) + 0.3 * r / np.linalg.norm(r)
    v = (v / np.linalg.norm(v)).astype(np.float32)
    an = float(np.sum(grad_np * v, dtype=np.float64))
    fd1 = (fn((x_np + eps * v).astype(np.float32)) - fn((x_np - eps * v).astype(np.float32))) / (2.0 * eps)
    fd2 = (fn((x_np + 2.0 * eps * v).astype(np.float32)) - fn((x_np - 2.0 * eps * v).astype(np.float32))) / (4.0 * eps)
    fd_rich = (4.0 * fd1 - fd2) / 3.0
    best = min((fd1, fd2, fd_rich), key=lambda d: abs(d - an))
    return abs(best - an) / max(abs(best), abs(an), 1e-8)


def test_r6_53m_isolated_central_fd_vjps_below_1e4(monkeypatch):
    monkeypatch.setattr(block, "quantize_activation", lambda x, kind="fp8": x)
    g = np.random.default_rng(101)

    # (a) BoRA: einsum parity + central FD < 1e-4 on (x, A, B, sigma)
    t_len, b_blk, in_d, out_d, r_k = 6, 4, 32, 24, 6
    x_np = g.standard_normal((t_len, in_d)).astype(np.float32)
    a_np = (0.3 * g.standard_normal((in_d, r_k))).astype(np.float32)
    b_np = (0.3 * g.standard_normal((r_k, out_d))).astype(np.float32)
    sig_np = (np.eye(b_blk, dtype=np.float32)[:, :, None] + 0.2 * g.standard_normal((b_blk, b_blk, r_k))).astype(np.float32)
    c_np = g.standard_normal((t_len, out_d)).astype(np.float32)

    y_mlx = np.array(block.bora_delta(mx.array(x_np), mx.array(a_np), mx.array(b_np), mx.array(sig_np)), np.float32)
    h_ref = np.einsum("tju,juk->tjk", x_np.reshape(t_len, b_blk, in_d // b_blk), a_np.reshape(b_blk, in_d // b_blk, r_k))
    z_ref = np.einsum("ijk,tjk->tik", sig_np, h_ref)
    y_ref = np.einsum("tik,ikv->tiv", z_ref, b_np.reshape(r_k, b_blk, out_d // b_blk).transpose(1, 0, 2)).reshape(t_len, out_d)
    assert np.allclose(y_mlx, y_ref, atol=1e-5, rtol=1e-5)

    _, (dx, da, db, dsig) = mx.vjp(
        block.bora_delta,
        [mx.array(x_np), mx.array(a_np), mx.array(b_np), mx.array(sig_np)],
        [mx.array(c_np)],
    )
    mx.eval(dx, da, db, dsig)
    for name, val, grad, fn in (
        ("bora.x", x_np, np.array(dx, np.float32),
         lambda v: float(np.sum(np.array(block.bora_delta(mx.array(v), mx.array(a_np), mx.array(b_np), mx.array(sig_np)), np.float32) * c_np, dtype=np.float64))),
        ("bora.a", a_np, np.array(da, np.float32),
         lambda v: float(np.sum(np.array(block.bora_delta(mx.array(x_np), mx.array(v), mx.array(b_np), mx.array(sig_np)), np.float32) * c_np, dtype=np.float64))),
        ("bora.b", b_np, np.array(db, np.float32),
         lambda v: float(np.sum(np.array(block.bora_delta(mx.array(x_np), mx.array(a_np), mx.array(v), mx.array(sig_np)), np.float32) * c_np, dtype=np.float64))),
        ("bora.sigma", sig_np, np.array(dsig, np.float32),
         lambda v: float(np.sum(np.array(block.bora_delta(mx.array(x_np), mx.array(a_np), mx.array(b_np), mx.array(v)), np.float32) * c_np, dtype=np.float64))),
    ):
        rel = _central_fd_rel(fn, val, grad, g, eps=1e-3)
        assert rel < 1e-4, f"{name} FD rel={rel}"

    # (b) LoopSwiGLU: central FD < 1e-4 on (xf, w_gate, w_up, w_down)
    d_m = 16
    xf_np = g.standard_normal((t_len, in_d)).astype(np.float32)
    wg_np = (0.3 * g.standard_normal((in_d, d_m))).astype(np.float32)
    wu_np = (0.3 * g.standard_normal((in_d, d_m))).astype(np.float32)
    wd_np = (0.3 * g.standard_normal((d_m, in_d))).astype(np.float32)
    clm = g.standard_normal((t_len, in_d)).astype(np.float32)
    _, (dxf, dwg, dwu, dwd) = mx.vjp(
        block.loop_mlp_forward,
        [mx.array(xf_np), mx.array(wg_np), mx.array(wu_np), mx.array(wd_np)],
        [mx.array(clm)],
    )
    mx.eval(dxf, dwg, dwu, dwd)
    for name, val, grad, fn in (
        ("lmlp.xf", xf_np, np.array(dxf, np.float32),
         lambda v: float(np.sum(np.array(block.loop_mlp_forward(mx.array(v), mx.array(wg_np), mx.array(wu_np), mx.array(wd_np)), np.float32) * clm, dtype=np.float64))),
        ("lmlp.w_gate", wg_np, np.array(dwg, np.float32),
         lambda v: float(np.sum(np.array(block.loop_mlp_forward(mx.array(xf_np), mx.array(v), mx.array(wu_np), mx.array(wd_np)), np.float32) * clm, dtype=np.float64))),
        ("lmlp.w_up", wu_np, np.array(dwu, np.float32),
         lambda v: float(np.sum(np.array(block.loop_mlp_forward(mx.array(xf_np), mx.array(wg_np), mx.array(v), mx.array(wd_np)), np.float32) * clm, dtype=np.float64))),
        ("lmlp.w_down", wd_np, np.array(dwd, np.float32),
         lambda v: float(np.sum(np.array(block.loop_mlp_forward(mx.array(xf_np), mx.array(wg_np), mx.array(wu_np), mx.array(v)), np.float32) * clm, dtype=np.float64))),
    ):
        rel = _central_fd_rel(fn, val, grad, g, eps=1e-3)
        assert rel < 1e-4, f"{name} FD rel={rel}"

    # (c) WorkspaceEntryV2 with entry_swiglu=True & entry_ortho_inj=True: central FD < 1e-4 on all params
    s_len, hc, dd, rr = 8, 4, 24, 8
    anc_np = g.standard_normal((s_len, hc, dd)).astype(np.float32)
    st_np = g.standard_normal((s_len, hc, dd)).astype(np.float32)
    e_np = {
        "gs": (3.0 + 0.3 * g.standard_normal((hc, dd))).astype(np.float32),
        "a": (0.3 * g.standard_normal((2 * dd, rr))).astype(np.float32),
        "a_up": (0.3 * g.standard_normal((2 * dd, rr))).astype(np.float32),
        "b": (0.3 * g.standard_normal((rr, dd))).astype(np.float32),
        "h_loop": (2.0 * np.eye(hc, dtype=np.float32) + 0.4 * g.standard_normal((hc, hc))).astype(np.float32),
        "norm_s": (1.0 + 0.1 * g.standard_normal((dd,))).astype(np.float32),
        "norm_a": (1.0 + 0.1 * g.standard_normal((dd,))).astype(np.float32),
        "tau_gs_delta": (0.25 * g.standard_normal((hc, dd))).astype(np.float32),
    }
    ce_np = g.standard_normal((s_len, hc, dd)).astype(np.float32)
    e_mx = {k: mx.array(v) for k, v in e_np.items()}
    # Verify OrthoInj keeps unit anchor (when b=0 and alpha=const, (out - af) is orthogonal to af!)
    e_nob = dict(e_mx, b=mx.zeros((rr, dd), dtype=mx.float32), gs=mx.zeros((hc, dd), dtype=mx.float32),
                 tau_gs_delta=mx.zeros((hc, dd), dtype=mx.float32))
    out_orth = np.array(LP.entry_forward(
        mx.array(anc_np), mx.array(st_np), e_nob, entry_gate_mode="rlt", gs_bias=0.0,
        sinkhorn_iters=10, tau=0.5, entry_ortho_inj=True,
    ), np.float32)
    diff_orth = out_orth - anc_np
    dot_anc = np.sum(diff_orth * anc_np, axis=-1) / (np.linalg.norm(diff_orth, axis=-1) * np.linalg.norm(anc_np, axis=-1) + 1e-8)
    assert np.abs(dot_anc).max() < 1e-5, f"OrthoInj not orthogonal to anchor: max cos={np.abs(dot_anc).max()}"

    da_e, ds_e, gp_e = LP.entry_vjp(
        mx.array(anc_np), mx.array(st_np), e_mx, mx.array(ce_np),
        entry_gate_mode="rlt", gs_bias=-3.0, sinkhorn_iters=10, tau=0.5, entry_ortho_inj=True,
    )
    for name, val, grad in [("anchor", anc_np, np.array(da_e, np.float32)), ("s", st_np, np.array(ds_e, np.float32))] + [
        (k, e_np[k], np.array(gp_e[k], np.float32)) for k in e_np
    ]:
        def _efn(v, _name=name):
            a2, s2, d2 = anc_np, st_np, dict(e_np)
            if _name == "anchor":
                a2 = v
            elif _name == "s":
                s2 = v
            else:
                d2[_name] = v
            o = LP.entry_forward(
                mx.array(a2), mx.array(s2), {k: mx.array(x) for k, x in d2.items()},
                entry_gate_mode="rlt", gs_bias=-3.0, sinkhorn_iters=10, tau=0.5, entry_ortho_inj=True,
            )
            return float(np.sum(np.array(o, np.float32) * ce_np, dtype=np.float64))

        rel = _central_fd_rel(_efn, val, grad, g, eps=1e-2)
        assert rel < 1e-4, f"entry_swiglu+ortho_inj {name} FD rel={rel}"

    # (d) block.Layer with BoRA, LoopSwiGLU, q_temp, layerscale, tau_lora_scale: central FD < 1e-4
    W = SynthW(seed=33)
    W.seed = 0
    _fix_routes(W)
    h0, pre0, st0, _, _ = _inputs(3, s=16)
    h0 = h0.astype(mx.float32)
    st0 = dict(st0, shared_kv=[st0["shared_kv"][0].astype(mx.float32)])
    rk = 4
    sig_eye = LP._bora_eye(4, rk)
    layer_lora = {
        "wq_a": (mx.array((0.2 * g.standard_normal((D, 128 if False else W.wq_a.m.shape[1]))[:, :rk]).astype(np.float32)),
                 mx.array((0.2 * g.standard_normal((rk, W.wq_a.m.shape[1]))).astype(np.float32)),
                 mx.array((sig_eye + 0.1 * g.standard_normal(sig_eye.shape)).astype(np.float32))),
        "wo_b": (mx.array((0.2 * g.standard_normal((W.wo_b.m.shape[0], rk))).astype(np.float32)),
                 mx.array((0.2 * g.standard_normal((rk, W.wo_b.m.shape[1]))).astype(np.float32)),
                 mx.array((sig_eye + 0.1 * g.standard_normal(sig_eye.shape)).astype(np.float32))),
        "w1": (mx.array((0.2 * g.standard_normal((W.w1.m.shape[0], rk))).astype(np.float32)),
               mx.array((0.2 * g.standard_normal((rk, W.w1.m.shape[1]))).astype(np.float32)),
               mx.array((sig_eye + 0.1 * g.standard_normal(sig_eye.shape)).astype(np.float32))),
        block.LOOP_MLP: (
            mx.array((0.2 * g.standard_normal((D, 12))).astype(np.float32)),
            mx.array((0.2 * g.standard_normal((D, 12))).astype(np.float32)),
            mx.array((0.2 * g.standard_normal((12, D))).astype(np.float32)),
        ),
        block.Q_TEMP: mx.array((0.15 * g.standard_normal((CFG["num_attention_heads"],))).astype(np.float32)),
        block.LAYERSCALE: mx.array((0.15 * g.standard_normal((2,))).astype(np.float32)),
        block.TAU_LORA_SCALE: mx.array((0.15 * g.standard_normal((2,))).astype(np.float32)),
    }
    lay = block.Layer(W, scale=2.0, strict_attn=False, tau=0.5)
    c_ho = mx.array(g.standard_normal(h0.shape).astype(np.float32))
    c_po = mx.array((0.1 * g.standard_normal(pre0.shape)).astype(np.float32))
    outs_f, pres_f, store_f = lay.forward([h0], [pre0], layer_lora, dict(st0))
    _, _, lgrads = lay.backward([h0], [pre0], layer_lora, dict(st0), store_f, [c_ho], [c_po])

    def _layer_loss(ll):
        oh, op, _ = lay.forward([h0], [pre0], ll, dict(st0))
        return float(np.sum(np.array(oh[0], np.float32) * np.array(c_ho, np.float32), dtype=np.float64)
                     + np.sum(np.array(op[0], np.float32) * np.array(c_po, np.float32), dtype=np.float64))

    for site_k, idx_t in (
        ("wq_a", 0), ("wq_a", 1), ("wq_a", 2),
        ("wo_b", 1), ("wo_b", 2),
        ("w1", 2),
        (block.LOOP_MLP, 0), (block.LOOP_MLP, 1), (block.LOOP_MLP, 2),
        (block.Q_TEMP, None), (block.LAYERSCALE, None), (block.TAU_LORA_SCALE, None),
    ):
        val = np.array(layer_lora[site_k] if idx_t is None else layer_lora[site_k][idx_t], np.float32)
        gr = np.array(lgrads[site_k] if idx_t is None else lgrads[site_k][idx_t], np.float32)

        def _lfn(v, _sk=site_k, _it=idx_t):
            ll2 = dict(layer_lora)
            if _it is None:
                ll2[_sk] = mx.array(v)
            else:
                tup = list(ll2[_sk])
                tup[_it] = mx.array(v)
                ll2[_sk] = tuple(tup)
            return _layer_loss(ll2)

        rel = _central_fd_rel(_lfn, val, gr, g, eps=1e-2)
        assert rel < 1e-4, f"Layer {site_k}[{idx_t}] FD rel={rel}"

    # (e) RLD soft floor + ceiling: exact zero inside band + central FD < 1e-4 outside band
    sp_np = g.standard_normal((8, 4, 16)).astype(np.float32)
    # Inside [0.05, 0.50]: ratio ~ 0.2 -> loss == 0
    sc_mid = (sp_np + 0.2 * sp_np).astype(np.float32)
    lv_mid, dsc_mid, dsp_mid = LP.rld_loss_and_grads(mx.array(sc_mid), mx.array(sp_np), floor=0.05, ceiling=0.50, weight=1.0)
    assert lv_mid == 0.0 and float(mx.max(mx.abs(dsc_mid)).item()) == 0.0
    # Outside band: below floor (0.01) and above ceiling (0.9)
    for mult_r, tag in ((0.01, "below_floor"), (0.9, "above_ceiling")):
        sc_np = (sp_np + mult_r * g.standard_normal(sp_np.shape)).astype(np.float32)
        lv, dsc, dsp = LP.rld_loss_and_grads(mx.array(sc_np), mx.array(sp_np), floor=0.05, ceiling=0.50, weight=1.0)
        assert lv > 0.0, tag
        rel_c = _central_fd_rel(
            lambda v: float(LP.rld_update_norm_loss(mx.array(v), mx.array(sp_np), floor=0.05, ceiling=0.50).item()),
            sc_np, np.array(dsc, np.float32), g, eps=1e-2,
        )
        rel_p = _central_fd_rel(
            lambda v: float(LP.rld_update_norm_loss(mx.array(sc_np), mx.array(v), floor=0.05, ceiling=0.50).item()),
            sp_np, np.array(dsp, np.float32), g, eps=1e-2,
        )
        assert rel_c < 1e-4 and rel_p < 1e-4, f"RLD {tag} FD rel_c={rel_c} rel_p={rel_p}"


def test_r6_53m_pass_split_b_bora_bptt_fd_and_zero_identity(monkeypatch):
    monkeypatch.setattr(block, "quantize_activation", lambda x, kind="fp8": x)
    m = _r6_model(
        passes=3, fp32=True, fixed_routes=True, with_index_source=False,
        entry_swiglu=True, entry_ortho_inj=True, bora_blocks=4,
        pass_split_b=True, router_pass_split_b=True, loop_mlp_dim=16,
        use_q_temp=True, use_layerscale_p=True,
    )
    none = {L: {} for L in m.layers}
    rows = _rows(n=1, s=(20,))
    stock = T.Model.logprobs_batched(m, rows, none, 2.0)

    g = np.random.default_rng(77)
    loop = _perturb_v2_loop_full(m.new_loop(), g, scale=0.12)
    for q in loop["entry"]:
        loop["entry"][q]["gs"] = loop["entry"][q]["gs"] + 3.0
    m.set_loop(loop)

    # T=1 bitwise stock identity & zeroed Gate-0 bitwise stock identity
    m.passes = 1
    assert np.array_equal(m.logprobs_batched(rows, none, 2.0)[0], stock[0])
    m.set_loop(X._zeroed(loop))
    for depth in (2, 3):
        m.passes = depth
        assert np.array_equal(m.logprobs_batched(rows, none, 2.0)[0], stock[0]), depth

    # Restore perturbed loop & verify end-to-end BPTT FD across all new pass-split / BoRA / SwiGLU / q_temp / LS keys
    m.set_loop(loop)
    m.passes = 3
    s = len(rows[0]["input_ids"]) - 1
    c_h = [mx.array(g.standard_normal((s, 4, D)).astype(np.float32))]
    c_p = [mx.array((0.1 * g.standard_normal((s, 4))).astype(np.float32))]
    grads = _chain_grads(m, rows, none, 2.0, c_h, c_p)
    allp = LP.loop_to_tensors(loop)
    keys = [
        "loop.entry.p1.a_up", "loop.entry.p2.a_up",
        "loop.core.blocks.22.attn.linears.wq_a.lora_a",
        "loop.core.blocks.22.attn.linears.wq_a.p1.lora_b",
        "loop.core.blocks.22.attn.linears.wq_a.p2.lora_b",
        "loop.core.blocks.22.attn.linears.wq_a.p1.bora_sigma",
        "loop.core.blocks.22.attn.linears.wq_a.p2.bora_sigma",
        "loop.core.blocks.22.ffn.gate.lora_a",
        "loop.core.blocks.22.ffn.gate.p1.lora_b",
        "loop.core.blocks.22.ffn.gate.p2.lora_b",
        "loop.core.blocks.22.loop_mlp.w_gate",
        "loop.core.blocks.22.loop_mlp.w_up",
        "loop.core.blocks.22.loop_mlp.w_down",
        "loop.core.blocks.22.attn.p1.q_temp",
        "loop.core.blocks.22.attn.p2.q_temp",
        "loop.core.blocks.22.p1.layerscale",
        "loop.core.blocks.22.p2.layerscale",
        "loop.core.blocks.22.tau_lora_scale",
        "loop.coda.blocks.24.attn.linears.wo_b.bora_sigma",
    ]
    for k in keys:
        x, gk = allp[k], grads[k]
        assert np.linalg.norm(gk) > 1e-6, f"zero BPTT grad on {k}"
        r_dir = g.standard_normal(x.shape).astype(np.float32)
        v = gk / np.linalg.norm(gk) + 0.3 * r_dir / np.linalg.norm(r_dir)
        v = (v / np.linalg.norm(v)).astype(np.float32)
        an = float(np.sum(gk * v, dtype=np.float64))
        ests = []
        for eps in (2e-2, 1e-2):
            outs = []
            for sg in (1.0, -1.0):
                t2 = dict(allp)
                t2[k] = (x + sg * eps * v).astype(np.float32)
                m.set_loop(LP.tensors_to_loop(t2, m.spec))
                outs.append(_chain_loss(m, rows, none, 2.0, c_h, c_p))
            ests.append((outs[0] - outs[1]) / (2.0 * eps))
        m.set_loop(loop)
        best = min([ests[0], ests[1], (4 * ests[1] - ests[0]) / 3], key=lambda fd: abs(fd - an))
        rel = abs(best - an) / max(abs(best), abs(an), 1e-8)
        assert rel < 4e-3, f"R6-53M BPTT FD mismatch on {k}: best={best} an={an} rel={rel}"


def test_r6_lora_muon_newton_schulz5_and_exact_resume(tmp_path):
    g = np.random.default_rng(55)
    # Tall (32x8) and wide (8x32) semi-orthogonality
    for shape in ((32, 8), (8, 32), (16, 16)):
        mat = g.standard_normal(shape).astype(np.float32)
        orth = np.array(LP.newton_schulz5(mx.array(mat), steps=5), np.float32)
        assert orth.shape == shape and np.isfinite(orth).all()
        gram = orth.T @ orth if shape[0] >= shape[1] else orth @ orth.T
        # Quintic NS5 converges singular values into ~[0.7, 1.2] around I
        assert np.allclose(gram, np.eye(min(shape)), atol=0.35)

    # Full LoRA-Muon training + checkpoint save + exact resume on R6-53M architecture
    sup, ret = _sft_rows()
    cfg = S.SFTConfig(
        steps=6, rows_per_step=2, rows_per_pass=2, max_train_passes=3,
        ret_frac=0.0, lr=1e-2, gate_lr_mult=3.0, lora_lr=3e-3, lora_b_lr_mult=5.0,
        router_lr=5e-3, gate_clip=0.5, kl_window=8, kl_topk=16, lam_kl=0.1,
        deep_sup_weights=(0.25, 0.75), lam_rld=0.05, ema_decay=0.95,
        optimizer="lora_muon", muon_beta=0.95, famo=True, depth_curriculum="0:3=1.0", seed=11,
    )

    def make_tr(sub):
        m = _r6_model(
            passes=3, entry_swiglu=True, entry_ortho_inj=True, bora_blocks=4,
            pass_split_b=True, router_pass_split_b=True, loop_mlp_dim=16,
            use_q_temp=True, use_layerscale_p=True,
        )
        m.stop_id = STOP
        m.set_loop(m.new_loop())
        return S.LoopSFT(m, sup, ret, cfg, tmp_path / sub, log=lambda r: None)

    a = make_tr("a")
    before = S.val_nll(a.m, sup, [3])[3]
    recs = [a.train_step() for _ in range(4)]
    assert all(np.isfinite(r["grad_norm"]) for r in recs)
    assert all("rld" in r and "famo_weights" in r for r in recs)
    assert "muon_m" in a.opt and len(a.opt["muon_m"]) > 0
    # Verify Muon keys are ONLY 2D matrices and NEVER 1D/gate/sigma/q_temp/layerscale
    for mk in a.opt["muon_m"]:
        assert not LP.is_no_wd_key(mk), f"no-wd key {mk} leaked into Muon!"
        assert a.opt["muon_m"][mk].ndim == 2
    after = S.val_nll(a.m, sup, [3])[3]
    assert after < before - 1e-3

    # Exact resume including muon_m, EMA, and FAMO state
    b = make_tr("b")
    for _ in range(2):
        b.train_step()
    ckpt = b.save()
    c = make_tr("c")
    c.load(ckpt)
    for _ in range(2):
        c.train_step()
    pa, pc = LP.loop_to_tensors(a.m.loop), LP.loop_to_tensors(c.m.loop)
    assert all(np.array_equal(pa[k], pc[k]) for k in pa)
    assert all(np.array_equal(a.ema[k], c.ema[k]) for k in a.ema)
    assert np.allclose(a.famo.logits, c.famo.logits, atol=0.0)


def test_r6_famo_and_gora_rank_allocation():
    # FAMO shifts weight toward lagging task and away from fast-improving task
    famo = S.FAMO(lr=0.2, gamma=0.0)
    w0 = famo.weights(["ce_t2", "ce_t3", "kl"])
    assert all(abs(v - 1.0) < 1e-6 for v in w0.values())
    famo.update({"ce_t2": 2.0, "ce_t3": 2.0, "kl": 0.5})
    w1 = famo.update({"ce_t2": 1.0, "ce_t3": 2.4, "kl": 0.5})
    assert w1["ce_t3"] > w1["ce_t2"], f"FAMO should upweight lagging ce_t3 vs fast ce_t2: {w1}"
    sd = famo.state_dict()
    famo2 = S.FAMO(lr=0.2, gamma=0.0)
    famo2.load_state_dict(sd)
    assert np.array_equal(famo.logits, famo2.logits)

    # GoRA pre-step-0 gradient-sensitivity rank allocator
    m = _r6_model(
        passes=3, entry_swiglu=True, entry_ortho_inj=True, bora_blocks=4,
        pass_split_b=True, loop_mlp_dim=16, lora_ranks="22:8,23:8,24:8",
    )
    sup, _ = _sft_rows()
    ranks, scores = S.gora_allocate_ranks(
        m, sup[:2], probe_steps=2, scale=2.0, min_rank=4, max_rank=16, rank_step=4,
    )
    assert set(ranks) == {22, 23, 24}
    assert all(4 <= r <= 16 and r % 4 == 0 for r in ranks.values())
    assert all(s > 0.0 for s in scores.values())


def test_r6_redi_opdvr_rltt_sapo_losses_and_stages(tmp_path):
    g = np.random.default_rng(88)
    # (a) REDI token loss FD & monotonicity
    lg_np = g.standard_normal((10, V)).astype(np.float32)
    tgt_np = g.integers(0, V, size=(10,), dtype=np.int32)
    em_np = np.array([0, 1, 1, 0, 1, 0, 0, 1, 0, 0], dtype=np.float32)
    (lv,), (dlg,) = mx.vjp(
        lambda z: S.redi_token_loss(z, mx.array(tgt_np), mx.array(em_np), clip_nll=10.0),
        [mx.array(lg_np)], [mx.array(1.0, dtype=mx.float32)],
    )
    mx.eval(lv, dlg)
    assert float(lv.item()) > 0.0
    rel = _central_fd_rel(
        lambda v: float(S.redi_token_loss(mx.array(v), mx.array(tgt_np), mx.array(em_np), clip_nll=10.0).item()),
        lg_np, np.array(dlg, np.float32), g, eps=1e-2,
    )
    assert rel < 1e-4, f"REDI FD rel={rel}"
    # Unmasked tokens receive exact zero grad; masked target logits receive positive grad (GD pushes wrong token DOWN)
    dlg_np = np.array(dlg, np.float32)
    assert np.all(dlg_np[em_np == 0] == 0.0)
    for idx_m in np.flatnonzero(em_np > 0):
        assert dlg_np[idx_m, tgt_np[idx_m]] > 0.0

    # (b) SAPO asymmetric sigmoid gate + LUFFY + Dr.GRPO counterfactual depth lift
    advs = S.counterfactual_depth_advantages(
        rewards_loop=[1.0, 0.0, 1.0, 0.0],
        rewards_t1_mean=[0.0, 0.0, 1.0, 1.0],
        group_ids=["g1", "g1", "g2", "g2"],
    )
    # g1: r_eff = [1.0, 0.0] -> mean 0.5 -> [+0.5, -0.5] (NO std division!)
    # g2: r_eff = [0.0, -1.0] -> mean -0.5 -> [+0.5, -0.5]
    assert np.allclose(advs, [0.5, -0.5, 0.5, -0.5], atol=1e-6)
    lr_np = (0.3 * g.standard_normal((8,))).astype(np.float32)
    for adv_v, off_p, lb in ((1.0, False, 0.0), (-1.0, False, 0.0), (1.0, True, 0.1)):
        (_, (dg,)) = mx.vjp(
            lambda z: mx.sum(S.sapo_gate(z, adv_v, tau_pos=1.0, tau_neg=1.05, luffy_beta=lb, off_policy=off_p)),
            [mx.array(lr_np)], [mx.array(1.0, dtype=mx.float32)],
        )
        mx.eval(dg)
        rel_s = _central_fd_rel(
            lambda v: float(mx.sum(S.sapo_gate(mx.array(v), adv_v, tau_pos=1.0, tau_neg=1.05,
                                               luffy_beta=lb, off_policy=off_p)).item()),
            lr_np, np.array(dg, np.float32), g, eps=1e-2,
        )
        assert rel_s < 1e-4, f"SAPO FD rel={rel_s}"

    # (c) End-to-end LoopSFT steps across REDI (SFT), OPDVR stage, and RLTT+SAPO stage
    sup, ret = _sft_rows()
    sup_redi = []
    for r in sup:
        r2 = dict(r)
        n_tok = len(r2["input_ids"]) - int(r2["loss_start"])
        em = np.zeros(n_tok, dtype=np.float32)
        em[:max(1, n_tok // 2)] = 1.0
        r2["error_mask"] = em.tolist()
        sup_redi.append(r2)
    m_redi = _r6_model(passes=3, entry_swiglu=True, entry_ortho_inj=True, bora_blocks=4, pass_split_b=True)
    m_redi.set_loop(m_redi.new_loop())
    tr_redi = S.LoopSFT(
        m_redi, sup_redi, [],
        S.SFTConfig(steps=2, rows_per_step=2, rows_per_pass=2, lam_kl=0.1, lam_redi=0.2, lam_rld=0.05,
                    optimizer="lora_muon", depth_curriculum="0:3=1.0", kl_window=8, kl_topk=16, seed=1),
        tmp_path / "redi", log=lambda r: None,
    )
    rec_redi = tr_redi.train_step()
    assert rec_redi["redi"] > 0.0 and np.isfinite(rec_redi["grad_norm"])

    # OPDVR stage (online T=3 teacher -> T=2 student reverse-KL)
    m_opdvr = _r6_model(passes=3, entry_swiglu=True, entry_ortho_inj=True, bora_blocks=4, pass_split_b=True)
    m_opdvr.set_loop(m_opdvr.new_loop())
    tr_opdvr = S.LoopSFT(
        m_opdvr, sup, [],
        S.SFTConfig(steps=2, rows_per_step=2, rows_per_pass=2, stage="opdvr", opdvr_lam=1.0, lam_kl=0.05,
                    optimizer="lora_muon", depth_curriculum="0:2=1.0", kl_window=8, kl_topk=16, seed=2),
        tmp_path / "opdvr", log=lambda r: None,
    )
    rec_opdvr = tr_opdvr.train_step()
    assert "opdvr" in rec_opdvr and rec_opdvr["opdvr"] >= 0.0 and np.isfinite(rec_opdvr["grad_norm"])

    # RLTT + SAPO + Dr.GRPO + LUFFY stage (with intermediate pass credit!)
    sup_rl = []
    for idx_r, r in enumerate(sup):
        r2 = dict(r)
        r2["reward"] = 1.0 if idx_r % 2 == 0 else 0.0
        r2["reward_t1_mean"] = 0.0
        r2["group_id"] = "grp0"
        r2["off_policy"] = (idx_r % 2 == 0)
        sup_rl.append(r2)
    m_rl = _r6_model(passes=3, entry_swiglu=True, entry_ortho_inj=True, bora_blocks=4, pass_split_b=True)
    m_rl.set_loop(m_rl.new_loop())
    tr_rl = S.LoopSFT(
        m_rl, sup_rl, [],
        S.SFTConfig(steps=2, rows_per_step=2, rows_per_pass=2, stage="rltt_sapo",
                    deep_sup_weights=(0.25, 0.75), sapo_tau_pos=1.0, sapo_tau_neg=1.05, luffy_beta=0.1,
                    lam_kl=0.05, optimizer="lora_muon", depth_curriculum="0:3=1.0", kl_window=8, kl_topk=16, seed=3),
        tmp_path / "rltt", log=lambda r: None,
    )
    rec_rl = tr_rl.train_step()
    assert "rltt_sapo" in rec_rl and np.isfinite(rec_rl["grad_norm"]) and rec_rl["grad_norm"] > 0.0


@pytest.mark.parametrize("preset", ["12m", "41m", "53m"])
def test_r6_presets_synthetic_train_export_and_reload(tmp_path, preset):
    kw = LP.preset_spec_kwargs(preset)
    # Scale ranks / dims to synthetic test dimensions while preserving every architectural flag
    kw["entry_rank"] = 8
    kw["lora_ranks"] = "22:4,23:8,24:4"
    kw["lora_rank"] = 4
    if kw["router_lora_rank"] > 0:
        kw["router_lora_rank"] = 4
    if kw["indexer_lora_rank"] > 0:
        kw["indexer_lora_rank"] = 4
    if kw["loop_mlp_dim"] > 0:
        kw["loop_mlp_dim"] = 8 if preset == "41m" else 16

    m = _r6_model(passes=3, with_index_source=True, **kw)
    m.stop_id = STOP
    m.set_loop(m.new_loop())
    sup, ret = _sft_rows()
    cfg = S.SFTConfig(
        steps=2, rows_per_step=2, rows_per_pass=2, max_train_passes=3,
        lr=1e-2, gate_lr_mult=3.0, lora_lr=3e-3, lora_b_lr_mult=10.0, router_lr=5e-3,
        kl_window=8, kl_topk=16, lam_kl=0.1, deep_sup_weights=(0.25, 0.75),
        lam_rld=0.05, ema_decay=0.9, optimizer="lora_muon", depth_curriculum="0:3=1.0", seed=9,
    )
    tr = S.LoopSFT(m, sup, ret, cfg, tmp_path / f"run_{preset}", log=lambda r: None)
    tr.train_step()
    tr.train_step()
    ckpt = tr.save()

    # Reload trainer checkpoint via LP.load_loop
    spec_r, loop_r = LP.load_loop(ckpt / "loop")
    assert spec_r == m.spec
    t_orig, t_re = LP.loop_to_tensors(m.loop), LP.loop_to_tensors(loop_r)
    assert set(t_orig) == set(t_re) and all(np.array_equal(t_orig[k], t_re[k]) for k in t_orig)

    # Export regular, EMA, and zeroed sushi-dsv41-loop-v2 bundles & verify with X.check
    out_dir = tmp_path / f"export_{preset}"
    meta = X.export(ckpt, out_dir)
    assert meta["format"] == "sushi-dsv41-loop-v2"
    assert meta["preset"] == preset
    assert meta["entry_swiglu"] is kw["entry_swiglu"]
    assert meta["entry_ortho_inj"] is kw["entry_ortho_inj"]
    assert meta["bora_blocks"] == kw["bora_blocks"]
    assert meta["pass_split_b"] is kw["pass_split_b"]
    assert meta["router_pass_split_b"] is kw["router_pass_split_b"]
    assert meta["loop_mlp_dim"] == kw["loop_mlp_dim"]
    assert meta["use_q_temp"] is kw["use_q_temp"]
    assert meta["use_layerscale_p"] is kw["use_layerscale_p"]

    et = T.load_tensors(out_dir / "entry.safetensors")
    ct = T.load_tensors(out_dir / "core" / "adapter.safetensors")
    dt = T.load_tensors(out_dir / "coda" / "adapter.safetensors")
    if preset in ("41m", "53m"):
        assert meta["num_heads"] == CFG["num_attention_heads"]
        assert "entry.p1.a_up" in et and "entry.p2.a_up" in et
        assert "blocks.22.attn.linears.wq_a.p1.lora_b" in ct
        assert "blocks.22.attn.linears.wq_a.p2.lora_b" in ct
        assert "blocks.22.attn.linears.wq_a.p1.bora_sigma" in ct
        assert "blocks.22.attn.linears.wq_a.p2.bora_sigma" in ct
        assert "blocks.24.attn.linears.wq_a.bora_sigma" in dt
        assert "blocks.22.ffn.gate.p1.lora_b" in ct and "blocks.22.ffn.gate.p2.lora_b" in ct
        assert "blocks.22.loop_mlp.w_gate" in ct and "blocks.22.loop_mlp.w_down" in ct
        assert "blocks.22.attn.p1.q_temp" in ct and "blocks.22.attn.p2.q_temp" in ct
        assert "blocks.22.p1.layerscale" in ct and "blocks.22.p2.layerscale" in ct
    else:
        assert "entry.p1.a_up" not in et
        assert "blocks.22.attn.linears.wq_a.lora_b" in ct
        assert "blocks.22.loop_mlp.w_gate" not in ct

    # EMA and --zero exports pass X.check() cleanly
    meta_ema = X.export(ckpt, tmp_path / f"export_{preset}_ema", ema=True)
    assert meta_ema["source"]["ema"] is True
    meta_z = X.export(ckpt, tmp_path / f"export_{preset}_zero", zero=True)
    assert meta_z["zero_gates"] == {"p1": True, "p2": True}


def test_loop_sft_train_init_from_and_opdvr_npz(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import loop_sft_train as LST

    # Resolve direct loop dir, ckpt/loop, and ckpt/loop_ema
    ckpt = tmp_path / "step-000100"
    (ckpt / "loop").mkdir(parents=True)
    (ckpt / "loop_ema").mkdir(parents=True)
    (ckpt / "loop" / "loop_config.json").write_text("{}")
    (ckpt / "loop_ema" / "loop_config.json").write_text("{}")
    assert LST.resolve_loop_dir(ckpt, prefer_ema=False) == ckpt / "loop"
    assert LST.resolve_loop_dir(ckpt, prefer_ema=True) == ckpt / "loop_ema"
    assert LST.resolve_loop_dir(ckpt / "loop", prefer_ema=True) == ckpt / "loop"

    # Hydrate OPDVR top-K teacher tensors + old_logp from companion .npz shard
    ids = [1, 2, 3, 4, 5, 6]
    key = T.tokens_hex(ids[:-1])
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text(json.dumps({"input_ids": ids, "loss_start": 2, "shard_key": "s0"}) + "\n")
    npz_path = tmp_path / "opdvr_shard_0000.npz"
    np.savez(
        npz_path,
        s0_topk_ids=np.arange(12, dtype=np.int32).reshape(3, 4),
        s0_topk_logprobs=np.full((3, 4), -1.5, dtype=np.float16),
        s0_topk_rel=np.array([0, 1, 2], dtype=np.int64),
        s0_old_logp=np.array([-0.4, -0.5, -0.6], dtype=np.float32),
    )
    loaded, missing = LST.load_rows([str(rows_path)], {key: "entry_0"}, opdvr_npz=[str(npz_path)])
    assert missing == 0 and len(loaded) == 1
    r = loaded[0]
    assert r["teacher_topk_idx"].shape == (3, 4) and r["teacher_topk_idx"].dtype == np.int32
    assert r["teacher_topk_lp"].shape == (3, 4) and r["teacher_topk_lp"].dtype == np.float32
    assert np.array_equal(r["teacher_topk_rel"], np.array([0, 1, 2], dtype=np.int64))
    assert np.allclose(r["old_logp"], np.array([-0.4, -0.5, -0.6], dtype=np.float32))


def test_r6_freeze_coda_fused_safe_targets_and_phase_a(tmp_path):
    """Verify freeze_coda_layers (e.g. L38-39), 5 fused-safe targets {wq_a,wkv,wq_b,wo_b,w2}, and Phase A warmup."""
    import loop_export_sushi as X

    kw = LP.preset_spec_kwargs("53m")
    kw["targets"] = ("wq_a", "wkv", "wq_b", "wo_b", "w2")
    kw["freeze_coda_layers"] = (25,)
    kw["lora_ranks"] = "22-23:4,24:6"
    kw["entry_rank"] = 4
    kw["router_lora_rank"] = 2
    kw["indexer_lora_rank"] = 2
    kw["bora_blocks"] = 2
    kw["loop_mlp_dim"] = 4

    # Build a synthetic model with 2 coda layers (24, 25) where layer 25 is frozen
    cfg_m = dict(CFG, hidden_size=D)
    weights = {}
    for i, L in enumerate((21, 22, 23, 24, 25)):
        W = SynthW(seed=10 + i)
        W.config = cfg_m
        W.layer = L
        W.seed = i
        weights[L] = W
    g = np.random.default_rng(99)
    head = mx.array((0.05 * g.standard_normal((V, D))).astype(np.float32)).astype(mx.bfloat16)
    norm = mx.ones(D)

    def load_row(entry, n, comp=None):
        h, pre, st, _, _ = _inputs(int(entry), s=n)
        return h, pre, st

    spec = LP.LoopSpec(22, 24, passes=3, lora_mode="stem", seed=4242, **kw)
    m = LP.LoopModel.from_parts(
        spec, cfg=cfg_m, layers=(21, 22, 23, 24, 25), weights=weights, head=head, norm=norm, load_row=load_row,
    )
    m.stop_id = STOP
    m.set_loop(m.new_loop())

    # Layer 25 must have zero coda parameters
    assert list(m.loop["coda_lora"].keys()) == [24]
    t0 = {k: v.copy() for k, v in LP.loop_to_tensors(m.loop).items()}
    assert not any(".blocks.25." in k for k in t0)
    assert not any(".w1." in k or ".w3." in k or ".wo_a." in k for k in t0)
    assert any(".wq_b." in k for k in t0) and any(".w2." in k for k in t0)

    # GoRA must skip frozen coda layer 25
    sup, ret = _sft_rows()
    ranks, _ = S.gora_allocate_ranks(m, sup[:1], probe_steps=1, scale=2.0, min_rank=4, max_rank=8, rank_step=4)
    assert 25 not in ranks and 24 in ranks

    # Phase A (step 0): entry updates, all core/coda stay bitwise unchanged; Phase B (step 1): core/coda update
    cfg = S.SFTConfig(
        steps=2, rows_per_step=2, rows_per_pass=2, max_train_passes=3,
        lr=1e-2, gate_lr_mult=3.0, phase_a_steps=1, phase_a_gate_lr_mult=15.0,
        lora_lr=3e-3, lora_b_lr_mult=10.0, router_lr=5e-3,
        kl_window=8, kl_topk=16, lam_kl=0.1, deep_sup_weights=(0.25, 0.75),
        ema_decay=0.9, optimizer="lora_muon", depth_curriculum="0:3=1.0", seed=11,
    )
    tr = S.LoopSFT(m, sup, ret, cfg, tmp_path / "run_coda2", log=lambda r: None)
    tr.train_step()
    t1 = LP.loop_to_tensors(m.loop)
    assert any(not np.array_equal(t0[k], t1[k]) for k in t0 if k.startswith("loop.entry."))
    for k in t0:
        if k.startswith("loop.core.") or k.startswith("loop.coda."):
            assert np.array_equal(t0[k], t1[k]), f"Phase A unexpectedly modified {k}"

    tr.train_step()
    t2 = LP.loop_to_tensors(m.loop)
    assert any(not np.array_equal(t1[k], t2[k]) for k in t1 if k.startswith("loop.core."))
    assert any(not np.array_equal(t1[k], t2[k]) for k in t1 if k.startswith("loop.coda."))

    ckpt = tr.save()
    out_dir = tmp_path / "export_coda2"
    meta = X.export(ckpt, out_dir, ema=True)
    assert meta["coda"] == [24]
    ct = T.load_tensors(out_dir / "core" / "adapter.safetensors")
    dt = T.load_tensors(out_dir / "coda" / "adapter.safetensors")
    all_keys = set(ct) | set(dt)
    assert not any(".blocks.25." in k or ".w1." in k or ".w3." in k or ".wo_a." in k for k in all_keys)
    assert any(".wq_b." in k for k in all_keys) and any(".w2." in k for k in all_keys)


def test_r6_audit_fixes_rloo_drgrpo_ema_warmup_opdvr_ret_and_old_logp(tmp_path):
    """Verify verified audit fixes:
    G: RLOO shrinkage baseline keeps reward_t1_mean active instead of cancelling out.
    H: Constant Dr.GRPO norm_len eliminates per-sequence length bias.
    I: Intermediate RL heads are skipped in rltt_sapo; step-0 precompute_old_logp gives rho=1.0.
    K: EMA warmup decays init weight quickly instead of lingering at 0.985^step.
    OPDVR+ret: retention rows receive pure T=1 KL anchor without wasting an OPDVR T=3 forward."""
    # G: RLOO shrinkage baseline
    adv_shrink = S.counterfactual_depth_advantages(
        rewards_loop=[1.0, 1.0, 1.0, 1.0],
        rewards_t1_mean=[0.0, 0.0, 0.0, 0.0],
        group_ids=["g1", "g1", "g1", "g1"],
        shrinkage_kappa=1.5,
    )
    # b_i = (3*1 + 1.5*0) / 4.5 = 2/3 -> adv_i = +1/3 > 0 (did NOT cancel out!)
    assert np.allclose(adv_shrink, [1.0 / 3.0] * 4, atol=1e-6)
    adv_cancel = S.counterfactual_depth_advantages(
        rewards_loop=[1.0, 1.0, 1.0, 1.0],
        rewards_t1_mean=[0.0, 0.0, 0.0, 0.0],
        group_ids=["g1", "g1", "g1", "g1"],
        shrinkage_kappa=0.0,
    )
    assert np.allclose(adv_cancel, [0.0] * 4, atol=1e-6)

    # H: Dr.GRPO constant length normalization vs per-sequence normalization
    sup, ret = _sft_rows()
    m = _r6_model(passes=3, entry_swiglu=True, entry_ortho_inj=True, bora_blocks=4, pass_split_b=True)
    m.stop_id = STOP
    m.set_loop(m.new_loop())
    r0 = dict(sup[0])
    n0 = len(r0["input_ids"]) - int(r0["loss_start"])
    h, pre = m.final_states([r0], {L: {} for L in m.layers}, 2.0)
    dh_seq, _, _ = S.rltt_sapo_loss(
        m, h[0], pre[0], r0["input_ids"], r0["loss_start"],
        old_logp=np.zeros(n0, np.float32), advantage=1.0, dr_grpo_norm_len=None,
    )
    dh_const, _, _ = S.rltt_sapo_loss(
        m, h[0], pre[0], r0["input_ids"], r0["loss_start"],
        old_logp=np.zeros(n0, np.float32), advantage=1.0, dr_grpo_norm_len=float(2 * n0),
    )
    assert np.allclose(
        np.array(dh_const.astype(mx.float32), np.float32),
        0.5 * np.array(dh_seq.astype(mx.float32), np.float32),
        atol=1e-4,
    )

    # I: _inter_head returns None for rltt_sapo & precompute_old_logp sets exact LoopModel logprobs
    sup_rl = []
    for idx_r, r in enumerate(sup):
        r2 = dict(r)
        r2["advantage"] = 0.4 if idx_r % 2 == 0 else -0.4
        r2["reward"] = 1.0 if idx_r % 2 == 0 else 0.0
        r2["off_policy"] = (idx_r == 0)
        sup_rl.append(r2)
    n_pre = S.precompute_old_logp(m, sup_rl, passes=3, scale=2.0)
    assert n_pre == len(sup_rl)
    assert np.all(sup_rl[0]["old_logp"] == 0.0)  # off_policy LUFFY row gets exact zeros
    assert np.all(sup_rl[1]["old_logp"] < 0.0)   # on-policy row gets exact LoopModel logprobs

    tr_rl = S.LoopSFT(
        m, sup_rl, ret,
        S.SFTConfig(
            steps=2, rows_per_step=2, rows_per_pass=2, stage="rltt_sapo", ret_frac=0.0,
            deep_sup_weights=(0.25, 0.75), dr_grpo_norm_len=4096.0, rloo_shrinkage_kappa=1.5,
            ema_decay=0.985, ema_warmup=True, lam_kl=0.05, optimizer="lora_muon",
            depth_curriculum="0:3=1.0", kl_window=8, kl_topk=16, seed=5,
        ),
        tmp_path / "rl_audit", log=lambda r: None,
    )
    assert tr_rl._inter_head(sup_rl[:2], 3) is None
    t_init = {k: v.copy() for k, v in LP.loop_to_tensors(m.loop).items()}
    rec = tr_rl.train_step()
    assert np.isfinite(rec["grad_norm"]) and rec["grad_norm"] > 0.0
    # K: With ema_warmup at step 0, d = 1/10 = 0.1 so EMA moves 90% toward new weights (not 1.5%)
    t_after = LP.loop_to_tensors(m.loop)
    moved_k = next(k for k in t_init if not np.allclose(t_init[k], t_after[k]))
    expected_ema = 0.1 * t_init[moved_k] + 0.9 * t_after[moved_k]
    assert np.allclose(tr_rl.ema[moved_k], expected_ema, atol=1e-5)

    # OPDVR with ret replay: _compute_opdvr_teachers skips ret rows
    m_op = _r6_model(passes=3, entry_swiglu=True, entry_ortho_inj=True, bora_blocks=4, pass_split_b=True)
    m_op.stop_id = STOP
    m_op.set_loop(m_op.new_loop())
    tr_op = S.LoopSFT(
        m_op, sup, ret,
        S.SFTConfig(
            steps=2, rows_per_step=2, rows_per_pass=2, stage="opdvr", ret_frac=0.5,
            opdvr_lam=1.0, lam_kl=0.05, lam_stop=0.05, optimizer="lora_muon",
            depth_curriculum="0:2=1.0", kl_window=8, kl_topk=16, seed=6,
        ),
        tmp_path / "opdvr_ret", log=lambda r: None,
    )
    teachers = tr_op._compute_opdvr_teachers([sup[0], ret[0]])
    assert teachers[0] is not None and teachers[1] is None
    rec_op = tr_op.train_step()
    assert np.isfinite(rec_op["grad_norm"])

    # Rollout depth safety: require_rollout_passes rejects missing depth, honors per-row rollout_passes, and logs parity
    r_missing = dict(sup[1], off_policy=False)
    r_missing.pop("rollout_passes", None)
    with pytest.raises(ValueError, match="rollout_passes"):
        S.precompute_old_logp(m, [r_missing], passes=3, scale=2.0, require_rollout_passes=True)

    r_t2 = dict(sup[1], off_policy=False, rollout_passes=2)
    r_t2["old_logp"] = np.full(len(r_t2["input_ids"]) - int(r_t2["loss_start"]), -1.5, dtype=np.float32)
    parity = {}
    n_p = S.precompute_old_logp(m, [r_t2], passes=3, scale=2.0, require_rollout_passes=True, parity_out=parity)
    assert n_p == 1 and parity["depths_used"] == {2: 1} and parity["compared_rows"] == 1
    assert parity["max_abs_diff"] >= 0.0
    m.passes = 2
    ref_t2 = np.asarray(m.logprobs_batched([r_t2], {L: {} for L in m.layers}, 2.0)[0], dtype=np.float32)
    assert np.allclose(r_t2["old_logp"], ref_t2, atol=1e-6)


def test_r6_speed_phase1_exactness_wp0_wp3_wp4_wp5(tmp_path, monkeypatch):
    """Exactness tests for Phase 1 speedups (WP0 prof, WP3 head/loss chunking, WP4 QMM concat-rows, WP5 val prefix)."""
    from exl3_mlx import qmm_moe

    # WP3: chunk=4 vs chunk=64 (unchunked) exactness across head_ce_kl, REDI, OPDVR, and RLTT+SAPO
    sup, ret = _sft_rows()
    m = _r6_model(passes=3, entry_swiglu=True, entry_ortho_inj=True, bora_blocks=4, pass_split_b=True)
    m.stop_id = STOP
    g_p = np.random.default_rng(77)
    t_pert = {k: (v + 0.1 * g_p.standard_normal(v.shape)).astype(np.float32)
              for k, v in LP.loop_to_tensors(m.new_loop()).items()}
    m.set_loop(LP.tensors_to_loop(t_pert, m.spec))
    r0 = dict(sup[0])
    ids = r0["input_ids"]
    ls = int(r0["loss_start"])
    n = len(ids) - ls
    h, pre = m.final_states([r0], {L: {} for L in m.layers}, 2.0)

    # (a) head_ce_kl
    ce_w = np.full(n, 1.0 / n, np.float32)
    dh_a, dp_a, inf_a = LP.head_ce_kl(m, h[0], pre[0], ids, ls, ce_w=ce_w, chunk=4)
    dh_b, dp_b, inf_b = LP.head_ce_kl(m, h[0], pre[0], ids, ls, ce_w=ce_w, chunk=64)
    assert abs(inf_a["ce_sum"] - inf_b["ce_sum"]) < 1e-6
    assert np.allclose(np.array(dh_a.astype(mx.float32), np.float32),
                       np.array(dh_b.astype(mx.float32), np.float32), atol=1e-5, rtol=1e-5)
    assert np.allclose(np.array(dp_a.astype(mx.float32), np.float32),
                       np.array(dp_b.astype(mx.float32), np.float32), atol=1e-5, rtol=1e-5)

    # (b) REDI
    em = np.ones(n, np.float32)
    dh_a, dp_a, inf_a = S.redi_critical_token_loss(m, h[0], pre[0], ids, ls, em, chunk=4)
    dh_b, dp_b, inf_b = S.redi_critical_token_loss(m, h[0], pre[0], ids, ls, em, chunk=64)
    assert abs(inf_a["redi_mean"] - inf_b["redi_mean"]) < 1e-6
    assert np.allclose(np.array(dh_a.astype(mx.float32), np.float32),
                       np.array(dh_b.astype(mx.float32), np.float32), atol=1e-5, rtol=1e-5)

    # (c) OPDVR
    t_idx = np.tile(np.arange(4, dtype=np.int32), (n, 1))
    t_lp = np.full((n, 4), -2.0, dtype=np.float32)
    dh_a, dp_a, inf_a = S.opdvr_cross_loop_loss(m, h[0], pre[0], ids, ls, teacher_idx=t_idx, teacher_lp=t_lp, chunk=4)
    dh_b, dp_b, inf_b = S.opdvr_cross_loop_loss(m, h[0], pre[0], ids, ls, teacher_idx=t_idx, teacher_lp=t_lp, chunk=64)
    assert abs(inf_a["opdvr_mean"] - inf_b["opdvr_mean"]) < 1e-6
    assert np.allclose(np.array(dh_a.astype(mx.float32), np.float32),
                       np.array(dh_b.astype(mx.float32), np.float32), atol=1e-5, rtol=1e-5)

    # (d) RLTT+SAPO
    olp = np.full(n, -1.5, dtype=np.float32)
    dh_a, dp_a, inf_a = S.rltt_sapo_loss(m, h[0], pre[0], ids, ls, old_logp=olp, advantage=0.5, chunk=4)
    dh_b, dp_b, inf_b = S.rltt_sapo_loss(m, h[0], pre[0], ids, ls, old_logp=olp, advantage=0.5, chunk=64)
    assert abs(inf_a["rltt_sapo"] - inf_b["rltt_sapo"]) < 1e-6
    assert np.allclose(np.array(dh_a.astype(mx.float32), np.float32),
                       np.array(dh_b.astype(mx.float32), np.float32), atol=1e-5, rtol=1e-5)

    # WP4: QMMExpertBank EXL3_QMM_CONCAT_ROWS=1 vs 0 exactness on forward and backward across 3 rows of varied lengths
    rng = np.random.default_rng(123)
    n_exp, d_in, d_hid, k_top = 4, 64, 64, 2
    kw = qmm_moe.QMM_MODES["affine4"]
    w1_q = mx.quantize(mx.array(0.05 * rng.standard_normal((n_exp, d_hid, d_in)).astype(np.float16)), **kw)
    w3_q = mx.quantize(mx.array(0.05 * rng.standard_normal((n_exp, d_hid, d_in)).astype(np.float16)), **kw)
    w2_q = mx.quantize(mx.array(0.05 * rng.standard_normal((n_exp, d_in, d_hid)).astype(np.float16)), **kw)
    bank = qmm_moe.QMMExpertBank(w1_q, w3_q, w2_q, "affine4", pin_gpu=True, token_chunk=8)
    lens = [5, 9, 4]
    xs = [mx.array(0.2 * rng.standard_normal((L_i, d_in)).astype(np.float16)) for L_i in lens]
    idxs = [mx.array(rng.integers(0, n_exp, size=(L_i, k_top), dtype=np.int32)) for L_i in lens]
    ws = [mx.array(rng.uniform(0.1, 0.9, size=(L_i, k_top)).astype(np.float32)) for L_i in lens]
    cots = [mx.array(0.2 * rng.standard_normal((L_i, d_in)).astype(np.float32)) for L_i in lens]

    monkeypatch.setenv("EXL3_QMM_CONCAT_ROWS", "0")
    monkeypatch.setenv("EXL3_QMM_TOKEN_CHUNK", "64")
    y_ref = bank.forward(xs, idxs, ws, limit=7.0)
    dx_ref, dw_ref = bank.backward(xs, idxs, ws, cots, limit=7.0)

    monkeypatch.setenv("EXL3_QMM_CONCAT_ROWS", "1")
    monkeypatch.setenv("EXL3_QMM_TOKEN_CHUNK", "64")
    y_cat = bank.forward(xs, idxs, ws, limit=7.0)
    dx_cat, dw_cat = bank.backward(xs, idxs, ws, cots, limit=7.0)

    for a, b in zip(y_ref, y_cat):
        assert np.allclose(np.array(a, np.float32), np.array(b, np.float32), atol=1e-5, rtol=1e-5)
    for a, b in zip(dx_ref, dx_cat):
        assert np.allclose(np.array(a, np.float32), np.array(b, np.float32), atol=1e-5, rtol=1e-5)
    for a, b in zip(dw_ref, dw_cat):
        assert np.allclose(np.array(a, np.float32), np.array(b, np.float32), atol=1e-5, rtol=1e-5)

    # WP5: val_nll_all_arms (shared prefix + T=1 cache) matches uncached val_nll identically
    t1_cache = {}
    nll_fast, g0_fast, anc_fast = S.val_nll_all_arms(m, sup[:2], [1, 2, 3], scale=2.0, t1_cache=t1_cache)
    nll_ref = S.val_nll(m, sup[:2], [1, 2, 3], scale=2.0)
    g0_ref = S.val_nll(m, sup[:2], [2], scale=2.0, zero_gates=True)[2]
    anc_ref = S.val_nll(m, sup[:2], [2], scale=2.0, ablate=LP.anchor_only_loop)
    for t in (1, 2, 3):
        assert abs(nll_fast[t] - nll_ref[t]) < 1e-12
    assert abs(g0_fast - g0_ref) < 1e-12
    assert abs(anc_fast[2] - anc_ref[2]) < 1e-12
    # Second call hits T=1 cache cleanly
    assert len(t1_cache) == 1
    nll_fast2, _, _ = S.val_nll_all_arms(m, sup[:2], [1, 2], scale=2.0, t1_cache=t1_cache)
    assert nll_fast2[1] == nll_ref[1]

    # WP0: train_step populates prof dict cleanly
    tr = S.LoopSFT(
        m, sup, ret,
        S.SFTConfig(steps=2, rows_per_step=2, rows_per_pass=2, lam_kl=0.1, optimizer="lora_muon",
                    depth_curriculum="0:2=1.0", kl_window=8, kl_topk=16, seed=7),
        tmp_path / "wp0_prof", log=lambda r: None,
    )
    rec = tr.train_step()
    assert "prof" in rec and "t_head" in rec["prof"] and "t_rows_grads" in rec["prof"] and "t_optimizer" in rec["prof"]
    assert "t_backbone_fwd_bwd" in rec["prof"] and "t_opdvr_teacher" in rec["prof"]
    assert abs((rec["prof"]["t_backbone_fwd_bwd"] + rec["prof"]["t_head"]) - rec["prof"]["t_rows_grads"]) < 1e-3
    assert "qmm_host_calls" in rec["prof"]

    # EXL3_HEAD_ASYNC=0 vs 1 parity on teacher_topk, teacher_stats, and head_ce_kl
    pos_arr = np.arange(ls - 1, ls - 1 + n, dtype=np.int32)
    tgt_arr = np.asarray(ids[ls:], dtype=np.int32)
    monkeypatch.setenv("EXL3_HEAD_CHUNK", "4")
    monkeypatch.setenv("EXL3_HEAD_ASYNC", "0")
    tk0 = LP.teacher_topk(m, h[0], pre[0], pos_arr, k=8, extra_ids=(STOP,))
    ts0 = LP.teacher_stats(m, h[0], pre[0], pos_arr, k=8, extra_ids=(STOP,), target_ids=tgt_arr, want_entropy=True)
    dh_sync, _, inf_sync = LP.head_ce_kl(m, h[0], pre[0], ids, ls, ce_w=ce_w)
    monkeypatch.setenv("EXL3_HEAD_ASYNC", "1")
    tk1 = LP.teacher_topk(m, h[0], pre[0], pos_arr, k=8, extra_ids=(STOP,))
    ts1 = LP.teacher_stats(m, h[0], pre[0], pos_arr, k=8, extra_ids=(STOP,), target_ids=tgt_arr, want_entropy=True)
    dh_async, _, inf_async = LP.head_ce_kl(m, h[0], pre[0], ids, ls, ce_w=ce_w)
    assert np.array_equal(np.array(tk0[0]), np.array(tk1[0]))
    assert np.allclose(np.array(tk0[1], np.float32), np.array(tk1[1], np.float32), atol=1e-6)
    assert np.allclose(ts0[3], ts1[3], atol=1e-6) and np.allclose(ts0[4], ts1[4], atol=1e-6)
    assert abs(inf_sync["ce_sum"] - inf_async["ce_sum"]) < 1e-6
    assert np.allclose(np.array(dh_sync.astype(mx.float32), np.float32),
                       np.array(dh_async.astype(mx.float32), np.float32), atol=1e-6)

    # WP5 t1_cache key must differentiate loss_start and loss_mask
    r_alt = dict(sup[0])
    r_alt["loss_start"] = int(r_alt["loss_start"]) + 1
    cache_check = {}
    S.val_nll_all_arms(m, [sup[0]], [1, 2], scale=2.0, t1_cache=cache_check)
    S.val_nll_all_arms(m, [r_alt], [1, 2], scale=2.0, t1_cache=cache_check)
    assert len(cache_check) == 2

    # final_states_from_prefix exact parity against final_states (for loop_eval shared prefix)
    pfx = m.eval_prefix_group(sup[:2], scale=2.0)
    m.passes = 2
    hs_ref, pres_ref = m.final_states(sup[:2], {L: {} for L in m.layers}, 2.0)
    hs_pfx, pres_pfx = m.final_states_from_prefix(pfx, 2.0)
    for hr, hp in zip(hs_ref, hs_pfx):
        assert np.allclose(np.array(hr.astype(mx.float32), np.float32),
                           np.array(hp.astype(mx.float32), np.float32), atol=1e-6)

    # loop_speed_ab.py: NaN -> inf (never 0.0!), update-norm L2 catches drift, 3-variant fast default
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import loop_speed_ab as ab  # noqa: E402
    assert ab.FAST_DEFAULT_NAMES == ("off", "off_repeat", "combined")
    ref_d = {"w": np.array([1.0, 2.0], dtype=np.float32)}
    nan_d = {"w": np.array([1.0, float("nan")], dtype=np.float32)}
    assert not np.isfinite(ab.max_rel_l2(ref_d, nan_d))
    init_d = {"w": np.array([1.0, 2.0], dtype=np.float32)}
    step_ref = {"w": np.array([1.001, 2.0], dtype=np.float32)}
    step_bad = {"w": np.array([1.002, 2.0], dtype=np.float32)}
    assert ab.max_rel_update_l2(init_d, step_ref, step_bad) > 0.99
    assert ab.max_rel_update_l2(init_d, step_ref, step_ref) == 0.0
