"""The validation split and the gate budget: the pure-Python parts of the trainer that decide what is held out."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import loop_sft_train as M  # noqa: E402

from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as S  # noqa: E402


def _row(src_id, **kw):
    return {"kind": "sup", "src_id": src_id, **kw}


def test_split_val_holds_out_validation_prompts():
    sup = [_row("q1_redi", redi_only=True), _row("q1"), _row("q2"), _row("q2"), _row("q3"),
           _row("q3_redi", redi_only=True)]
    val, train, n = M.split_val(sup, 2)
    assert [r["src_id"] for r in val] == ["q1", "q2"]          # a REDI row is never a validation row
    assert [r["src_id"] for r in train] == ["q3", "q3_redi"]   # q1_redi and the second q2 sample are held out
    assert n == {"val": 2, "held_out_siblings": 2, "dropped_unscored": 0, "train": 2}
    assert val == [r for r in sup if not r.get("redi_only")][:2]  # the rule in pod_offline_omega_sweep.sh
    assert M.split_val(sup, 0)[1] == sup


def test_split_val_rl_stage_keeps_only_scored_rows_of_other_prompts():
    stage1 = [_row("q1"), _row("q2"), _row("q3"), _row("q4")]  # a Stage 1 rows file, passed first for its val rows
    rl = [_row("q1", id="q1_0", advantage=0.4), _row("q3", id="q3_0", advantage=-0.2),
          _row("q5", id="q5_0", advantage=0.3), _row("q1", id="q1_luffy", advantage=0.75, off_policy=True),
          _row("q6", id="q6_0", reward=1.0)]
    val, train, n = M.split_val(stage1 + rl, 2, "rltt_sapo")
    assert [r["src_id"] for r in val] == ["q1", "q2"]
    assert [r["id"] for r in train] == ["q3_0", "q5_0", "q6_0"]
    assert n == {"val": 2, "held_out_siblings": 2, "dropped_unscored": 2, "train": 3}
    assert len(M.split_val(stage1 + rl, 2, "sft")[1]) == 5     # an SFT stage keeps unscored rows


def test_gate_budget_follows_the_phase_a_multiplier():
    for pa_steps, pa_mult in ((30, 15.0), (30, 0.0), (0, 15.0)):
        cfg = S.SFTConfig(steps=150, lr=3e-4, gate_lr_mult=10.0, phase_a_steps=pa_steps, phase_a_gate_lr_mult=pa_mult)
        applied = 0.0
        for s in range(60):
            lr_of, _ = S.lr_groups(cfg, LP.cosine_lr(s, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio), step=s)
            applied += lr_of("loop.entry.0.gs")
        assert abs(S.gate_budget(cfg, 60) - applied) < 1e-12
