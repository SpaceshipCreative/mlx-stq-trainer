#!/usr/bin/env python3
"""Convert Stage-0 `mine_spark_dataset.py` JSONL files into `rows.jsonl` + `rows.npz` + `keys.txt`
for `produce_mxfp4_boundary20.py` and `tools/loop_sft_train.py`.

Handles:
  - Passing traces (`<think>...</think>answer`) -> `kind="sup"` rows (preserving thinking)
  - Failing traces with Gemini-4-Neon `redi_error_span` -> `kind="sup", redi_only=True` rows
    with exact token-level `error_mask` aligned to the pinpointed character span
  - Hermes tool-replay rows -> full multi-turn `dsv41_turns` rows
  - Retention (`ret`) rows -> `kind="ret"` direct-mode KL anchors
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import THINK_END, Encoder  # noqa: E402


def split_think(text: str) -> tuple[str | None, str]:
    text = str(text or "")
    if THINK_END not in text:
        return None, text.strip()
    r, a = text.split(THINK_END, 1)
    return r.replace("<think>", "", 1).strip(), a.strip()


def _char_span_to_token_mask(
    tok,
    completion: str,
    ids: list[int],
    loss_start: int,
    char_start: int,
    char_end: int,
) -> list[int]:
    """Map character offsets in `completion` to a binary error_mask over target tokens `ids[loss_start:]`."""
    n = len(ids) - loss_start
    if n <= 0:
        return []
    # Reconstruct approximate character offset for each target token via incremental decode
    mask = [0] * n
    cs = max(0, int(char_start))
    ce = max(cs + 1, int(char_end))
    # Map completion text proportionally if exact offset search fails
    c_len = max(1, len(completion))
    # Try exact token-piece alignment first
    pieces = [tok.decode([tid], skip_special_tokens=False) for tid in ids[loss_start:]]
    joined = "".join(pieces)
    excerpt = completion[cs:ce]
    pos_start = joined.find(excerpt) if excerpt and len(excerpt) >= 4 else -1
    if pos_start >= 0:
        pos_end = pos_start + len(excerpt)
    else:
        pos_start = int(round((cs / c_len) * len(joined)))
        pos_end = max(pos_start + 1, int(round((ce / c_len) * len(joined))))
    cur = 0
    for i, piece in enumerate(pieces):
        nxt = cur + len(piece)
        if nxt > pos_start and cur < pos_end:
            mask[i] = 1
        cur = nxt
    if not any(mask):
        # Fallback: mark a tight window around the proportional start
        center = min(n - 1, max(0, int(round((cs / c_len) * n))))
        for j in range(max(0, center - 4), min(n, center + 12)):
            mask[j] = 1
    return mask


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert mined Stage-0 JSONL files into loop_sft_train rows.")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--mined", type=Path, action="append", required=True, help="Mined JSONL file(s)")
    ap.add_argument("--ret", type=Path, action="append", default=[], help="Optional retention JSONL file(s)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--redi-ratio", type=float, default=0.25,
                    help="Fraction of kept passing rows that also emit a paired REDI failing-trace row")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    enc = Encoder(str(args.tokenizer))
    tenc = DT.TurnEncoder(enc)
    rng = random.Random(args.seed)

    rows: list[dict] = []
    stats = {"sup_pass": 0, "sup_redi": 0, "sup_hermes": 0, "ret": 0, "dropped_long": 0, "dropped_long_think": 0,
             "dropped_err": 0}

    for path in args.mined:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = str(rec.get("question_id", ""))
            mode = str(rec.get("mode", rec.get("source", "coding")))

            # 1. Hermes multi-turn tool replay
            if mode == "hermes_tool_replay" and isinstance(rec.get("messages"), list):
                msgs = list(rec["messages"])
                comp = str(rec.get("completion") or "")
                reasoning, content = split_think(comp)
                asst = {"role": "assistant", "content": content}
                if reasoning:
                    asst["reasoning_content"] = reasoning
                msgs.append(asst)
                try:
                    crow = DT.conversation_row(
                        tenc, msgs, rec.get("tools"), thinking=bool(reasoning),
                        effort=rec.get("effort") if reasoning else None, max_tokens=args.max_tokens,
                    )
                except DT.Reject:
                    stats["dropped_long"] += 1
                    continue
                rows.append({"kind": "sup", "source": "hermes_tool", "src_id": qid, **crow})
                stats["sup_hermes"] += 1
                continue

            # 2. Single-turn passing row
            prompt = str(rec.get("prompt") or "")
            comp = str(rec.get("completion") or "")
            if not prompt or not comp:
                stats["dropped_err"] += 1
                continue
            reasoning, answer = split_think(comp)
            ids, ls, info = enc.row(prompt, answer, reasoning=reasoning)
            if len(ids) - 1 > args.max_tokens or len(ids) - ls < 2:
                # A thinking trace over the cap is dropped and counted, never rebuilt as an answer with no reasoning.
                stats["dropped_long_think" if reasoning is not None else "dropped_long"] += 1
                continue
            rows.append({
                "kind": "sup",
                "source": mode,
                "src_id": qid,
                "p_pass_t1": float(rec.get("p_pass_t1", 0.5)),
                "input_ids": ids,
                "loss_start": ls,
                **info,
            })
            stats["sup_pass"] += 1

            # 3. Optional paired REDI failing trace row with Gemini-4-Neon pinpointed error_mask
            fail_comp = rec.get("failing_completion")
            err_span = rec.get("redi_error_span")
            if (
                fail_comp
                and isinstance(err_span, dict)
                and rng.random() < float(args.redi_ratio)
            ):
                f_reas, f_ans = split_think(str(fail_comp))
                f_ids, f_ls, f_info = enc.row(prompt, f_ans, reasoning=f_reas)
                if len(f_ids) - 1 <= args.max_tokens and len(f_ids) - f_ls >= 4:
                    emask = _char_span_to_token_mask(
                        enc.tok,
                        str(fail_comp),
                        f_ids,
                        f_ls,
                        int(err_span.get("char_start", 0)),
                        int(err_span.get("char_end", len(str(fail_comp)))),
                    )
                    rows.append({
                        "kind": "sup",
                        "redi_only": True,
                        "source": f"{mode}_redi",
                        "src_id": f"{qid}_redi",
                        "input_ids": f_ids,
                        "loss_start": f_ls,
                        "error_mask": emask,
                        **f_info,
                    })
                    stats["sup_redi"] += 1

    # 4. Retention (KL-only / HaltProbe easy) anchors
    for path in args.ret:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt = str(rec.get("prompt") or "")
            comp = str(rec.get("completion") or rec.get("answer") or "")
            if not prompt or not comp:
                continue
            _, answer = split_think(comp)
            ids, ls, info = enc.row(prompt, answer, reasoning=None)
            if len(ids) - 1 > args.max_tokens or len(ids) - ls < 2:
                stats["dropped_long"] += 1
                continue
            rows.append({
                "kind": "ret",
                "source": "ret",
                "src_id": str(rec.get("question_id", "")),
                "input_ids": ids,
                "loss_start": ls,
                **info,
            })
            stats["ret"] += 1

    rng.shuffle(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    npz, seen = {}, {}
    for i, r in enumerate(rows):
        r["id"] = f"r6_{i:06d}"
        hx = np.asarray(r["input_ids"][:-1], "<i8").tobytes().hex()
        r["key"] = seen.setdefault(hx, r["id"])
        if r["key"] == r["id"]:
            npz[f"row_{r['id']}"] = np.asarray(r["input_ids"][:-1], np.int64)

    with (args.out / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    np.savez(args.out / "rows.npz", **npz)
    (args.out / "keys.txt").write_text("\n".join(k[4:] for k in npz) + "\n", encoding="utf-8")

    lens = np.array([len(r["input_ids"]) - 1 for r in rows]) if rows else np.array([0])
    summary = {
        **stats,
        "total_rows": len(rows),
        "unique_entries": len(npz),
        "tokens_total": int(lens.sum()),
        "tokens_median": int(np.median(lens)),
        "tokens_max": int(lens.max()),
        "est_b20_gb": round(float(lens.sum()) * DT.ENTRY_BYTES_PER_TOKEN / 1e9, 2),
        "rows_sha256": hashlib.sha256((args.out / "rows.jsonl").read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
