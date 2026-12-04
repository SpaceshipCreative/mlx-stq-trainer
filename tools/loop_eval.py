#!/usr/bin/env python3
"""Score arms on the teacher-forced reasoning-read set (tools/loop_eval_build.py) from cached boundary-20 entries:
no generation, the same frozen layer 20 + layers 21-39 chain as the trainer (exl3_mlx.loop.LoopModel; a non-loop arm
runs it at one pass = the plain B20 chain bit for bit).

Arms (repeat --arm NAME=SPEC):
  base                    no adapter
  adapter:<dir>           an exported adapter (ckpt/step-N or its adapter/ dir), one pass       (B20 control)
  loop:<ckpt dir>[@T]     adapter + ckpt/step-N/loop at depth T (default: the trained passes)   (B20 + loop)
                          @1 = the loop arm's adapter without the extra pass (ablation)
  loop0:<ckpt dir>[@T]    the same checkpoint with every entry gate at 0 (LP.zero_loop): at T >= 2 the trained
                          core + coda LoRA without the looped state. loop vs loop0 at the same T is the loop's own
                          contribution, paired on the same items and the same adapters (the low-variance read).
  loopanc:<ckpt dir>[@T]  the checkpoint with the looped state cut out but the entry's anchor adapter kept
                          (LP.anchor_only_loop: gs = 0, the mixer's state half = 0). loop0 also drops that adapter, so
                          loop vs loop0 credits the loop with adapter capacity; loop vs loopanc is the looped state's own
                          contribution (review 2026-11-28)
  loopcd:<ckpt dir>@T:<omega>[:first|prev]
                          the loop arm at depth T (>= 2) with eval-only LoopCD-Hidden (LP.loop_cd) before the coda,
                          reference pass first or prev (default); omega 0 is the loop arm bit for bit
Per item: choice -> correct (gold letter has the highest log-prob of A-D), margin; greedy -> exact (every gold token
and the EOS is the argmax), answer_exact (the answer tokens only), nll; nll -> mean NLL; stop -> mean log P(stop_id)
over a reasoning prefix that does NOT stop there (higher = more early-</think> risk), plus the prefix NLL;
nll_mask (held-out agent trajectories) -> mean NLL over the loss_mask (assistant) tokens, and per segment group
(dsv41_turns.GROUPS: reasoning, toolcall, content, all) with token counts; summaries and paired stats per group. Paired
comparisons of every arm against base and against --control: wins / losses with an exact two-sided sign test, mean NLL
(and stop log-prob) delta with a paired sign-flip p (10k permutations, seeded).
Results are cached per arm with a provenance sidecar (arm spec, checkpoint sha256, depth, LoopCD omega/ref, items sha256,
and a digest of the items' entries: each entry directory's name and its entry.json sha256) and reused only on an exact
match (review 2026-11-27: a rerun into the same --out used to return the previous checkpoint's numbers; CPU- and
GPU-produced entries of the same rows are other inputs). summary.json records the entries' producer mix.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-eval -- python tools/loop_eval.py --pack <view> \
      --entries <eval entries root> --items evalset/items.jsonl --out runs/loop-eval \
      --arm base=base --arm b20=adapter:runs/b20-main/ckpt/step-000112 \
      --arm loop=loop:runs/b20-loop/ckpt/step-000112 --arm loop_T1=loop:runs/b20-loop/ckpt/step-000112@1 \
      --arm loop_T3=loop:runs/b20-loop/ckpt/step-000112@3 --control b20
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
from exl3_mlx import block  # noqa: E402
from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.hc import final_collapse  # noqa: E402

LAYERS = range(21, 40)
TARGET_SITE = {v: k for k, v in T.TARGET_OF.items()}


# ---------------------------------------------------------------------------------------------------------------- arms
LOOP_KINDS = ("loop", "loop0", "loopanc", "loopcd", "loopctl")


def parse_arm(text):
    name, _, spec = text.partition("=")
    if not name or not spec:
        raise SystemExit(f"--arm {text!r}: NAME=SPEC")
    kind, _, rest = spec.partition(":")
    if kind == "base":
        return {"name": name, "kind": "base"}
    usage = (f"--arm {text!r}: base | adapter:<dir> | loop:<ckpt dir>[@T] | loop0:<ckpt dir>[@T] | "
             "loopanc:<ckpt dir>[@T] | loopctl:<ckpt dir> | loopcd:<ckpt dir>@T:<omega>[:first|prev]")
    if kind not in ("adapter",) + LOOP_KINDS or not rest:
        raise SystemExit(usage)
    path, _, depth = rest.partition("@")
    if kind != "loopcd":
        return {"name": name, "kind": kind, "path": path, "T": int(depth) if depth else None}
    parts = depth.split(":")
    try:
        t, omega, ref = int(parts[0]), float(parts[1]), (parts[2] if len(parts) > 2 else "prev")
    except (ValueError, IndexError):
        raise SystemExit(usage) from None
    if len(parts) > 3 or t < 2 or not math.isfinite(omega) or omega < 0 or ref not in ("first", "prev"):
        raise SystemExit(f"{usage} (T >= 2, omega >= 0)")
    return {"name": name, "kind": kind, "path": path, "T": t, "omega": omega, "ref": ref}


def adapter_dir(path):
    p = Path(path)
    return p / "adapter" if (p / "adapter" / "adapter_config.json").exists() else p


def load_adapter(path, layers):
    """(lora {L: {site: (a, b)}} with {} for unadapted layers, scale, config) from an exported adapter dir."""
    d = adapter_dir(path)
    cfg = json.loads((d / "adapter_config.json").read_text())
    if T.file_sha256(d / "adapter.safetensors") != cfg["adapter_sha256"]:
        raise SystemExit(f"{d}: adapter.safetensors sha256 mismatch")
    tensors = T.load_tensors(d / "adapter.safetensors")
    targets = cfg.get("targets", ["wq_a", "wo_b"])
    sites = tuple(s for s in block.SITES if T.TARGET_OF[s] in targets)
    alayers = [int(L) for L in cfg["adapter_layers"]]
    if not set(alayers) <= set(layers):
        raise SystemExit(f"{d}: adapter layers {alayers} outside the model's {list(layers)}")
    lora = T.tensors_to_lora(tensors, alayers, sites)
    if set(T.lora_to_tensors(lora)) != set(tensors):
        raise SystemExit(f"{d}: tensors do not match layers {alayers} x sites {sites} (+ comp_wkv)")
    for L in layers:
        lora.setdefault(L, {})
    return lora, float(cfg["alpha"]) / float(cfg["rank"]), cfg


def base_lora(layers):
    return {L: {} for L in layers}


# ---------------------------------------------------------------------------------------------------------------- scoring
def head_scores(model, h, pre, item, chunk=32):
    """Per supervised position: target log-prob, argmax id; for a choice item the candidates' log-probs at the first."""
    ids = item["input_ids"]
    s = len(ids) - 1
    ls = int(item["loss_start"])
    hidden = final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])[ls - 1:s]
    targets = np.asarray(ids[ls:], np.int64)
    lp, am, cand, stp = [], [], None, []
    for c0 in range(0, hidden.shape[0], chunk):
        x = hidden[c0:c0 + chunk]
        logits = (x.astype(mx.bfloat16) @ model.head.T).astype(mx.float32)  # suffix._chunk_logits arithmetic
        lse = mx.logsumexp(logits, axis=-1)
        t = mx.array(targets[c0:c0 + chunk].astype(np.int32))
        tl = mx.take_along_axis(logits, t[:, None], axis=-1)[:, 0] - lse
        a = mx.argmax(logits, axis=-1)
        if c0 == 0 and item["kind"] == "choice":
            cand = np.array(logits[0, mx.array(item["candidates"])] - lse[0], np.float64)
        if item["kind"] == "stop":
            sl = logits[:, int(item["stop_id"])] - lse
            mx.eval(sl)
            stp.append(np.array(sl, np.float64))
        mx.eval(tl, a)
        lp.append(np.array(tl, np.float64))
        am.append(np.array(a, np.int64))
    lp, am = np.concatenate(lp), np.concatenate(am)
    out = {"id": item["id"], "task": item["task"], "kind": item["kind"], "nll": float(-lp.mean()),
           "n_tokens": int(lp.size)}
    if item["kind"] == "choice":
        g = int(item["gold"])
        out.update(correct=bool(int(np.argmax(cand)) == g), pred=int(np.argmax(cand)),
                   margin=float(cand[g] - np.max(np.delete(cand, g))), cand_logp=cand.tolist())
    elif item["kind"] == "greedy":
        hit = am == targets
        na = int(item.get("answer_tokens", len(targets) - 1))
        out.update(exact=bool(hit.all()), answer_exact=bool(hit[:na].all()), first_token_hit=bool(hit[0]))
    elif item["kind"] == "stop":
        sl = np.concatenate(stp)
        out.update(stop_logp=float(sl.mean()), stop_logp_max=float(sl.max()), stop_logp_last=float(sl[-1]),
                   stop_argmax=int(np.sum(am == int(item["stop_id"]))))
    elif item["kind"] == "nll_mask":
        out.update(mask_scores(item, -lp, am == targets))
    return out


def mask_scores(item, nll, hit):
    """A masked item's NLL over its supervised tokens, and per segment group: NLL (None where the group has no
    token), token count, NLL sum (for token-weighted pooling) and argmax accuracy."""
    ls = int(item["loss_start"])
    m = np.asarray(item["loss_mask"][ls:], bool)
    labels = np.asarray(DT.labels_of(item["segments"], len(item["input_ids"]))[ls:])
    out = {"nll": float(nll[m].mean()), "n_tokens": int(m.sum()), "nll_by_group": {}, "tokens_by_group": {},
           "nll_sum_by_group": {}, "acc_by_group": {}}
    for g, labs in DT.GROUPS.items():
        sel = m & np.isin(labels, labs)
        k = int(sel.sum())
        out["tokens_by_group"][g] = k
        out["nll_sum_by_group"][g] = float(nll[sel].sum())
        out["nll_by_group"][g] = float(nll[sel].mean()) if k else None
        out["acc_by_group"][g] = float(hit[sel].mean()) if k else None
    return out


def entries_identity(rows):
    """(digest, producer mix) of the rows' entries: sha256 over each entry directory's name and its entry.json "sha256"
    (the state file's), in row order; {producer: count} from entry.json "producer"."""
    h, mix = hashlib.sha256(), {}
    for r in rows:
        e = json.loads((Path(r["entry"]) / "entry.json").read_text())
        h.update(f"{Path(r['entry']).name}\t{e.get('sha256')}\n".encode())
        mix[str(e.get("producer"))] = mix.get(str(e.get("producer")), 0) + 1
    return h.hexdigest(), dict(sorted(mix.items()))


def arm_identity(arm, items_sha256, entries_sha256=None):
    """What an arm's cached results must match to be reused: the arm spec (LoopCD's omega and ref included), the
    scored checkpoint's sha256, the items and their entries. Changing a path, a depth, loop vs loop0, the LoopCD
    weight, the checkpoint's contents, the item set or the entries (e.g. GPU- instead of CPU-produced) recomputes."""
    keys = ("kind", "path", "T") + (("omega", "ref") if arm["kind"] == "loopcd" else ())
    ident = {"arm": {k: arm.get(k) for k in keys}, "items_sha256": items_sha256, "entries_sha256": entries_sha256}
    if arm["kind"] in LOOP_KINDS:
        ident["loop_sha256"] = json.loads((Path(arm["path"]) / "loop" / "loop_config.json").read_text())["loop_sha256"]
    if arm["kind"] != "base" and (adapter_dir(arm["path"]) / "adapter_config.json").exists():
        ident["adapter_sha256"] = json.loads((adapter_dir(arm["path"]) / "adapter_config.json").read_text())[
            "adapter_sha256"]
    return ident


def batches(rows, batch, batch_tokens=0):
    """Index ranges of the layer-major forwards: `batch` rows each, or (batch_tokens > 0) consecutive rows while their
    tokens sum to at most batch_tokens (a longer row alone). Every forward pays the per-pass expert decode once and
    rows go through a layer one by one either way, so the scores do not depend on the grouping."""
    if batch_tokens <= 0:
        return [(b0, min(b0 + batch, len(rows))) for b0 in range(0, len(rows), batch)]
    out, b0, n = [], 0, 0
    for i, r in enumerate(rows):
        t = len(r["input_ids"]) - 1
        if i > b0 and n + t > batch_tokens:
            out.append((b0, i))
            b0, n = i, 0
        n += t
    return out + ([(b0, len(rows))] if b0 < len(rows) else [])


def apply_fast(model, cache_gb):
    """The B20_FASTPATH combined flag set (tools/rt_fastpath_check.py COMBINED, byte-identical to OFF on the M5): the
    frozen spec layer runs over the whole sub-batch (one expert decode per sub-batch, not per row), expert reads are
    prefetched, decodes stay lazy (no sync per expert), experts are widened to fp32 once, kernels compiled, and decoded
    experts kept in an LRU cache of cache_gb. Off Apple GPUs this is what keeps the GPU busy: the per-row path syncs once
    per expert per row."""
    flags = block.set_fast(prefetch=4, lazy_decode=True, expert_f32=True, expert_cache_gb=float(cache_gb), compile=True)
    model.fast_spec_batch = True
    return dict(flags, spec_batch=True)


def cached_results(f, fm, ident, n):
    """The arm's cached results when its sidecar is `ident` and they cover all n items, else None."""
    if not (f.exists() and fm.exists()) or json.loads(fm.read_text()) != ident:
        return None
    res = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return res if len(res) == n else None


def _prepare_stem_arm(model, arm):
    """Prepare a stem-mode / base arm descriptor for shared-prefix evaluation, or return None if not eligible."""
    if arm["kind"] == "base":
        return {"arm": arm, "scale": 0.0, "passes": 1, "spec": model.spec, "loop": None,
                "control_t1": False, "omega": 0.0, "ref": "prev"}
    if arm["kind"] not in LOOP_KINDS:
        return None
    if (adapter_dir(arm["path"]) / "adapter_config.json").exists():
        return None
    spec, loop = LP.load_loop(Path(arm["path"]) / "loop", block.SITES)
    if spec.core != model.spec.core or spec.lora_mode != "stem":
        return None
    lcfg = json.loads((Path(arm["path"]) / "loop" / "loop_config.json").read_text())
    if bool(lcfg.get("training", {}).get("cfg", {}).get("control", False)):
        return None
    scale = float(lcfg.get("training", {}).get("cfg", {}).get("scale", 2.0))
    control_t1 = arm["kind"] == "loopctl"
    if arm["kind"] in ("loop0", "loopanc"):
        loop = (LP.zero_loop if arm["kind"] == "loop0" else LP.anchor_only_loop)(loop)
    passes = 1 if control_t1 else int(arm["T"] or spec.passes)
    if arm["kind"] == "loopcd" and passes < 2:
        raise SystemExit(f"arm {arm['name']}: LoopCD needs a loop at T >= 2 (a --control checkpoint runs T = 1)")
    return {"arm": arm, "scale": scale, "passes": passes, "spec": spec, "loop": loop,
            "control_t1": control_t1, "omega": float(arm.get("omega", 0.0)), "ref": arm.get("ref", "prev")}


def run_arms_shared_prefix(model, pending_arms, items, rows, batch, log, batch_tokens=0):
    """Evaluate multiple stem-mode / base arms batch-outer, arms-inner sharing the exact adapter-free prefix
    (anchor + pass-0 core s0). Returns {arm_name: results} or None if any arm is not eligible."""
    descs = [_prepare_stem_arm(model, arm) for arm in pending_arms]
    if any(d is None for d in descs):
        return None
    out_by = {d["arm"]["name"]: [] for d in descs}
    keep_spec, keep_loop, keep_passes = model.spec, model.loop, model.passes
    keep_ctl, keep_omega, keep_ref = model.control, model.loop_cd_omega, model.loop_cd_ref
    t0 = time.perf_counter()
    try:
        for k, (b0, b1) in enumerate(batches(rows, batch, batch_tokens)):
            chunk_items, chunk_rows = items[b0:b1], rows[b0:b1]
            model.spec = keep_spec
            model.control = False
            pfx = model.eval_prefix_group(chunk_rows, 0.0)
            for d in descs:
                model.spec = d["spec"]
                model.control = d["control_t1"]
                model.loop_cd_omega, model.loop_cd_ref = d["omega"], d["ref"]
                if d["loop"] is not None:
                    model.set_loop(d["loop"])
                model.passes = d["passes"]
                hs, pres = model.final_states_from_prefix(pfx, d["scale"], control_t1=d["control_t1"])
                name = d["arm"]["name"]
                for it, h, p in zip(chunk_items, hs, pres):
                    out_by[name].append(head_scores(model, h, p, it))
            del pfx
            if k % 5 == 0:
                log({"shared_prefix_arms": len(descs), "done": b1, "of": len(items),
                     "s": round(time.perf_counter() - t0, 1)})
    finally:
        model.spec = keep_spec
        model.control = keep_ctl
        model.loop_cd_omega, model.loop_cd_ref = keep_omega, keep_ref
        if keep_loop is not None:
            model.set_loop(keep_loop)
        model.passes = keep_passes
    return out_by


def run_arm(model, arm, items, rows, batch, log, batch_tokens=0):
    model.control = False
    model.loop_cd_omega, model.loop_cd_ref = float(arm.get("omega", 0.0)), arm.get("ref", "prev")
    if arm["kind"] == "base":
        lora, scale = base_lora(model.layers), 0.0
        model.passes = 1
    else:
        has_adapter = (adapter_dir(arm["path"]) / "adapter_config.json").exists()
        if arm["kind"] == "adapter" or has_adapter:
            lora, scale, _ = load_adapter(arm["path"], model.layers)
        else:  # a stem (looped-Qwen layout) checkpoint: no B20 adapter, its LoRA lives in loop/
            lora = base_lora(model.layers)
            lcfg = json.loads((Path(arm["path"]) / "loop" / "loop_config.json").read_text())
            scale = float(lcfg.get("training", {}).get("cfg", {}).get("scale", 2.0))
        model.passes = 1
        if arm["kind"] in LOOP_KINDS:
            spec, loop = LP.load_loop(Path(arm["path"]) / "loop", block.SITES)
            if spec.core != model.spec.core:
                raise SystemExit(f"arm {arm['name']}: core {spec.core} != the model's {model.spec.core}")
            model.spec = spec
            model.set_loop(loop)
            lcfg = json.loads((Path(arm["path"]) / "loop" / "loop_config.json").read_text())
            model.control = bool(lcfg.get("training", {}).get("cfg", {}).get("control", False)) or (
                arm["kind"] == "loopctl"
            )
            if arm["kind"] in ("loop0", "loopanc"):
                if model.control:
                    raise SystemExit(f"arm {arm['name']}: {arm['kind']} of a --control checkpoint is meaningless "
                                     "(no entries)")
                model.set_loop((LP.zero_loop if arm["kind"] == "loop0" else LP.anchor_only_loop)(loop))
            model.passes = 1 if model.control else int(arm["T"] or spec.passes)
            if arm["kind"] == "loopcd" and model.passes < 2:
                raise SystemExit(f"arm {arm['name']}: LoopCD needs a loop at T >= 2 (a --control checkpoint runs T = 1)")
    out, t0 = [], time.perf_counter()
    for k, (b0, b1) in enumerate(batches(rows, batch, batch_tokens)):
        chunk_items, chunk_rows = items[b0:b1], rows[b0:b1]
        hs, pres = model.final_states(chunk_rows, lora, scale)
        for it, h, p in zip(chunk_items, hs, pres):
            out.append(head_scores(model, h, p, it))
        if k % 5 == 0:
            log({"arm": arm["name"], "done": len(out), "of": len(items), "s": round(time.perf_counter() - t0, 1)})
    return out


# ---------------------------------------------------------------------------------------------------------------- stats
def sign_test_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def signflip_p(d, n_perm=10000, seed=0):
    d = np.asarray(d, np.float64)
    if d.size == 0 or not np.any(d):
        return 1.0
    obs = abs(d.mean())
    g = np.random.default_rng(seed)
    s = g.choice((-1.0, 1.0), size=(n_perm, d.size))
    return float((np.abs((s * d).mean(axis=1)) >= obs - 1e-15).mean())


def summarize(results, arms, control):
    # paired by item position: every arm's results are in item order and cover every item (run_arm / cached_results);
    # item ids need not be unique (the pilot's val reuses row ids across sources), so keying by id would drop rows
    n = {len(results[a]) for a in arms}
    if len(n) > 1:
        raise ValueError(f"arms cover different item counts {sorted(n)}; results must be in item order, one per item")
    by = {a: dict(enumerate(results[a])) for a in arms}
    tasks = sorted({r["task"] for a in arms for r in results[a]})
    summ = {"arms": {}, "paired": {}}
    for a in arms:
        s = {}
        for t in tasks:
            rs = [r for r in results[a] if r["task"] == t]
            d = {"n": len(rs), "nll": float(np.mean([r["nll"] for r in rs]))}
            if rs and rs[0]["kind"] == "choice":
                d["acc"] = float(np.mean([r["correct"] for r in rs]))
            if rs and rs[0]["kind"] == "stop":
                d["stop_logp"] = float(np.mean([r["stop_logp"] for r in rs]))
            if rs and rs[0]["kind"] == "greedy":
                d["exact"] = float(np.mean([r["exact"] for r in rs]))
                d["answer_exact"] = float(np.mean([r["answer_exact"] for r in rs]))
            if rs and rs[0]["kind"] == "nll_mask":
                d["groups"] = {}
                for g in DT.GROUPS:
                    gs = [r for r in rs if r["tokens_by_group"][g]]
                    tok = sum(r["tokens_by_group"][g] for r in gs)
                    d["groups"][g] = {"n": len(gs), "tokens": tok,
                                      "nll": float(np.mean([r["nll_by_group"][g] for r in gs])) if gs else None,
                                      "nll_tok": sum(r["nll_sum_by_group"][g] for r in gs) / tok if tok else None}
            s[t] = d
        summ["arms"][a] = s
    refs = [x for x in ("base", control) if x in arms]
    for ref in refs:
        for a in arms:
            if a == ref:
                continue
            key = f"{a}_vs_{ref}"
            summ["paired"][key] = {}
            for t in tasks:
                ids = [i for i, r in by[ref].items() if r["task"] == t and i in by[a]]
                rec = {"n": len(ids)}
                kind = by[ref][ids[0]]["kind"] if ids else None
                field = {"choice": "correct", "greedy": "exact"}.get(kind)
                if field:
                    w = sum(1 for i in ids if by[a][i][field] and not by[ref][i][field])
                    l_ = sum(1 for i in ids if by[ref][i][field] and not by[a][i][field])
                    rec.update(metric=field, wins=w, losses=l_, p_sign=sign_test_p(w, l_))
                dn = [by[a][i]["nll"] - by[ref][i]["nll"] for i in ids]
                rec.update(nll_delta=float(np.mean(dn)) if dn else 0.0, nll_improved=int(sum(x < 0 for x in dn)),
                           p_nll=signflip_p(dn))
                if kind == "stop":
                    ds = [by[a][i]["stop_logp"] - by[ref][i]["stop_logp"] for i in ids]
                    rec.update(stop_logp_delta=float(np.mean(ds)), p_stop=signflip_p(ds))
                if kind == "nll_mask":
                    rec["groups"] = {}
                    for g in DT.GROUPS:
                        gi = [i for i in ids if by[ref][i]["tokens_by_group"][g] and by[a][i]["tokens_by_group"][g]]
                        dg = [by[a][i]["nll_by_group"][g] - by[ref][i]["nll_by_group"][g] for i in gi]
                        rec["groups"][g] = {"n": len(gi), "nll_delta": float(np.mean(dg)) if dg else 0.0,
                                            "nll_improved": int(sum(x < 0 for x in dg)), "p_nll": signflip_p(dg)}
                summ["paired"][key][t] = rec
    return summ


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entries", required=True, help="root(s) of the eval items' boundary-20 entries")
    ap.add_argument("--items", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--control", default=None, help="arm name the others are also paired against (e.g. b20)")
    ap.add_argument("--batch", type=int, default=2, help="rows per layer-major forward")
    ap.add_argument("--batch-tokens", type=int, default=0,
                    help="> 0: forwards by token budget instead of --batch rows (each forward has a large fixed cost)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fast", action="store_true",
                    help="the B20_FASTPATH combined fast paths (byte-identical to OFF on the M5; tools/rt_fastpath_check.py):"
                         " expert prefetch, lazy decode, fp32 experts, compile, the spec layer over a whole sub-batch and"
                         " a decoded-expert cache of --fast-cache-gb. Default OFF (the Mac evals are unchanged)")
    ap.add_argument("--fast-cache-gb", type=float, default=24.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda rec: print(json.dumps(rec), flush=True)  # noqa: E731
    arms = [parse_arm(x) for x in a.arm]
    names = [x["name"] for x in arms]
    if len(set(names)) != len(names):
        raise SystemExit("arm names must be unique")
    items = [json.loads(line) for line in Path(a.items).read_text().splitlines() if line.strip()]
    if a.limit:
        items = items[:a.limit]
    idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    missing = [it["id"] for it in items if T.tokens_hex(it["input_ids"][:-1]) not in idx]
    if missing:
        raise SystemExit(f"{len(missing)} items have no cached entry (first {missing[:5]}); run the producer first")
    rows = [{"entry": idx[T.tokens_hex(it["input_ids"][:-1])], "input_ids": it["input_ids"],
             "loss_start": it["loss_start"], "i": k} for k, it in enumerate(items)]
    entries_sha, producers = entries_identity(rows)
    first_loop = next((x for x in arms if x["kind"] in LOOP_KINDS), None)
    spec = LP.load_loop(Path(first_loop["path"]) / "loop", block.SITES)[0] if first_loop else LP.LoopSpec(28, 36)
    t0 = time.perf_counter()
    model = LP.LoopModel(a.pack, spec, layers=LAYERS, boundary=20, frozen_spec_layers=(20,))
    fast = apply_fast(model, a.fast_cache_gb) if a.fast else None
    log({"event": "loaded", "s": round(time.perf_counter() - t0, 1), "items": len(items), "arms": names,
         "entries_sha256": entries_sha, "producers": producers, "fast": fast})
    results = {}
    items_sha = T.file_sha256(a.items)
    pending = []
    for arm in arms:
        f = out / f"results-{arm['name']}.jsonl"
        fm = out / f"results-{arm['name']}.meta.json"
        ident = arm_identity(arm, items_sha, entries_sha)
        ident["limit"] = a.limit
        cached = cached_results(f, fm, ident, len(items))  # resumable per arm, same provenance
        if cached is not None:
            results[arm["name"]] = cached
            log({"arm": arm["name"], "reused": str(f)})
            continue
        if f.exists():
            log({"arm": arm["name"], "stale": str(f), "recomputing": "provenance differs or missing"})
        pending.append((arm, f, fm, ident))
    shared_res = None
    if len(pending) >= 2 and getattr(model, "stem", False):
        t_sh = time.perf_counter()
        shared_res = run_arms_shared_prefix(
            model, [x[0] for x in pending], items, rows, a.batch, log, a.batch_tokens
        )
        if shared_res is not None:
            for arm, f, fm, ident in pending:
                res = shared_res[arm["name"]]
                fm.unlink(missing_ok=True)
                f.write_text("".join(json.dumps(r) + "\n" for r in res))
                fm.write_text(json.dumps(ident) + "\n")
                results[arm["name"]] = res
            log({"shared_prefix_done": len(pending), "s": round(time.perf_counter() - t_sh, 1),
                 "peak_gib": mx.get_peak_memory() / 2**30})
    if shared_res is None:
        for arm, f, fm, ident in pending:
            t1 = time.perf_counter()
            res = run_arm(model, arm, items, rows, a.batch, log, a.batch_tokens)
            fm.unlink(missing_ok=True)
            f.write_text("".join(json.dumps(r) + "\n" for r in res))
            fm.write_text(json.dumps(ident) + "\n")
            results[arm["name"]] = res
            log({"arm": arm["name"], "done": len(res), "s": round(time.perf_counter() - t1, 1),
                 "peak_gib": mx.get_peak_memory() / 2**30})
    summ = summarize(results, names, a.control)
    summ["arms_spec"] = arms
    summ["items"] = {"path": a.items, "sha256": items_sha, "n": len(items)}
    summ["entries"] = {"sha256": entries_sha, "producers": producers}
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    for name, s in summ["arms"].items():
        print(name, json.dumps(s))
    for k, s in summ["paired"].items():
        print(k, json.dumps(s))


if __name__ == "__main__":
    main()
