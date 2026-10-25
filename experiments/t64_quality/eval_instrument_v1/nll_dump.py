#!/usr/bin/env python3
"""Per-item NLL dumper for eval instrument v1.

Rebuilds a finished run's model exactly like val_rescore_v1.build_and_score (run_meta args, strict final.pt load) by
reusing that function, and writes per-item JSONL (+ summary.json) for: val_anchor (+ stratified summary by sampler
family), blimp (pair scorer), answer_span (cloze, answer tokens scored separately), and the pinned public sets of
public_sets.py (arc_easy, arc_challenge, sciq_cb, piqa, hellaswag, csqa, lambada: every choice scored, gold span bits
per byte + accuracy; build them first with `public_sets.py fetch` and `build`).

Text sets: every item is [EOS] + tokens, left-truncated to CONTEXT_LEN=128 (answers kept), scored deterministically
in length-sorted batches. EOS is prepended because training documents start after EOS and Engram sees the sentinel
at document start. Caveat: with MoE (capacity-limited routing) a token's expert slot can depend on batch mates;
--text-batch 1 removes this, the default 32 is deterministic but not batch-invariant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.eval_instrument_v1.public_sets import SET_NAMES as PUBLIC_SETS
from experiments.t64_quality.t64cs_hybrid import bf16_autocast

CONTEXT_LEN = 128
DEFAULT_DATA = Path("/Volumes/NVM/Tensor64-Private/working/eval_instrument_v1")
LN2 = math.log(2.0)


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _logits(model, x, device):
    with bf16_autocast(device):
        out = model(x)
    return (out[0] if isinstance(out, tuple) else out).float()


def score_token_lists(model, seqs: list[list[int]], starts: list[int], device, pad_id: int, batch: int) -> list[list[float]]:
    """Per-token NLL (nats) of seqs[i][starts[i]:], given everything before. Batches are length-sorted (stable)."""
    order = sorted(range(len(seqs)), key=lambda i: (len(seqs[i]), i))
    out: list[list[float] | None] = [None] * len(seqs)
    model.eval()
    with torch.inference_mode():
        for b0 in range(0, len(order), batch):
            idx = order[b0:b0 + batch]
            width = max(len(seqs[i]) for i in idx)
            x = torch.full((len(idx), width), pad_id, dtype=torch.long)
            for r, i in enumerate(idx):
                x[r, :len(seqs[i])] = torch.tensor(seqs[i], dtype=torch.long)
            x = x.to(device)
            logits = _logits(model, x[:, :-1], device)
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                  reduction="none").reshape(len(idx), -1).cpu()
            for r, i in enumerate(idx):
                out[i] = nll[r, starts[i] - 1:len(seqs[i]) - 1].tolist()  # target t is predicted at row t-1
    return out  # type: ignore[return-value]


def _truncate(ids: list[int], start: int) -> tuple[list[int], int]:
    drop = max(0, len(ids) - CONTEXT_LEN)
    drop = min(drop, start - 1)  # never drop scored tokens; keep >=1 context token
    return ids[drop:], start - drop


def _enc(tok, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False).ids


def score_blimp(model, tok, eos: int, pairs: list[dict], device, batch: int) -> list[dict]:
    seqs, starts = [], []
    for p in pairs:
        for s in (p["good"], p["bad"]):
            ids, st = _truncate([eos] + _enc(tok, s), 1)
            seqs.append(ids)
            starts.append(st)
    tok_nll = score_token_lists(model, seqs, starts, device, eos, batch)
    rows = []
    for k, p in enumerate(pairs):
        g, b = tok_nll[2 * k], tok_nll[2 * k + 1]
        lg, lb = -sum(g), -sum(b)
        rows.append({"id": p["id"], "paradigm": p["paradigm"], "lp_good": lg, "lp_bad": lb, "margin": lg - lb,
                     "correct": int(lg > lb), "n_tokens_good": len(g), "n_tokens_bad": len(b),
                     "n_bytes_good": len(p["good"].encode("utf-8")), "n_bytes_bad": len(p["bad"].encode("utf-8"))})
    return rows


def score_answer_span(model, tok, eos: int, items: list[dict], device, batch: int) -> list[dict]:
    """Score question+answer once; the answer tokens are the last len(answer) per-token NLLs."""
    seqs, n_ans = [], []
    for it in items:
        ctx, ans = _enc(tok, it["context"]), _enc(tok, " " + it["answer"])
        ids, a0 = _truncate([eos] + ctx + ans, 1 + len(ctx))
        seqs.append(ids)
        n_ans.append(len(ids) - a0)
    all_nll = score_token_lists(model, seqs, [1] * len(seqs), device, eos, batch)
    rows = []
    for it, na, al in zip(items, n_ans, all_nll):
        span = sum(al[len(al) - na:])
        total = sum(al)
        ab = len((" " + it["answer"]).encode("utf-8"))
        cb = len(it["context"].encode("utf-8"))
        rows.append({"id": it["id"], "source": it["source"], "category": it["category"],
                     "span_nll": span, "span_tokens": na, "span_bytes": ab,
                     "ctx_nll": total - span, "ctx_tokens": len(al) - na, "ctx_bytes": cb,
                     "nll": total, "n_tokens": len(al), "n_bytes": ab + cb})
    return rows


def score_choices(model, tok, eos: int, items: list[dict], device, batch: int) -> list[dict]:
    """Ranked-continuation scoring of public items (public_sets.py): every choice is scored as context + " " + choice,
    left-truncated like score_answer_span (choice tokens always kept). Row fields for the GOLD choice follow
    score_answer_span (span_*, ctx_*, nll, n_tokens, n_bytes), so span_bpb works unchanged; per-choice lists and two
    accuracy flags are added. `correct`: gold has the strictly lowest NLL per byte (acc_norm-like); `correct_raw`:
    strictly lowest total NLL. Ties count as wrong (a tie must not look like skill). Single-choice items (LAMBADA)
    carry no accuracy fields."""
    seqs, n_ans, spans = [], [], []
    for k, it in enumerate(items):
        ctx = _enc(tok, it["context"])
        for ch in it["choices"]:
            ids, a0 = _truncate([eos] + ctx + _enc(tok, " " + ch), 1 + len(ctx))
            seqs.append(ids)
            n_ans.append(len(ids) - a0)
        spans.append(len(it["choices"]))
    all_nll = score_token_lists(model, seqs, [1] * len(seqs), device, eos, batch)
    rows, pos = [], 0
    for it, n_ch in zip(items, spans):
        nlls, toks, byts, tots = [], [], [], []
        for j, ch in enumerate(it["choices"]):
            al, na = all_nll[pos + j], n_ans[pos + j]
            nlls.append(sum(al[len(al) - na:]))
            toks.append(na)
            byts.append(len((" " + ch).encode("utf-8")))
            tots.append((sum(al), len(al)))
        g = it["gold"]
        cb = len(it["context"].encode("utf-8"))
        row = {"id": it["id"], "source": it["source"], "category": it["category"], "view": it["view"],
               "n_choices": n_ch, "gold": g, "choice_nll": nlls, "choice_tokens": toks, "choice_bytes": byts,
               "span_nll": nlls[g], "span_tokens": toks[g], "span_bytes": byts[g],
               "ctx_nll": tots[g][0] - nlls[g], "ctx_tokens": tots[g][1] - toks[g], "ctx_bytes": cb,
               "nll": tots[g][0], "n_tokens": tots[g][1], "n_bytes": byts[g] + cb}
        if n_ch > 1:
            per_byte = [a / b for a, b in zip(nlls, byts)]
            row["correct"] = int(all(per_byte[g] < per_byte[j] for j in range(n_ch) if j != g))
            row["correct_raw"] = int(all(nlls[g] < nlls[j] for j in range(n_ch) if j != g))
        rows.append(row)
        pos += n_ch
    return rows


def summarize_choices(rows: list[dict]) -> dict:
    """Pooled gold-span bits per byte and accuracy (multi-choice items only), overall and per view."""
    def one(rs: list[dict]) -> dict:
        s = summarize("answer_span", rs)
        multi = [r for r in rs if "correct" in r]
        if multi:
            s.update({"acc": sum(r["correct"] for r in multi) / len(multi),
                      "acc_raw": sum(r["correct_raw"] for r in multi) / len(multi),
                      "chance": sum(1 / r["n_choices"] for r in multi) / len(multi), "acc_items": len(multi)})
        return s
    out = one(rows)
    out["by_view"] = {v: one([r for r in rows if r["view"] == v]) for v in sorted({r["view"] for r in rows})}
    return out


def score_val_anchor(model, sampler, tok, device, val_seqs: int, batch_size: int) -> tuple[list[dict], str]:
    """Per-sequence NLL on the fixed val sampler (same batches/autocast as train_t64cs.validate)."""
    model.eval()
    rows, h = [], hashlib.sha256()
    for name in sampler.val:
        k = 0
        for x, y, left in sampler.val_batches(name, val_seqs, batch_size, device):
            with torch.inference_mode():
                logits = _logits_left(model, x, left, device)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100,
                                 reduction="none").reshape(y.shape)
            for r in range(x.shape[0]):
                valid = y[r] != -100
                ids = y[r][valid].tolist()
                h.update(f"{name}:{k}:".encode() + x[r].cpu().numpy().tobytes() + y[r].cpu().numpy().tobytes())
                rows.append({"id": f"val/{name}/{k}", "family": name, "nll": float(ce[r].sum()), "n_tokens": len(ids),
                             "n_bytes": len(tok.decode(ids).encode("utf-8"))})
                k += 1
    return rows, h.hexdigest()


def _logits_left(model, x, left, device):
    with bf16_autocast(device):
        out = model(x, left_ctx=left)
    return (out[0] if isinstance(out, tuple) else out).float()


def bpb(nll_nats: float, n_bytes: int) -> float:
    return nll_nats / LN2 / n_bytes


def summarize(set_name: str, rows: list[dict]) -> dict:
    if set_name == "blimp":
        per: dict[str, list[dict]] = {}
        for r in rows:
            per.setdefault(r["paradigm"], []).append(r)
        return {"pairs": len(rows), "acc_pooled": sum(r["correct"] for r in rows) / len(rows),
                "acc_macro": sum(sum(r["correct"] for r in v) / len(v) for v in per.values()) / len(per),
                "mean_margin_nats": sum(r["margin"] for r in rows) / len(rows),
                "per_paradigm": {k: {"n": len(v), "acc": sum(r["correct"] for r in v) / len(v),
                                     "mean_margin": sum(r["margin"] for r in v) / len(v)} for k, v in sorted(per.items())}}
    tot = lambda rs, f: sum(r[f] for r in rs)
    s = {"items": len(rows), "nll_per_token": tot(rows, "nll") / tot(rows, "n_tokens"),
         "bpb": bpb(tot(rows, "nll"), tot(rows, "n_bytes")), "n_tokens": tot(rows, "n_tokens"), "n_bytes": tot(rows, "n_bytes")}
    if set_name == "answer_span":
        s.update({"answer_tokens": tot(rows, "span_tokens"),
                  "span_nll_per_token": tot(rows, "span_nll") / tot(rows, "span_tokens"),
                  "span_bpb": bpb(tot(rows, "span_nll"), tot(rows, "span_bytes")),
                  "ctx_bpb": bpb(tot(rows, "ctx_nll"), tot(rows, "ctx_bytes"))})
    if set_name == "val_anchor":
        fam: dict[str, list[dict]] = {}
        for r in rows:
            fam.setdefault(r["family"], []).append(r)
        s["stratified"] = {k: {"items": len(v), "nll_per_token": tot(v, "nll") / tot(v, "n_tokens"),
                               "bpb": bpb(tot(v, "nll"), tot(v, "n_bytes"))} for k, v in sorted(fam.items())}
    return s


def write_items(path: Path, header: dict, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"_header": header}, sort_keys=True) + "\n")
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def load_set(data_dir: Path, name: str) -> tuple[list[dict], str]:
    p = data_dir / "sets" / f"{name}.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()], file_sha256(p)


def run_sets(model, tok, eos, sets, data_dir, device, text_batch, sampler=None, val_seqs=1024, val_batch=16):
    """Yield (set_name, set_sha, rows) for each requested set."""
    for name in sets:
        if name == "val_anchor":
            rows, sha = score_val_anchor(model, sampler, tok, device, val_seqs, val_batch)
        elif name == "blimp":
            items, sha = load_set(data_dir, name)
            rows = score_blimp(model, tok, eos, items, device, text_batch)
        elif name == "answer_span":
            items, sha = load_set(data_dir, name)
            rows = score_answer_span(model, tok, eos, items, device, text_batch)
        elif name in PUBLIC_SETS:
            items, sha = load_set(data_dir, "public_" + name)
            rows = score_choices(model, tok, eos, items, device, text_batch)
        else:
            raise ValueError("unknown set " + name)
        yield name, sha, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--label", required=True, help="output subdirectory name, e.g. L255")
    ap.add_argument("--sets", default="val_anchor,blimp,answer_span",
                    help="comma list of val_anchor, blimp, answer_span and/or public set names (public_sets.SET_NAMES)")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA, help="holds sets/ (build_sets.py output)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default <data-dir>/dumps")
    ap.add_argument("--val-seed", type=int, default=1996)
    ap.add_argument("--val-seqs", type=int, default=1024)
    ap.add_argument("--val-batch", type=int, default=16)
    ap.add_argument("--text-batch", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import experiments.t64_quality.val_rescore_v1 as vr
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    captured = {}

    def capture(model, sampler, dev, n, bs):  # build_and_score's validate() call: grab the exact model + sampler
        captured.update(model=model, sampler=sampler)
        return {}

    orig, vr.validate = vr.validate, capture
    try:
        _, meta, ck_sha, qat = vr.build_and_score(args.run_dir, args.val_seed, args.val_seqs, args.val_batch, device)
    finally:
        vr.validate = orig
    a = meta["args"]
    tok_path = Path(a.get("tokenizer") or str(Path(a["data_dir"]) / "tokenizer"))
    tok_file = tok_path / "tokenizer.json" if tok_path.is_dir() else tok_path
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_file))
    eos = tok.token_to_id("<|endoftext|>")
    receipt = json.loads((args.run_dir / "receipt.json").read_text(encoding="utf-8"))
    out_dir = (args.out_dir or args.data_dir / "dumps") / args.label
    summary = {"label": args.label, "run_dir": str(args.run_dir), "checkpoint_sha256": ck_sha,
               "receipt_checkpoint_sha256": receipt.get("checkpoint_sha256"), "tokenizer_sha256": file_sha256(tok_file),
               "qat_enabled_in_checkpoint": qat, "context_len": CONTEXT_LEN, "text_batch": args.text_batch,
               "val_seed": args.val_seed, "val_seqs": args.val_seqs, "sets": {}}
    for name, sha, rows in run_sets(captured["model"], tok, eos, args.sets.split(","), args.data_dir, device,
                                    args.text_batch, captured["sampler"], args.val_seqs, args.val_batch):
        t0 = time.time()
        header = {"set": name, "set_sha256": sha, "checkpoint_sha256": ck_sha, "label": args.label,
                  "context_len": CONTEXT_LEN, "n_rows": len(rows)}
        write_items(out_dir / f"{name}.items.jsonl", header, rows)
        summary["sets"][name] = {"set_sha256": sha, "items_sha256": file_sha256(out_dir / f"{name}.items.jsonl"),
                                 **(summarize_choices(rows) if name in PUBLIC_SETS else summarize(name, rows))}
        print(f"{args.label} {name}: {len(rows)} rows in {time.time()-t0:.1f}s", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "sets"}))


if __name__ == "__main__":
    main()
