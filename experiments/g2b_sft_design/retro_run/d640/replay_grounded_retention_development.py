"""Compare grounded chat answers and raw fact completion on the pinned D640 incumbent."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from pathlib import Path

from experiments.g2b_sft_design.templates import (
    ASSISTANT, BOS, EOT, NAMES, USER, load_tokenizer, text_ids,
)
from .replay_retention_development import (
    CHECKPOINT_SHA, EXPORT_SHA, TOKENIZER_SHA, capture_native,
    file_sha, jsonl, pinned, stop_for, verified_incumbent,
)
from .score_archived_retention_development import pinned_lines

CAP = 32
FORMS = ("chat", "completion")


def prepare(rows, tok):
    if len(rows) != 12 or len({r["id"] for r in rows}) != 12:
        raise ValueError("development set requires 12 distinct rows")
    items = []
    for r in rows:
        context, question, stem, answer = (r[k] for k in ("context", "question", "stem", "answer"))
        if any(not isinstance(s, str) or not s.strip() or "\n" in s for s in (context, question, stem, answer)):
            raise ValueError("invalid plain text")
        if answer.casefold() not in context.casefold() or answer.casefold() in (stem+" "+question).casefold():
            raise ValueError("answer must be in context but not already in the question or stem")
        body = text_ids(tok, f"{context}\n{question}")
        raw_text = f"{context}\n{stem}"
        raw = text_ids(tok, raw_text)
        joined = text_ids(tok, raw_text + " " + answer)
        if joined[:len(raw)] != raw or len(joined) == len(raw):
            raise ValueError("raw stem does not preserve exact target-token prefix")
        if (not body or not raw or min(body+joined) < len(NAMES)
                or max(len(body)+4, len(raw)+1)+CAP-1 > 256):
            raise ValueError("unexpected controls or context length")
        items.append((r, ([BOS, USER, *body, EOT, ASSISTANT], [BOS, *raw])))
    if len({tuple(p) for _, forms in items for p in forms}) != 24:
        raise ValueError("duplicate tokenized prompts")
    return items


def run(panel, panel_sha, tokenizer, export, arms, out, workers):
    if not 1 <= workers <= 4:
        raise ValueError("expected one to four CPU workers")
    pinned(panel, panel_sha)
    executable, binary_sha = verified_incumbent(tokenizer, export, arms)
    tok = load_tokenizer(tokenizer)
    items = prepare(jsonl(panel), tok)
    out.mkdir(mode=0o700)
    jobs = [(i, row, form, prompt)
            for i, (row, forms) in enumerate(items) for form, prompt in zip(FORMS, forms, strict=True)]

    def replay(job):
        i, r, form, prompt = job
        folder = out / f"{i:02d}-{form}"
        folder.mkdir()
        ids, trace, q6 = capture_native(folder, executable, export, prompt, CAP, 0)
        answer = tok.decode([x for x in ids if x >= len(NAMES)], skip_special_tokens=True)
        return dict(id=r["id"], form=form, text=answer, tape=ids, stop=stop_for(ids),
                    trace_sha256=file_sha(trace), q6_sha256=file_sha(q6))

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(replay, jobs))
    tape = out / "outputs.jsonl"
    tape.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    receipt = dict(panel_sha256=panel_sha, tokenizer_sha256=TOKENIZER_SHA, export_sha256=EXPORT_SHA,
                   checkpoint_sha256=CHECKPOINT_SHA, executable_sha256=binary_sha,
                   output_sha256=file_sha(tape), cap=CAP, items=len(rows)//2,
                   stops={form: dict(Counter(r["stop"] for r in rows if r["form"] == form)) for form in FORMS},
                   scope="Development host T75, raw completion is not instruction following")
    (out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt


def rate(tape, tape_sha, ratings, ratings_sha):
    outputs = pinned_lines(tape, tape_sha)
    grades = pinned_lines(ratings, ratings_sha)
    ids = {(r["id"], r["form"]) for r in outputs}
    scores = {(r["id"], r["form"]): r for r in grades}
    if (len(ids) != 24 or len(outputs) != 24 or len(grades) != 24 or set(scores) != ids
            or len({a for a, _ in ids}) != 12 or {b for _, b in ids} != set(FORMS)):
        raise ValueError("incomplete held-in review")
    summary = {f: dict(target_correct=0, no_unsupported=0, both=0) for f in FORMS}
    for key, r in scores.items():
        t, u = r["target_correct"], r["unsupported_claim"]
        if type(t) is not bool or type(u) is not bool or not r["reason"].strip():
            raise ValueError("nonboolean or unexplained rating")
        s = summary[key[1]]
        s["target_correct"] += t
        s["no_unsupported"] += not u
        s["both"] += t and not u
    return dict(output_sha256=tape_sha, ratings_sha256=ratings_sha, by_form=summary,
                scope="One Tensor64 Lead model reader, forms visible, development only")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    r = cmd.add_parser("run")
    for k in ("panel", "tokenizer", "export", "arms", "out"):
        r.add_argument(k, type=Path)
    r.add_argument("panel_sha")
    r.add_argument("--workers", type=int, default=4)
    s = cmd.add_parser("rate")
    for k in ("tape", "ratings"):
        s.add_argument(k, type=Path)
        s.add_argument(f"{k}_sha")
    a = vars(p.parse_args())
    function = run if a.pop("command") == "run" else rate
    print(json.dumps(function(**a), sort_keys=True, indent=2))
