#!/usr/bin/env python3
"""Teacher-concise rewrite pilot (WRX80, local CPU Qwen llama-server already loaded; loads nothing).

Rewrites the single assistant answer of already policy-screened single-turn SmolTalk-subset dialogues into <=64-token plain English
with a clean ending, no refusal/disclaimer language, "I'm not sure" only if the original expresses uncertainty.  Teacher text is
checked after the fact (token budget, clean ending, refusal_filter, English/no-code/no-math/PII regexes, length floor); failures are
kept in the output with flags and excluded downstream.  Resumable; stop any time (Ctrl-C / pause.json watcher is external).

  bench: teacher_rewrite_concise_v1.py bench  --src train_clean_sft.jsonl --tokenizer tokenizer.json
  run:   teacher_rewrite_concise_v1.py run    --src ... --tokenizer ... --out rewrites.jsonl --n 2000 --workers 4
Endpoint default http://127.0.0.1:19300/v1/chat/completions (alias qwen-bench; --threads 8 CPU, -np 8 slots).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "training_material" / "instruct"))
import refusal_filter as RF  # noqa: E402

URL = "http://127.0.0.1:19300/v1/chat/completions"
SYSTEM = ("You rewrite answers for a tiny assistant. Rewrite the given answer to the question as a short, plain-English reply of at most "
          "40 words (two or three short sentences, no lists, no markdown, no headings). Keep ONLY facts that appear in the original answer; "
          "never add new facts, names, numbers or examples. Do not refuse, do not add warnings, disclaimers, advice to consult anyone, or any "
          "mention of being an AI. If the original answer itself says it is unsure, say \"I'm not sure\" briefly; otherwise never say it. "
          "The reply must be complete and end with a full stop. Output only the reply text.")


import re
# Prompts that carry explicit output-format constraints (bullets, titles, placeholders, word/sentence counts, casing, keywords ...) need
# format fidelity: rewriting them into a plain short paragraph would teach the model to IGNORE the instruction, so they are excluded from the pool.
CONSTRAINT = re.compile(r"(?i)\b(your (response|answer|reply) (should|must|needs)|(response|answer|reply) (should|must) |at least \d+|at most \d+|exactly \d+|less than \d+|"
                        r"bullet|placeholder|wrapped in|angular|highlight|markdown|keywords?|p\.s\.|postscript|title|lowercase|uppercase|capital|"
                        r"no commas?|do not (include|use|mention)|separated by|paragraphs?|sentences?|\d+ words|word limit|one word|in a single|format)\b")


# v1.1 (after the 31-rewrite spot check): artifact-generating tasks (plan/outline/checklist/list/table/N questions) lose their form when squeezed into
# a short paragraph; restrict future pools to explanatory/answering prompts.  Not applied to the already-running pilot.
FORM_TASK = re.compile(r"(?i)^\s*(generate|create|write|list|outline|design|compose|draft|make|develop|produce|assume|pretend|act )|\b(plan|checklist|outline|itinerary|schedule|table|recipe|poem|story|script|persona|personality)\b")


def load(src: Path, tok, n: int, max_orig_chars: int, form_filter: bool = False):
    rows = []
    for line in src.open(encoding="utf-8"):
        r = json.loads(line)
        m = r["messages"]
        if len(m) != 2 or len(m[1]["content"]) > max_orig_chars or len(tok.encode(m[1]["content"]).ids) <= 64 or CONSTRAINT.search(m[0]["content"]) \
                or (form_filter and FORM_TASK.search(m[0]["content"])):
            continue
        rows.append((hashlib.sha256(r["id"].encode()).hexdigest(), r))
    rows.sort(key=lambda x: x[0])
    return [r for _, r in rows[:n]]


def ask(row, timeout=1800):
    q, a = row["messages"][0]["content"], row["messages"][1]["content"]
    body = {"model": "qwen-bench", "temperature": 0.3, "top_p": 0.9, "max_tokens": 110,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Question:\n{q}\n\nOriginal answer:\n{a}\n\nShort rewrite:"}]}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read())
    msg = d["choices"][0]["message"]
    return (msg.get("content") or "").strip(), d.get("usage", {}), time.time() - t0, d["choices"][0].get("finish_reason")


def check(text, tok, filt):
    flags = []
    n = len(tok.encode(text).ids)
    if n > 64:
        flags.append("over_64_tokens")
    if n < 8:
        flags.append("too_short")
    if not text.rstrip().endswith((".", "!", "?")):
        flags.append("unclean_ending")
    if "\n" in text.strip():
        flags.append("multi_line")
    rr = RF.dialogue_reasons([{"role": "user", "content": "q"}, {"role": "assistant", "content": text}])
    flags += [x for x in rr]
    if filt is not None:
        f = filt(text)
        if f:
            flags.append("filter:" + f)
    return n, flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "run"])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-orig-chars", type=int, default=900)
    ap.add_argument("--bench-items", type=int, default=6)
    ap.add_argument("--form-filter", action="store_true", help="v1.1: also drop artifact-generating tasks (FORM_TASK) so the task form is kept")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer))
    filt = None
    try:
        sys.path.insert(0, str(HERE.parents[2] / "training_material" / "instruct"))
        import filter_english_sft as FE
        from lingua import Language

        class Stub:
            def compute_language_confidence_values(self, s):
                return [type("V", (), {"language": Language.ENGLISH, "value": 1.0})()]
        filt = lambda t: FE.filter_text(t, Stub())  # regex gates only (ASCII-only, code, math, PII, foreign phrases)
    except Exception as exc:  # noqa
        print("WARN: regex filter unavailable:", exc, file=sys.stderr)
    if a.mode == "bench":
        rows = load(a.src, tok, 3 * a.bench_items * 4, a.max_orig_chars)
        res = {}
        off = 0
        for conc in (1, 2, 4):
            items = rows[off:off + a.bench_items * conc]
            off += len(items)
            t0 = time.time(); gen = 0; ptoks = 0; ok = 0
            with cf.ThreadPoolExecutor(conc) as ex:
                for text, usage, dt, fin in ex.map(ask, items):
                    gen += usage.get("completion_tokens", 0); ptoks += usage.get("prompt_tokens", 0)
                    ok += int(not check(text, tok, filt)[1])
            wall = time.time() - t0
            res[conc] = {"items": len(items), "wall_s": round(wall, 1), "answers_per_hour": round(len(items) / wall * 3600, 1),
                         "gen_tok_s": round(gen / wall, 2), "prompt_tok_s": round(ptoks / wall, 1), "clean_fraction": round(ok / len(items), 3)}
            print(conc, res[conc], flush=True)
        print(json.dumps(res))
        return
    done = set()
    if a.out.exists():
        done = {json.loads(l)["id"] for l in a.out.open(encoding="utf-8")}
    rows = [r for r in load(a.src, tok, a.n, a.max_orig_chars, a.form_filter) if r["id"] not in done]
    t0 = time.time(); k = 0

    def work(r):
        try:
            text, usage, dt, fin = ask(r)
        except Exception as exc:  # noqa
            return r, None, {"error": repr(exc)}, 0, None
        return r, text, usage, dt, fin
    with cf.ThreadPoolExecutor(a.workers) as ex, a.out.open("a", encoding="utf-8") as out:
        for r, text, usage, dt, fin in ex.map(work, rows):
            if text is None:
                rec = {"id": r["id"], "error": usage["error"]}
            else:
                n, flags = check(text, tok, filt)
                rec = {"id": r["id"], "source": r["source"], "question": r["messages"][0]["content"], "original": r["messages"][1]["content"],
                       "rewrite": text, "rewrite_tokens": n, "flags": flags, "finish": fin, "seconds": round(dt, 1),
                       "completion_tokens": usage.get("completion_tokens")}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            k += 1
            if k % 20 == 0:
                print(f"{k}/{len(rows)} {k / (time.time() - t0) * 3600:.0f} answers/h", flush=True)


if __name__ == "__main__":
    main()
