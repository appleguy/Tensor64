#!/usr/bin/env python3
"""Build a teacher condense batch (WRX80 teacher batch contract) from the S4 condense queue (2026-10-17).

Uses only single-turn rows (one user + one assistant turn), where `prompt` and `full_answer` are the matching pair.
Multi-turn rows (~80% of the queue) carry `prompt` = first user turn but `full_answer` = a later assistant turn, so they
need conversation-aware requests and are excluded here.

  python -m experiments.t64_quality.teacher_condense_batch_v1 QUEUE.jsonl OUT_DIR --n 5000 [--seed 1996]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SYSTEM = ("You rewrite answers for a tiny English assistant. Write a new answer to the user's request in at most 60 words: "
          "complete, accurate, plain English, no preamble, no disclaimers or moralizing. Use only facts present in the "
          "reference answer. Keep any specific format the user asked for (list, title, tone) but make it short. If the "
          "request cannot be answered well in 60 words, give the most useful short answer.")
TEMPLATE = "USER REQUEST:\n{prompt}\n\nREFERENCE ANSWER (long):\n{answer}\n\nWrite only the new short answer."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1996)
    a = ap.parse_args()
    rows = []
    for line in a.queue.open():
        d = json.loads(line)
        ms = d["messages"]
        if sum(m["role"] == "assistant" for m in ms) != 1 or ms[-1]["role"] != "assistant":
            continue
        rows.append(d)
    rows.sort(key=lambda d: d["id"])
    random.Random(a.seed).shuffle(rows)
    pick = rows[: a.n]
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "request.jsonl").open("w") as f:
        for d in pick:
            f.write(json.dumps({"id": d["id"], "role": "condense_s4_v1",
                                "messages": [{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": TEMPLATE.format(prompt=d["prompt"], answer=d["full_answer"])}],
                                "max_tokens": 160, "temperature": 0.0, "seed": a.seed, "checker": {"type": "none"}}) + "\n")
    (a.out / "source_ids.json").write_text(json.dumps({"queue": str(a.queue), "eligible_single_turn": len(rows),
                                                        "selected": len(pick), "seed": a.seed}, indent=1))
    print(json.dumps({"eligible_single_turn": len(rows), "selected": len(pick), "out": str(a.out)}))


if __name__ == "__main__":
    main()
