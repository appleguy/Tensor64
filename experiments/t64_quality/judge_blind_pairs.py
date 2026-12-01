#!/usr/bin/env python3
"""Local-model rater for a blind_pairs.py sheet, per docs/research_notes/2026-11-20_blind_eval_protocol.md
("Cheaper local model rater"). Provisional screen only: never a substitute for the owner's labels,
and uncalibrated until the 16-item owner calibration exists.

Reads ONLY sheet.md (never key.json). For every item, two fresh-context calls: the sheet's A/B, then
B/A with texts and stop/count metadata swapped. Temperature 0. A swapped vote is mapped back to
sheet order. Only identical mapped preferences (or identical ties) are stable; anything else is
"unstable" and abstains. Writes judge_raw.jsonl (every request/response) and judge_ratings.txt
(one "NN X" line per item, X in A/B/= for stable votes, '?' for unstable or invalid). Score with
`blind_pairs.py score DIR` after copying judge_ratings.txt to ratings.txt.

Usage: judge_blind_pairs.py SHEET_DIR [--model ds4] [--effort max] [--base URL] [--jobs 2]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import time
import urllib.request
from pathlib import Path

SYSTEM = ("You are judging two anonymous continuations of the same English opening. Answer the owner's "
          "exact question: Which one is plausible, clear text that stays on topic? Prioritize keeping the "
          "opening's subject, entities, causal thread and explanation; also weigh clarity, plausibility, "
          "repetition and unsupported claims. Do not reward length, a stock moral, stylistic polish without "
          "relevance, or EOS by itself. A cap-truncated last sentence is not automatically failure. Reply "
          "with exactly A, B, or =. Use = when there is no clear winner.")
USER = "Opening: {prompt}\nA ({stopA}, {tokensA} new tokens): {textA}\nB ({stopB}, {tokensB} new tokens): {textB}"
ITEM = re.compile(r"^## (\d+) \((\w+)\)\n\n\*\*Prompt:\*\* (.*?)\n\n\*\*A \((\S+) tokens, (\w+)\):\*\* (.*?)\n\n"
                  r"\*\*B \((\S+) tokens, (\w+)\):\*\* (.*?)\n(?=\n## |\Z)", re.S | re.M)


def parse_sheet(path: Path) -> list[dict]:
    items = []
    for m in ITEM.finditer(path.read_text()):
        items.append(dict(iid=m.group(1), kind=m.group(2), prompt=m.group(3),
                          A=dict(tokens=m.group(4), stop=m.group(5), text=m.group(6).strip()),
                          B=dict(tokens=m.group(7), stop=m.group(8), text=m.group(9).strip())))
    return items


def call(base: str, model: str, effort: str, user: str, timeout: float = 900.0) -> tuple[str, dict]:
    body = {"model": model, "temperature": 0, "max_tokens": 8000,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            return (d["choices"][0]["message"].get("content") or "").strip(), d.get("usage", {})
        except Exception as exc:  # noqa: BLE001 - record and retry
            err = repr(exc)
            time.sleep(10 * (attempt + 1))
    return f"ERROR {err}", {}


def vote(text: str) -> str | None:
    t = text.strip().strip(".*` ").upper()
    return t if t in ("A", "B", "=") else None


def judge_item(it: dict, base: str, model: str, effort: str) -> dict:
    a, b = it["A"], it["B"]
    u1 = USER.format(prompt=it["prompt"], stopA=a["stop"], tokensA=a["tokens"], textA=a["text"],
                     stopB=b["stop"], tokensB=b["tokens"], textB=b["text"])
    u2 = USER.format(prompt=it["prompt"], stopA=b["stop"], tokensA=b["tokens"], textA=b["text"],
                     stopB=a["stop"], tokensB=a["tokens"], textB=a["text"])
    r1, us1 = call(base, model, effort, u1)
    r2, us2 = call(base, model, effort, u2)
    v1, v2 = vote(r1), vote(r2)
    v2m = {"A": "B", "B": "A", "=": "="}.get(v2) if v2 else None
    final = v1 if (v1 is not None and v1 == v2m) else "?"
    return dict(iid=it["iid"], kind=it["kind"], raw_orig=r1, raw_swapped=r2, vote_orig=v1,
                vote_swapped_mapped=v2m, final=final, usage=[us1, us2])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet_dir", type=Path)
    ap.add_argument("--model", default="ds4")
    ap.add_argument("--effort", default="max")
    ap.add_argument("--base", default="http://10.0.1.200:18444/v1")  # LocalAI gateway; 18480 retired 2026-12-01
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    items = parse_sheet(a.sheet_dir / "sheet.md")
    if not items:
        raise SystemExit("no items parsed from sheet.md")
    raw = a.sheet_dir / "judge_raw.jsonl"
    done = {}
    if raw.exists():
        for line in raw.read_text().splitlines():
            r = json.loads(line)
            done[r["iid"]] = r
    todo = [it for it in items if it["iid"] not in done]
    print(f"{len(items)} items, {len(done)} already judged, {len(todo)} to go", flush=True)
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool, raw.open("a") as f:
        for r in pool.map(lambda it: judge_item(it, a.base, a.model, a.effort), todo):
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[r["iid"]] = r
            print(f"{r['iid']} {r['kind']}: orig={r['vote_orig']} swapped={r['vote_swapped_mapped']} "
                  f"-> {r['final']}", flush=True)
    lines = [f"{it['iid']} {done[it['iid']]['final']}" for it in items]
    (a.sheet_dir / "judge_ratings.txt").write_text("\n".join(lines) + "\n")
    finals = [done[it["iid"]]["final"] for it in items]
    print(json.dumps({"items": len(items), "stable_A": finals.count("A"), "stable_B": finals.count("B"),
                      "stable_tie": finals.count("="), "unstable_or_invalid": finals.count("?"),
                      "requests": 2 * len(items), "model": a.model, "effort": a.effort}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
