#!/usr/bin/env python3
"""Response-efficiency gate (scorecard dimension 3), host-only, no GPU: reads locked 48x128 `full_generations.jsonl`
files already produced by the eval scripts and reports, per generation set,

  * median / mean / p90 generated tokens (the generation cap makes long answers right-censored: `cap_hit_rate`)
  * early-EOS rate at 16 / 32 / 64-token budgets = fraction of responses that stopped on EOS with <= B generated tokens
  * clean-EOS rate (stop_reason != length) and cap-hit rate
  * N64 cost proxy: median tokens at a stated tok/s (default 2.17 = SOL5 physical)

Never blended with factuality / instruction following / N64 performance (4 separate scorecard dimensions).
Usage: eval_response_efficiency_v1.py --label NAME=path/to/full_generations.jsonl [--label ...] [--out report.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

BUDGETS = (16, 32, 64)


def load(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows or any("tokens_generated" not in r or "stop_reason" not in r for r in rows):
        raise ValueError("not a full_generations.jsonl with tokens_generated/stop_reason: " + str(path))
    return rows


def pct(xs: list[int], q: float) -> float:
    xs = sorted(xs)
    return float(xs[min(len(xs) - 1, int(q * len(xs)))])


def summarize(rows: list[dict], tok_per_s: float = 2.17) -> dict:
    n = len(rows)
    toks = [int(r["tokens_generated"]) for r in rows]
    eos = [r["stop_reason"] != "length" for r in rows]
    out = {"n": n, "median_tokens": statistics.median(toks), "mean_tokens": round(sum(toks) / n, 2),
           "p90_tokens": pct(toks, 0.9), "cap": max((r.get("generation_cap", 0) for r in rows), default=0),
           "clean_eos_rate": round(sum(eos) / n, 4), "cap_hit_rate": round(1 - sum(eos) / n, 4),
           "median_is_right_censored": statistics.median(toks) >= max((r.get("generation_cap", 0) for r in rows), default=0),
           "n64_seconds_for_median_answer_at_%.2f_tok_s" % tok_per_s: round(statistics.median(toks) / tok_per_s, 1)}
    for b in BUDGETS:
        out["early_eos_le_%d" % b] = round(sum(1 for t, e in zip(toks, eos) if e and t <= b) / n, 4)
    cats: dict = {}
    for r, e in zip(rows, eos):
        c = cats.setdefault(r.get("category", "?"), {"n": 0, "toks": [], "eos": 0})
        c["n"] += 1; c["toks"].append(int(r["tokens_generated"])); c["eos"] += int(e)
    out["by_category"] = {k: {"n": v["n"], "median_tokens": statistics.median(v["toks"]), "clean_eos_rate": round(v["eos"] / v["n"], 3)}
                          for k, v in sorted(cats.items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", action="append", required=True, help="NAME=path/to/full_generations.jsonl")
    ap.add_argument("--tok-per-s", type=float, default=2.17)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rep = {"schema": "t64-response-efficiency-v1", "budgets": list(BUDGETS), "sets": {}}
    for spec in a.label:
        name, p = spec.split("=", 1)
        p = Path(p)
        rep["sets"][name] = dict(summarize(load(p), a.tok_per_s), source=str(p),
                                 source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    txt = json.dumps(rep, indent=1, sort_keys=True)
    if a.out:
        a.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
