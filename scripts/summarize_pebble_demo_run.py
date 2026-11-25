#!/usr/bin/env python3
"""Summarise a Pebble-25M guest USB log into a compact table.

Reads the T64BENCH,PEBBLE_* rows a physical run prints and reports per-prompt
text plus per-token timing statistics. It reports only what the guest measured
with its own CP0 counter; the host clock is never used as a source of timing.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def rows(text: str, prefix: str) -> list[dict[str, str]]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith(prefix):
            continue
        fields: dict[str, str] = {}
        for part in line.split(",")[1:]:
            if "=" in part:
                key, _, value = part.partition("=")
                fields[key] = value
        out.append(fields)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    text = args.log.read_text(errors="replace")

    start = rows(text, "T64BENCH,PEBBLE_START")
    tokens = rows(text, "T64BENCH,PEBBLE_TOKEN")
    prompts = rows(text, "T64BENCH,PEBBLE_PROMPT")
    done = rows(text, "T64BENCH,PEBBLE_DONE")
    fails = rows(text, "T64BENCH,PEBBLE_FAIL") + rows(text, "T64BENCH,CRASH")

    report: dict = {"log": str(args.log), "complete": bool(done), "failures": fails}
    if start:
        report["config"] = start[0]
    if tokens:
        ms = [float(t["ms"]) for t in tokens]
        pi = [float(t["pi_ms"]) for t in tokens]
        report["tokens"] = len(tokens)
        report["ms_per_token"] = {
            "mean": round(statistics.fmean(ms), 3),
            "median": round(statistics.median(ms), 3),
            "min": round(min(ms), 3),
            "max": round(max(ms), 3),
        }
        report["pi_share"] = round(statistics.fmean(pi) / statistics.fmean(ms), 3) if statistics.fmean(ms) else None
        report["pi_ms_per_token"] = round(statistics.fmean(pi), 3)
        report["stream_bytes_per_token"] = int(tokens[0]["pi_bytes"]) if "pi_bytes" in tokens[0] else None
        report["pi_dma_per_token"] = int(tokens[0]["pi_dma"]) if "pi_dma" in tokens[0] else None
        if done:
            report["guest_reported"] = done[0]
    report["prompts"] = [{"prompt": p.get("prompt"), "tokens": p.get("tokens"), "text": p.get("text")}
                         for p in prompts]

    print(json.dumps(report, indent=2, sort_keys=True))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0 if report["complete"] and not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
