#!/usr/bin/env python3
"""Compare bake-off results with error bars: bits/byte per teacher and PAIRED bootstrap gaps over the shared windows.

Input: scorer JSONs (teacher_bakeoff_v1.py) that carry `per_window` rows. Every file must hold the same windows in the same
order (checked by the window hash). Resampling unit = window (the scorer's independent unit), B draws, fixed seed.
bits/byte of a resample = sum(bits) / sum(bytes) over the drawn windows (a ratio, never a mean of per-window ratios).
Output: one row per teacher (bpb, 95% CI), and the gap to `--ref` (default: the lowest-bpb file) with its paired 95% CI and
the share of draws in which the teacher beats the reference. A gap whose CI contains 0 is NOT resolved by these windows.
Python because it sits beside the scorer and numpy is the whole dependency (no Go equivalent worth the port for 40 lines).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path: str) -> dict:
    d = json.loads(Path(path).read_text())
    if "per_window" not in d:
        raise SystemExit(f"{path}: no per_window rows (scored before commit 2a764d9a); rescore")
    return d


def compare(results: dict[str, dict], ref: str | None = None, boots: int = 10000, seed: int = 0) -> list[dict]:
    names = list(results)
    hashes = {n: [p["sha16"] for p in results[n]["per_window"]] for n in names}
    for n in names[1:]:
        if hashes[n] != hashes[names[0]]:
            raise SystemExit(f"{n}: windows differ from {names[0]} (hash/order mismatch); not comparable")
    nbytes = np.array([p["bytes"] for p in results[names[0]]["per_window"]], np.float64)
    bits = {n: np.array([p["bits"] for p in results[n]["per_window"]], np.float64) for n in names}
    ref = ref or min(names, key=lambda n: bits[n].sum() / nbytes.sum())
    idx = np.random.default_rng(seed).integers(0, len(nbytes), size=(boots, len(nbytes)))
    bpb = {n: bits[n][idx].sum(1) / nbytes[idx].sum(1) for n in names}
    rows = []
    for n in names:
        gap = bpb[n] - bpb[ref]
        rows.append({"teacher": n, "bpb": float(bits[n].sum() / nbytes.sum()),
                     "ci95": [float(np.percentile(bpb[n], 2.5)), float(np.percentile(bpb[n], 97.5))],
                     "gap_vs_ref": float(bits[n].sum() / nbytes.sum() - bits[ref].sum() / nbytes.sum()),
                     "gap_ci95": [float(np.percentile(gap, 2.5)), float(np.percentile(gap, 97.5))],
                     "p_beats_ref": float((gap < 0).mean()), "ref": ref, "windows": len(nbytes)})
    return sorted(rows, key=lambda r: r["bpb"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="+", help="LABEL=path.json (label optional: file stem)")
    ap.add_argument("--ref", help="label of the reference teacher (default: lowest bpb)")
    ap.add_argument("--boots", type=int, default=10000)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    res = {}
    for item in a.results:
        label, _, path = item.partition("=") if "=" in item else (Path(item).stem, "", item)
        res[label] = load(path)
    rows = compare(res, a.ref, a.boots)
    if a.json:
        print(json.dumps(rows, indent=1))
        return
    print(f"windows={rows[0]['windows']} boots={a.boots} ref={rows[0]['ref']}")
    for r in rows:
        print(f"{r['teacher']:36} bpb {r['bpb']:.4f} [{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}]  "
              f"gap {r['gap_vs_ref']:+.4f} [{r['gap_ci95'][0]:+.4f},{r['gap_ci95'][1]:+.4f}]  P(beats ref) {r['p_beats_ref']:.3f}")


if __name__ == "__main__":
    main()
