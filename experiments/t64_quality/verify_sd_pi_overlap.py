#!/usr/bin/env python3
"""Strict verifier for the sd_pi_overlap_probe USB log (ROM benchmarks/n64/sd_pi_overlap_probe).

Usage: verify_sd_pi_overlap.py guest_usb.log [--json OUT.json]
Exit 0 on PASS, 1 on FAIL. Percentiles are in microseconds at 46.875 MHz CP0 Count.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TPS = 46_875_000
# case -> expected trial count (C6 is exploratory: errors are data, count may stop early)
CASES = {
    "C0_BLOCK": 200,
    "C1_ASYNC_ALONE": 200,
    "C2_DMA_ALONE_4K": 200, "C2_DMA_ALONE_16K": 200, "C2_DMA_ALONE_64K": 200,
    "C3_OVERLAP_BRAM_4K": 200, "C3_OVERLAP_BRAM_16K": 200, "C3_OVERLAP_BRAM_64K": 200,
    "C4_TOKEN8_contig": 50, "C4_TOKEN8_scatter": 50,
    "C5_COPY_TIMING": 100,
}
EXPLORATORY = {"C6_SDRAM_TARGET_ALONE": 20, "C6_SDRAM_TARGET_OVERLAP": 20}
LINE = re.compile(r"T64BENCH,(OVL_[A-Z]+|OVERLAP_[A-Z]+),(.*)")
META = re.compile(r"^META,schema=1,kind=sd_pi_overlap_probe,(.*)")


def parse_kv(rest: str) -> dict[str, str]:
    out = {}
    for part in rest.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def parse_log(text: str) -> dict:
    trials: dict[str, list[dict]] = {}
    errors: list[dict] = []
    summaries: dict[str, dict] = {}
    done = None
    begin = False
    meta = None
    for raw in text.splitlines():
        mm = META.search(raw.strip())
        if mm and meta is None:
            meta = parse_kv(mm.group(1))
        m = LINE.search(raw)
        if not m:
            continue
        kind, rest = m.group(1), m.group(2)
        if kind == "OVERLAP_BEGIN":
            begin = True
        elif kind == "OVERLAP_DONE":
            done = parse_kv(rest)
        elif kind == "OVL_TRIAL":
            kv = parse_kv(rest)
            trials.setdefault(kv["case"], []).append(kv)
        elif kind == "OVL_ERROR":
            errors.append(parse_kv(rest))
        elif kind == "OVL_SUMMARY":
            kv = parse_kv(rest)
            summaries[kv["case"]] = kv
    return {"trials": trials, "errors": errors, "summaries": summaries,
            "done": done, "begin": begin, "meta": meta}


def percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def phase_stats(rows: list[dict]) -> dict:
    keys = sorted({k for r in rows for k in r if k.endswith("_ticks")})
    stats = {}
    for k in keys:
        vals = sorted(int(r[k]) for r in rows if k in r and r[k].lstrip("-").isdigit())
        if not vals:
            continue
        stats[k[:-6] + "_us"] = {
            q: round(percentile(vals, f) * 1e6 / TPS, 2)
            for q, f in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99))
        }
    return stats


def verify(text: str) -> dict:
    p = parse_log(text)
    reasons: list[str] = []
    if not p["begin"]:
        reasons.append("missing OVERLAP_BEGIN")
    if p["done"] is None:
        reasons.append("missing OVERLAP_DONE")
    elif p["done"].get("pass") != "1":
        reasons.append("ROM reported OVERLAP_DONE pass=0")
    meta = p["meta"]
    if meta is None:
        reasons.append("missing META line")
    else:
        if meta.get("read_only") != "1":
            reasons.append("META read_only != 1")
        if meta.get("sd_path") != "raw_sc64_bram":
            reasons.append(f"META sd_path {meta.get('sd_path')!r}")
        for key, case in (("n_block", "C0_BLOCK"), ("n_async", "C1_ASYNC_ALONE"),
                          ("n_dma", "C2_DMA_ALONE_64K"), ("n_ovl", "C3_OVERLAP_BRAM_64K"),
                          ("pairs", "C4_TOKEN8_contig"), ("n_copy", "C5_COPY_TIMING")):
            if meta.get(key) != str(CASES[case]):
                reasons.append(f"META {key}={meta.get(key)} != {CASES[case]}")
    for e in p["errors"]:
        if not e.get("case", "").startswith("C6_"):
            reasons.append(f"ROM ERROR outside C6: {e}")
    report: dict = {"cases": {}, "exploratory": {}}
    for case, n in CASES.items():
        rows = p["trials"].get(case, [])
        if not rows:
            reasons.append(f"{case}: missing")
            continue
        if len(rows) != n:
            reasons.append(f"{case}: {len(rows)} trials, expected {n}")
        bad_integ = sum(r.get("integ") != "1" for r in rows)
        bad_dom1 = sum(r.get("dom1") != "1" for r in rows)
        if bad_integ:
            reasons.append(f"{case}: {bad_integ} integrity failures")
        if bad_dom1:
            reasons.append(f"{case}: {bad_dom1} DOM1 read-back mismatches")
        if sorted(int(r.get("idx", -1)) for r in rows) != list(range(len(rows))):
            reasons.append(f"{case}: trial idx not exactly 0..{len(rows) - 1}")
        if case not in p["summaries"]:
            reasons.append(f"{case}: missing OVL_SUMMARY")
        elif p["summaries"][case].get("integ_fail") != "0":
            reasons.append(f"{case}: OVL_SUMMARY integ_fail={p['summaries'][case].get('integ_fail')}")
        report["cases"][case] = {"n": len(rows), "integ_fail": bad_integ,
                                 "dom1_bad": bad_dom1, "phases": phase_stats(rows)}
    for case in EXPLORATORY:
        rows = p["trials"].get(case, [])
        entry = {"n": len(rows), "phases": phase_stats(rows),
                 "issue_rc": sorted({r.get("issue_rc") for r in rows if "issue_rc" in r}),
                 "poll_rc": sorted({r.get("poll_rc") for r in rows if "poll_rc" in r}),
                 "landed": sum(r.get("landed") == "1" for r in rows),
                 "first_poll_busy": sum(r.get("first_poll_busy") == "1" for r in rows)}
        report["exploratory"][case] = entry
        if any(r.get("dom1") != "1" for r in rows):
            reasons.append(f"{case}: DOM1 read-back mismatch")
    report["c6_complete"] = (p["done"] or {}).get("c6_complete")
    report["meta"] = meta
    report["errors"] = p["errors"]
    report["reasons"] = reasons
    report["verdict"] = "PASS" if not reasons else "FAIL"
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--json", type=Path, help="summary JSON path (default: next to the log)")
    a = ap.parse_args()
    rep = verify(a.log.read_text(errors="replace"))
    out = a.json or a.log.with_name("verify_summary.json")
    out.write_text(json.dumps(rep, indent=2) + "\n")
    for case, c in {**rep["cases"], **rep["exploratory"]}.items():
        print(f"{case} n={c['n']}")
        for phase, q in c["phases"].items():
            print(f"  {phase:28s} p50={q['p50']:>10} p90={q['p90']:>10} p99={q['p99']:>10}")
    for r in rep["reasons"]:
        print("FAIL:", r, file=sys.stderr)
    print(rep["verdict"])
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
