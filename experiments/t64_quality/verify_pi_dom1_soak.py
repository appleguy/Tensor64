#!/usr/bin/env python3
"""Strict verifier for pi_dom1_soak_probe logs (PI_SWEEP_META / PI_SWEEP / PI_SWEEP_DONE).

Candidate-config errors are DATA (reported, not a verifier failure); controls must be clean.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

TPS = 46_875_000
CONFIG_BYTES = 33_554_432
CTL = (5, 5, 15, 1)
CAN = (5, 4, 15, 0)
# (timing tuple, dma_bytes, start_off, load): mirrors g_configs in benchmarks/n64/pi_dom1_soak_probe/main.c
_VARIANTS = [(65536, 0), (4096, 0), (16384, 0), (262144, 0), (65536, 2), (65536, 4),
             (65536, 6), (16384, 2), (4096, 6), (65536, 0)]
EXPECTED = [(CTL, 65536, 0, 0)]
for _sz, _off in _VARIANTS:
    EXPECTED += [(CAN, _sz, _off, 0), (CTL, _sz, _off, 0)]
for _sz, _off, _ld in [(65536, 0, 1), (65536, 0, 2), (65536, 0, 3), (16384, 4, 3)]:
    EXPECTED += [(CAN, _sz, _off, _ld), (CTL, _sz, _off, _ld)]

# Headroom set H (mirrors the T64_SOAK_HEADROOM table in main.c): (timing, dma_bytes, start_off, load)
_H = [CTL] + [(5, 4, g, 0) for g in (15, 14, 13, 12)] + [CTL] + [(5, 4, g, 0) for g in (11, 10, 9, 8)] + [CTL] \
    + [(5, 4, g, 0) for g in (7, 6, 5, 4)] + [CTL, (5, 3, 15, 0), (4, 4, 15, 0), (3, 4, 15, 0), (5, 4, 15, 0), CTL]
EXPECTED_H = [(t, 65536, 0, 0) for t in _H]

LINE_RE = re.compile(r"T64BENCH,(PI_SWEEP_META|PI_SWEEP|PI_SWEEP_DONE),(.*)")


def _kv(rest: str) -> dict[str, str]:
    return dict(p.split("=", 1) for p in rest.strip().split(",") if "=" in p)


def verify(text: str) -> dict[str, Any]:
    meta = done = None
    rows: list[dict[str, str]] = []
    for line in text.splitlines():
        m = LINE_RE.search(line)
        if not m:
            continue
        kv = _kv(m.group(2))
        if m.group(1) == "PI_SWEEP_META":
            meta = kv
        elif m.group(1) == "PI_SWEEP_DONE":
            done = kv
        else:
            rows.append(kv)
    reasons: list[str] = []
    if meta is None:
        reasons.append("missing PI_SWEEP_META")
    elif meta.get("set") not in ("S", "H"):
        reasons.append(f"unexpected set {meta.get('set')!r}")
    expected = EXPECTED_H if meta and meta.get("set") == "H" else EXPECTED
    if done is None:
        reasons.append("missing PI_SWEEP_DONE")
    else:
        if done.get("pass") != "1":
            reasons.append(f"PI_SWEEP_DONE pass={done.get('pass')!r}")
        if done.get("dom1_bad") != "0":
            reasons.append(f"dom1_bad={done.get('dom1_bad')!r}")
    if len(rows) != len(expected):
        reasons.append(f"config count {len(rows)} != {len(expected)}")
    out_rows = []
    for i, r in enumerate(rows):
        try:
            tup = (int(r["lat"]), int(r["pwd"]), int(r["pgs"]), int(r["rls"]))
            sz, off, load = int(r["dma_bytes"]), int(r["start_off"]), int(r["load"])
            dmas, nbytes = int(r["dmas"]), int(r["bytes"])
            ticks = int(r["ticks_total"])
            bad, tmo, rb = int(r["bad_words"]), int(r["timeouts"]), int(r["readback_ok"])
        except (KeyError, ValueError) as e:
            reasons.append(f"config {i} parse error: {e!r}")
            continue
        if i < len(expected) and (tup, sz, off, load) != expected[i]:
            reasons.append(f"config {i} expected {expected[i]}, got {(tup, sz, off, load)}")
        if dmas * sz != CONFIG_BYTES or nbytes != CONFIG_BYTES:
            reasons.append(f"config {i} dmas*dma_bytes={dmas * sz}, bytes={nbytes} != {CONFIG_BYTES}")
        if rb != 1:
            reasons.append(f"config {i} readback_ok={rb}")
        is_ctl = tup == CTL
        if is_ctl and (bad or tmo):
            reasons.append(f"control config {i} bad_words={bad} timeouts={tmo}")
        out_rows.append({"cfg": i, "timing": tup, "dma_bytes": sz, "start_off": off, "load": load, "bad_words": bad,
                         "timeouts": tmo, "mb_s": round(nbytes * TPS / ticks / 1e6, 3) if ticks else 0.0,
                         "ticks_max": int(r.get("ticks_max", 0)), "control": is_ctl})
    return {"verdict": "PASS" if not reasons else "FAIL", "reasons": reasons, "meta": meta,
            "done": done, "configs": out_rows}


if __name__ == "__main__":
    rep = verify(Path(sys.argv[1]).read_text(errors="replace"))
    print(rep["verdict"], rep["reasons"])
    for c in rep["configs"]:
        print(c)
    raise SystemExit(0 if rep["verdict"] == "PASS" else 1)
