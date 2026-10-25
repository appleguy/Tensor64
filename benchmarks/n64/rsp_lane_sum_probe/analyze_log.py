#!/usr/bin/env python3
"""Validate and summarize RSP lane-sum stopwatch logs (fail closed). Ares is not physical evidence.

Checks per capture: ROM digest attestation, exact ABBA sample order, per-fixture identical output hash for baseline/merged/sig,
signature bytes equal to the independent Python reference (sigref.py) for the sig variant and all-zero for the others.
Also derives the registered metric (see docs/research_notes/2026-10-24_rsp_lane_sum_kernel_prediction_v1.md): paired slope
difference vs baseline in RSP clk/tile (CPU Count ticks x 4/3), 95% CI (t, df 3), and the registered verdict."""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as st
import sys

import sigref

NAMES = {0: "baseline", 1: "merged", 2: "sig", 3: "empty"}
LENS = (64, 256, 1024)
T95_DF3 = 3.182
PIPE_DELTA = {"merged": 0.0, "sig": 64.0}
ZERO_SIG = "0" * 96
LABELS = ("ARES-EMU-v148; never MEASURED-PHYS", "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED")


def expected_sequence(fixture_count: int):
    """Exactly what the ROM emits, preserving paired-order/sequence validity."""
    for fixture in range(fixture_count):
        for i, tiles in enumerate(LENS):
            yield (fixture, 0, i, 3, tiles)
        for arm in (1, 2):
            for tiles in LENS:
                for trial, variant in enumerate((0, arm, arm, 0)):
                    yield (fixture, arm, trial, variant, tiles)


def verdict_sig(delta_clk: float) -> str:
    if delta_clk < 56.0:
        return "CHEAPER_THAN_PIPE (registered: below 56 clk/tile)"
    if delta_clk > 72.0:
        return "DEARER_THAN_PIPE (registered: above 72 clk/tile)"
    return "WITHIN_PREDICTION (registered: 56..72 clk/tile around Pipe +64)"


def verdict_merged(delta_clk: float) -> str:
    return "WITHIN_PREDICTION (registered: +/-2 clk/tile around Pipe 0)" if abs(delta_clk) <= 2.0 else "OUTSIDE_PREDICTION"


def analyze(path: Path, evidence: str = LABELS[0], rom: Path | None = None) -> dict:
    if evidence not in LABELS:
        raise ValueError("invalid evidence label")
    lines = path.read_text().splitlines()
    digests = [s.split("=", 1)[1] for s in lines if s.startswith("ROM_SHA256=")]
    if len(digests) != 1 or not re.fullmatch(r"[0-9a-f]{64}", digests[0]):
        raise ValueError("missing or malformed ROM SHA256 attestation")
    rom = rom or Path(__file__).with_name("rsp_lane_sum_probe.z64")
    if hashlib.sha256(rom.read_bytes()).hexdigest() != digests[0]:
        raise ValueError("stale log: ROM digest differs")
    starts = [s for s in lines if s.startswith("T64LSUM,START,")]
    if len(starts) != 1 or lines.count("T64LSUM,DONE,ok=1") != 1:
        raise ValueError("missing/duplicate START or successful DONE marker")
    metadata = dict(p.split("=", 1) for p in starts[0].split(",")[2:])
    count = int(metadata["fixture_count"])
    if count != 4 or metadata["mode"] != "NO_DMA_IN_BODY":
        raise ValueError("unsupported version/fixture configuration")
    rows = []
    for line in lines:
        if not line.startswith("T64LSUM,SAMPLE,"):
            continue
        fields = dict(p.split("=", 1) for p in line.split(",")[2:])
        row = {k: int(fields[k], 0) for k in ("fixture", "phase", "trial", "variant", "tiles", "ticks", "errors")}
        row["hash"] = fields["hash"]
        row["sig"] = fields["sig"]
        if row["errors"] or row["ticks"] <= 0 or not re.fullmatch(r"[0-9a-f]{8}", row["hash"]) or not re.fullmatch(r"[0-9a-f]{96}", row["sig"]):
            raise ValueError(f"invalid sample: {row}")
        rows.append(row)
    actual = [(r["fixture"], r["phase"], r["trial"], r["variant"], r["tiles"]) for r in rows]
    expected = list(expected_sequence(count))
    if actual != expected:
        raise ValueError(f"incomplete, duplicate or out-of-order ABBA: got={len(actual)}, expected={len(expected)}")
    by_fixture = defaultdict(set)
    for row in rows:
        if row["variant"] != 3:
            by_fixture[row["fixture"]].add(row["hash"])
        want = sigref.signature_hex(row["fixture"]) if row["variant"] == 2 else ZERO_SIG
        if row["sig"] != want:
            raise ValueError(f"signature differs from the independent Python reference: {row}")
    if any(len(by_fixture[f]) != 1 for f in range(count)):
        raise ValueError("same fixture yielded inconsistent variant output hashes")

    groups = defaultdict(list)
    for row in rows:
        groups[(row["variant"], row["tiles"])].append(row["ticks"])
    medians = {name: {str(t): round(st.median(groups[(vid, t)]), 2) for t in LENS} for vid, name in NAMES.items()}

    def slope(fixture: int, vid: int) -> float:
        m = {t: st.median([r["ticks"] for r in rows if r["fixture"] == fixture and r["variant"] == vid and r["tiles"] == t])
             for t in (64, 1024)}
        return (m[1024] - m[64]) / 960

    per_fixture = {name: [round(slope(f, vid), 5) for f in range(count)] for vid, name in NAMES.items()}
    mean_slope = {name: round(st.mean(v), 5) for name, v in per_fixture.items()}
    rsp_equiv = {name: round(s * 4 / 3, 4) for name, s in mean_slope.items()}
    paired = {}
    for vid in (1, 2):
        d = [slope(f, vid) - slope(f, 0) for f in range(count)]
        mean, sd = st.mean(d), st.stdev(d)
        half = T95_DF3 * sd / math.sqrt(count)
        name = NAMES[vid]
        clk = mean * 4 / 3
        paired[name] = {"per_fixture_ticks_per_tile": [round(x, 4) for x in d],
                        "mean_ticks_per_tile": round(mean, 4), "ci95_halfwidth_ticks": round(half, 4),
                        "mean_rsp_clk_per_tile": round(clk, 3), "ci95_halfwidth_rsp_clk": round(half * 4 / 3, 3),
                        "pipe_predicted_clk_per_tile": PIPE_DELTA[name],
                        "registered_verdict": (verdict_sig if vid == 2 else verdict_merged)(clk)}
    g = defaultdict(dict)
    for r in rows:
        if r["phase"] > 0:
            g[(r["fixture"], r["phase"], r["tiles"])][r["trial"]] = r["ticks"]
    abba = {}
    for arm in (1, 2):
        for tiles in LENS:
            aa = [g[(f, arm, tiles)][3] - g[(f, arm, tiles)][0] for f in range(count)]
            abba[f"{NAMES[arm]}_tiles{tiles}"] = {
                "A_last_minus_A_first_ticks": aa,
                "A_drift_rel": round(st.mean([abs(x) for x in aa]) / st.mean([g[(f, arm, tiles)][0] for f in range(count)]), 6)}
    return {
        "evidence": evidence, "rom_sha256": digests[0], "samples": len(rows), "errors": 0, "fixtures": count,
        "oracle_output_hash_by_fixture": {str(f): next(iter(by_fixture[f])) for f in range(count)},
        "signature_hex_by_fixture_python_reference": {str(f): sigref.signature_hex(f) for f in range(count)},
        "medians_cpu_count_ticks": medians,
        "slope_ticks_per_tile_by_fixture": per_fixture,
        "slope_ticks_per_tile_mean": mean_slope,
        "slope_rsp_equiv_clk_per_tile_INCLUDES_outer_setup": rsp_equiv,
        "paired_candidate_minus_baseline": paired,
        "warnings": [
            "CP0 Count wall is not an active RSP issue counter; the sig minus baseline difference cancels the shared harness setup",
            ("Ares is an emulator, not hardware timing evidence" if evidence.startswith("ARES-") else
             "Physical console USB capture; unreviewed until raw Count clocks, ROM identity, sample integrity and console metadata are audited"),
        ],
    }


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("ares_run.log")
    label = LABELS[1] if len(sys.argv) > 2 and sys.argv[2] == "phys" else LABELS[0]
    print(json.dumps(analyze(src, label), indent=2))
