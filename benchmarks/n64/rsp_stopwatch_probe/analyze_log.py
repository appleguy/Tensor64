#!/usr/bin/env python3
"""Validate and summarize RSP stopwatch logs; Ares is not physical evidence."""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics as st

NAMES = {0: "baseline", 1: "early", 2: "hoist", 3: "empty"}
LENS = (64, 256, 1024)


def expected_sequence(fixture_count: int):
    """Exactly what the ROM emits, preserving paired-order/sequence validity."""
    for fixture in range(fixture_count):
        for i, tiles in enumerate(LENS):
            yield (fixture, 0, i, 3, tiles)
        for arm in (1, 2):
            for tiles in LENS:
                for trial, variant in enumerate((0, arm, arm, 0)):
                    yield (fixture, arm, trial, variant, tiles)


def analyze(path: Path, evidence: str = "ARES-EMU-v148; never MEASURED-PHYS") -> dict:
    if evidence not in ("ARES-EMU-v148; never MEASURED-PHYS",
                        "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED"):
        raise ValueError("invalid evidence label")
    lines = path.read_text().splitlines()
    digests = [s.split("=", 1)[1] for s in lines if s.startswith("ROM_SHA256=")]
    if len(digests) != 1 or not re.fullmatch(r"[0-9a-f]{64}", digests[0]):
        raise ValueError("missing or malformed ROM SHA256 attestation")
    rom = Path(__file__).with_name("rsp_stopwatch_probe.z64")
    if hashlib.sha256(rom.read_bytes()).hexdigest() != digests[0]:
        raise ValueError("stale emulator log: ROM digest differs")
    starts = [s for s in lines if s.startswith("T64RSP,START,")]
    if len(starts) != 1 or lines.count("T64RSP,DONE,ok=1") != 1:
        raise ValueError("missing/duplicate START or successful DONE marker")
    metadata = dict(p.split("=", 1) for p in starts[0].split(",")[2:])
    count = int(metadata["fixture_count"])
    if count != 4 or metadata["mode"] != "NO_DMA_IN_BODY":
        raise ValueError("unsupported version/fixture configuration")
    rows = []
    for line in lines:
        if not line.startswith("T64RSP,SAMPLE,"):
            continue
        fields = dict(p.split("=", 1) for p in line.split(",")[2:])
        row = {k: int(fields[k], 0) for k in (
            "fixture", "phase", "trial", "variant", "tiles", "ticks", "errors"
        )}
        row["hash"] = fields["hash"]
        if row["errors"] or row["ticks"] <= 0 or not re.fullmatch(r"[0-9a-f]{8}", row["hash"]):
            raise ValueError(f"invalid sample: {row}")
        rows.append(row)
    actual = [(r["fixture"], r["phase"], r["trial"], r["variant"], r["tiles"])
              for r in rows]
    expected = list(expected_sequence(count))
    if actual != expected:
        raise ValueError(f"incomplete, duplicate or out-of-order ABBA: "
                         f"got={len(actual)}, expected={len(expected)}")
    by_fixture = defaultdict(set)
    for row in rows:
        if row["variant"] != 3:
            by_fixture[row["fixture"]].add(row["hash"])
    if any(len(by_fixture[f]) != 1 for f in range(count)):
        raise ValueError("same fixture yielded inconsistent variant output hashes")

    groups = defaultdict(list)
    for row in rows:
        groups[(row["variant"], row["tiles"])].append(row["ticks"])
    medians = {name: {str(t): round(st.median(groups[(vid, t)]), 2) for t in LENS}
               for vid, name in NAMES.items()}
    slopes = {name: round((medians[name]["1024"] - medians[name]["64"]) / 960, 5)
              for name in NAMES.values()}
    # CPU Count nominal 46.875MHz, RSP nominal 62.5MHz. These are emulator
    # WALL-time equivalents including setup, not active issue-cycle counts.
    rsp_equiv = {name: round(slope * (4 / 3), 5) for name, slope in slopes.items()}
    paired = {}
    for vid in (1, 2):
        differences = []
        for fixture in range(count):
            for length in LENS:
                values = {r["trial"]: r["ticks"] for r in rows
                          if r["fixture"] == fixture and r["phase"] == vid
                          and r["tiles"] == length}
                if set(values) != {0, 1, 2, 3}:
                    raise ValueError(f"missing paired trials: {fixture=} {length=}")
                differences.append({
                    "fixture": fixture,
                    "length": length,
                    "candidate_minus_baseline_count_ticks":
                        round((values[1] + values[2] - values[0] - values[3]) / 2, 2),
                })
        paired[NAMES[vid]] = differences
    return {
        "evidence": evidence,
        "rom_sha256": digests[0],
        "samples": len(rows),
        "errors": 0,
        "fixtures": count,
        "oracle_output_hash_by_fixture": {
            str(f): next(iter(by_fixture[f])) for f in range(count)
        },
        "medians_cpu_count_ticks": medians,
        "slopes_cpu_count_ticks_per_2048mac_tile": slopes,
        "slope_nominal_rsp_equiv_clocks_per_tile_INCLUDES_outer_setup": rsp_equiv,
        "paired_candidate_minus_baseline_cpu_count_ticks": paired,
        "warnings": [
            "CP0 Count wall is not an active RSP issue counter",
            "Each 2048-MAC tile also repeats fixture reset/preload/output store; "
            "the empty-loop slope can bound setup overhead but does not prove "
            "which RSP hazards consume specific clocks",
            ("Ares is an emulator, not hardware timing evidence" if
             evidence.startswith("ARES-") else
             "Physical console USB capture; unreviewed until raw Count clocks, "
             "ROM identity, sample integrity, and console metadata are audited"),
        ],
    }


if __name__ == "__main__":
    print(json.dumps(analyze(Path(__file__).with_name("ares_run.log")), indent=2))
