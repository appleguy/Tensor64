#!/usr/bin/env python3
"""Strictly validate paired RSP multi-position probe captures."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics

MS = (1, 2, 4, 8)
REPEATS = (64, 256, 1024)
ABBA = (0, 1, 1, 0)
NAMES = {0: "decode_per_position", 1: "share_decoded_weights"}


def expected_sequence():
    for fixture in range(4):
        for m in MS:
            for repeats in REPEATS:
                for trial, reuse in enumerate(ABBA):
                    yield fixture, m, repeats, reuse, trial


def _parse_fields(line: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in line.split(",")[2:])


def analyze(path: Path, *, rom: Path, evidence: str) -> dict:
    if evidence not in ("EMU", "PHYS"):
        raise ValueError("evidence must be EMU or PHYS")
    lines = path.read_text(errors="strict").splitlines()
    expected_sha = hashlib.sha256(rom.read_bytes()).hexdigest()
    digests = [line.split("=", 1)[1] for line in lines if line.startswith("ROM_SHA256=")]
    if digests != [expected_sha]:
        raise ValueError("capture ROM SHA-256 is missing, duplicated, or stale")

    starts = [line for line in lines if line.startswith("T64MP,START,")]
    done = f"T64MP,DONE,ok=1"
    if len(starts) != 1 or lines.count(done) != 1:
        raise ValueError("capture must contain one START and one successful DONE marker")
    metadata = _parse_fields(starts[0])
    if (metadata.get("fixture_count") != "4" or metadata.get("rows") != "32" or
            metadata.get("columns") != "64" or metadata.get("mode") != "NO_DMA_IN_BODY"):
        raise ValueError(f"unsupported probe metadata: {metadata}")

    rows = []
    for line in lines:
        if not line.startswith("T64MP,SAMPLE,"):
            continue
        f = _parse_fields(line)
        row = {name: int(f[name], 0) for name in
               ("fixture", "phase", "trial", "m", "reuse", "repeats", "ticks", "errors")}
        row["hash"] = f["hash"]
        if (row["ticks"] <= 0 or row["errors"] != 0 or
                row["phase"] != row["reuse"] or row["reuse"] not in NAMES or
                not re.fullmatch(r"[0-9a-f]{8}", row["hash"])):
            raise ValueError(f"invalid sample: {row}")
        rows.append(row)

    actual = [(r["fixture"], r["m"], r["repeats"], r["reuse"], r["trial"]) for r in rows]
    expected = list(expected_sequence())
    if actual != expected:
        raise ValueError(f"incomplete, duplicate, or out-of-order ABBA: {len(rows)} != {len(expected)}")

    hashes = defaultdict(set)
    for row in rows:
        hashes[(row["fixture"], row["m"], row["repeats"])].add(row["hash"])
    if any(len(values) != 1 for values in hashes.values()):
        raise ValueError("control/reuse output hashes differ within a fixture and M")

    values = defaultdict(list)
    for row in rows:
        values[(row["fixture"], row["m"], row["reuse"], row["repeats"])].append(row["ticks"])
    medians = {key: statistics.median(ticks) for key, ticks in values.items()}
    per_fixture = {}
    for fixture in range(4):
        for m in MS:
            for reuse in (0, 1):
                low = medians[(fixture, m, reuse, REPEATS[0])]
                high = medians[(fixture, m, reuse, REPEATS[-1])]
                slope = (high - low) / (REPEATS[-1] - REPEATS[0])
                per_fixture.setdefault(str(m), {}).setdefault(str(fixture), {})[
                    NAMES[reuse]
                ] = {
                    "count_ticks_per_32x64_tile": round(slope, 5),
                    "count_ticks_per_position": round(slope / m, 5),
                }
            per_fixture[str(m)][str(fixture)]["reuse_savings_count_ticks_per_position"] = round(
                per_fixture[str(m)][str(fixture)]["decode_per_position"]["count_ticks_per_position"] -
                per_fixture[str(m)][str(fixture)]["share_decoded_weights"]["count_ticks_per_position"], 5)

    aggregate = {}
    for m in MS:
        aggregate[str(m)] = {}
        for mode, name in NAMES.items():
            samples = [per_fixture[str(m)][str(f)][name]["count_ticks_per_position"] for f in range(4)]
            aggregate[str(m)][name] = round(statistics.median(samples), 5)
        aggregate[str(m)]["reuse_savings_count_ticks_per_position"] = round(
            aggregate[str(m)]["decode_per_position"] -
            aggregate[str(m)]["share_decoded_weights"], 5)

    return {
        "evidence": evidence,
        "rom_sha256": expected_sha,
        "sample_count": len(rows),
        "fixtures": 4,
        "abba": list(ABBA),
        "output_hashes_match_control_and_reuse": True,
        "all_oracle_errors": 0,
        "scope": "CPU CP0 Count wall; rsp_load and DMEM transfer outside interval; no DMA in body",
        "per_fixture_count_ticks_per_position": per_fixture,
        "median_count_ticks_per_position_by_M": aggregate,
        "warnings": [
            "CP0 Count wall includes rsp_run_async/rsp_wait software overhead; it is not an RSP issue-cycle counter",
            "per-position slopes include per-tile output zeroing and final correction/scale work",
            "EMU values describe Ares v148 only; they are not physical-console timing",
        ] if evidence == "EMU" else [
            "CP0 Count wall includes rsp_run_async/rsp_wait software overhead; it is not an RSP issue-cycle counter",
            "per-position slopes include per-tile output zeroing and final correction/scale work",
            "physical timing evidence is valid only with the raw capture, ROM identity, and SC64 session provenance",
        ],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("--rom", type=Path, default=Path(__file__).with_name("rsp_multipos_i4_probe.z64"))
    parser.add_argument("--evidence", choices=("EMU", "PHYS"), required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.capture, rom=args.rom, evidence=args.evidence), indent=2))
