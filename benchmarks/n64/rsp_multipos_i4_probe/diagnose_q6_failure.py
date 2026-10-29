#!/usr/bin/env python3
"""Forensic summary of incomplete Q6 USB logs; never upgrades evidence status.

Unlike analyze_q6_log.py, this tool deliberately accepts incomplete captures so
that observed failure and repeat-instability patterns can be localized. It does
not validate runner receipts, claim a successful run, or alter the input file.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys


def _fields(line: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in line.split(",")[2:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        result[key] = value
    return result


def diagnose(raw: bytes) -> dict:
    """Classify guest-reported invariants while preserving incomplete status."""
    digest = hashlib.sha256(raw).hexdigest()
    try:
        lines = raw.decode("utf-8", errors="strict").splitlines()
    except UnicodeError as exc:
        raise ValueError(f"capture is not valid UTF-8: {exc}") from exc

    starts = [line for line in lines if line.startswith("T64MPQ,START,")]
    dones = [line for line in lines if line.startswith("T64MPQ,DONE,")]
    if len(starts) != 1:
        raise ValueError(f"expected one Q6 START record, found {len(starts)}")

    start = _fields(starts[0])
    rows: dict[tuple[int, int, str], list[dict]] = defaultdict(list)
    for line_number, line in enumerate(lines, 1):
        if not line.startswith("T64MPQ,SAMPLE,"):
            continue
        fields = _fields(line)
        try:
            fixture = int(fields["fixture"], 0)
            m = int(fields["m"], 0)
            trial = int(fields["trial"], 0)
            errors = int(fields["errors"], 0)
            ticks = int(fields["ticks"], 0)
            commands = int(fields["commands"], 0)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"malformed SAMPLE record on line {line_number}") from exc
        schedule = fields.get("schedule", "")
        output_hash = fields.get("hash", "")
        if (fixture < 0 or m not in (1, 2, 4, 8) or trial < 0 or
                schedule not in ("A", "S", "N") or errors < 0 or ticks <= 0 or
                commands != 8 or not re.fullmatch(r"[0-9a-fA-F]{8}", output_hash)):
            raise ValueError(f"invalid SAMPLE values on line {line_number}: {fields}")
        rows[(fixture, m, schedule)].append({
            "trial": trial,
            "errors": errors,
            "ticks": ticks,
            "hash": output_hash.lower(),
            "line": line_number,
        })

    if not rows:
        raise ValueError("capture contains no Q6 SAMPLE records")

    groups = []
    for (fixture, m, schedule), samples in sorted(rows.items()):
        hashes = sorted({sample["hash"] for sample in samples})
        error_counts = sorted({sample["errors"] for sample in samples})
        groups.append({
            "fixture": fixture,
            "m": m,
            "schedule": schedule,
            "sample_count": len(samples),
            "trial_ids": [sample["trial"] for sample in samples],
            "error_counts": error_counts,
            "distinct_output_hashes": hashes,
            "repeat_hash_stable": len(hashes) == 1,
            "all_samples_error_free": all(sample["errors"] == 0 for sample in samples),
        })

    by_fixture_m: dict[tuple[int, int], dict[str, dict]] = defaultdict(dict)
    for group in groups:
        by_fixture_m[(group["fixture"], group["m"])][group["schedule"]] = group

    invariants = []
    for (fixture, m), schedules in sorted(by_fixture_m.items()):
        n_group = schedules.get("N")
        if n_group:
            if n_group["all_samples_error_free"] and n_group["repeat_hash_stable"]:
                invariants.append({"fixture": fixture, "m": m, "class": "N_STABLE_CONTROL"})
            else:
                invariants.append({"fixture": fixture, "m": m, "class": "N_CONTROL_ANOMALY"})

        for schedule in ("A", "S"):
            group = schedules.get(schedule)
            if not group:
                continue
            if not group["all_samples_error_free"]:
                invariants.append({
                    "fixture": fixture, "m": m, "schedule": schedule,
                    "class": "AS_ORACLE_MISMATCH", "error_counts": group["error_counts"],
                })
            if not group["repeat_hash_stable"]:
                invariants.append({
                    "fixture": fixture, "m": m, "schedule": schedule,
                    "class": "AS_REPEAT_HASH_INSTABILITY",
                    "distinct_hash_count": len(group["distinct_output_hashes"]),
                })

        a_group, s_group = schedules.get("A"), schedules.get("S")
        if a_group and s_group and a_group["distinct_output_hashes"] != s_group["distinct_output_hashes"]:
            invariants.append({
                "fixture": fixture, "m": m, "class": "AS_SCHEDULE_HASH_DIVERGENCE",
            })

    done = _fields(dones[0]) if len(dones) == 1 else None
    observed_count = sum(len(group) for group in rows.values())
    done_count = int(done["samples"], 0) if done and done.get("samples", "").isdigit() else None
    complete = bool(done and done.get("ok") == "1" and done_count == observed_count)
    return {
        "evidence_class": "PHYS_RAW_CAPTURE_FORENSIC_ONLY",
        "acceptance_status": "COMPLETE" if complete else "INCOMPLETE_OR_FAILED",
        "raw_sha256": digest,
        "raw_size_bytes": len(raw),
        "start": start,
        "observed_sample_count": observed_count,
        "done": done,
        "done_sample_count_matches_observed": done_count == observed_count if done_count is not None else False,
        "groups": groups,
        "invariants": invariants,
        "limitations": [
            "SAMPLE errors are guest-reported comparisons, not independently recomputed by this parser.",
            "A/S sample and hash patterns localize a numerical path but do not identify a specific RSP instruction.",
            "This forensic result cannot satisfy the strict capture verifier or establish performance.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="existing raw USB capture; read only")
    args = parser.parse_args(argv)
    try:
        result = diagnose(args.capture.read_bytes())
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
