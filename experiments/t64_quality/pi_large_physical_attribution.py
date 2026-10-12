#!/usr/bin/env python3
"""Strictly attribute the real N64 pi_large latency rows to their built ROM.

The throughput of this segmented path is NOT the entire SC64 PI bus
frontier and MUST NOT be treated as sustained model decoding speed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

EXPECTED_ID = "t64rom1:e5f8a7298296d079239e3bdb"
EXPECTED_ROM_SHA256 = "33f6ad780f2cbbc68fcc2f7a9548e441fb89c6ce2bc090020f88fb9730e9823b"
COUNT_HZ = 46_875_000.0
SIZES = (16384, 65536, 221184, 262144)


def parse_attrs(line: str) -> dict[str, str]:
    attrs = {}
    for term in line.split(",")[2:]:
        k, sep, v = term.partition("=")
        if not sep or k in attrs:
            raise ValueError("malformed/repeated PI timing attribute")
        attrs[k] = v
    return attrs


def analyze(folder: Path, *, expected_id: str = EXPECTED_ID,
            expected_sha256: str = EXPECTED_ROM_SHA256,
            required_profile: tuple[int, int, int, int] | None = None,
            required_source_mod64k: int | None = None) -> dict:
    folder = Path(folder)
    meta = json.loads((folder / "capture.json").read_text())
    assoc = meta.get("rom_telemetry_association", {})
    if not (assoc.get("verified") is True
            and assoc.get("status") == "verified"
            and assoc.get("method") == "embedded-rom-build-id-v1"
            and assoc.get("rom_build_id") == expected_id
            and meta.get("rom_sha256") == expected_sha256
            and meta.get("telemetry_validation") == "validated-complete"
            and meta.get("save_size") == 32768):
        raise ValueError("PI capture is not attributable to expected ROM")
    rows = (folder / "telemetry.txt").read_text().splitlines()
    if f"META,rom_build_id={expected_id}" not in rows:
        raise ValueError("guest ROM build ID not logged")
    if not any(r.startswith("META,schema=17,kind=cost_primitives,")
               and "cost_primitive_scope=pi_large" in r for r in rows):
        raise ValueError("PI-large schema 17 scope absent")
    if "STATUS,cost_primitives,passed" not in rows or "T64BENCH,COST_PRIMITIVES_DONE,1" not in rows:
        raise ValueError("PI benchmark incomplete")
    if required_profile is not None:
        wanted = dict(zip(("actual_lat","actual_pwd","actual_pgs","actual_rls"),
                          required_profile))
        lines = [r for r in rows if r.startswith("T64BENCH,PI_PROFILE,")]
        if len(lines) != 1:
            raise ValueError("missing or repeated PI profile marker")
        attrs = parse_attrs(lines[0])
        if attrs.get("apply") != "passed" or any(int(attrs[k]) != v for k, v in wanted.items()):
            raise ValueError("actual PI profile mismatch")
    if required_source_mod64k is not None:
        lines = [r for r in rows if r.startswith("T64BENCH,PI_MATCHED_SOURCE,")]
        if len(lines) != 1 or int(parse_attrs(lines[0])["mod64k"]) != required_source_mod64k:
            raise ValueError("matching cart source origin was not confirmed")
    measures = {}
    verified = set()
    for row in rows:
        is_verify = row.startswith("T64BENCH,COST_PRIMITIVE_VERIFY,event_kind=PI_SLAB_FETCH,")
        is_cost = row.startswith("T64BENCH,COST_PRIMITIVE,event_kind=PI_SLAB_FETCH,")
        if not (is_verify or is_cost):
            continue
        r = parse_attrs(row)
        size = int(r["feature_value"])
        alignment = int(r["rdram_mod_16"])
        sample = int(r["sample"])
        key = (size, alignment, sample)
        if is_cost and required_source_mod64k is not None and int(r["source_mod_64k"]) != required_source_mod64k:
            raise ValueError("PI source alignment drift")
        if size not in SIZES or alignment not in (0, 8) or sample not in range(3):
            raise ValueError(f"invalid PI sample key {key}")
        if is_verify:
            if key in verified or r["match"] != "1" or r["guard_ok"] != "1" or r["expected_signature"] != r["observed_signature"]:
                raise ValueError(f"PI signature/guard mismatch or duplicate {key}")
            verified.add(key)
        else:
            if key in measures or r["duration_semantics"] != "pi_chunk_sequence_issue_to_observed_completion" or r["work_boundary"] != "pi_dma_to_rdram":
                raise ValueError(f"PI measurement malformed/duplicate {key}")
            lower, upper = int(r["duration_lower_ticks"]), int(r["duration_upper_ticks"])
            if lower <= 0 or upper < lower:
                raise ValueError("invalid PI interval")
            measures[key] = lower
    expected = {(n, al, sample) for n in SIZES for al in (0, 8) for sample in range(3)}
    if set(measures) != expected or verified != expected:
        raise ValueError(f"missing PI measurement/verification rows {len(measures)}/{len(verified)}")
    out = {}
    for bytes_count in SIZES:
        samples = [measures[bytes_count, al, i] for al in (0, 8) for i in range(3)]
        center = median(samples)
        out[str(bytes_count)] = {
            "samples": len(samples),
            "median_ticks": center,
            "median_ms_nominal_count_clock": 1000.0 * center / COUNT_HZ,
            "min_ms_nominal_count_clock": 1000.0 * min(samples) / COUNT_HZ,
            "max_ms_nominal_count_clock": 1000.0 * max(samples) / COUNT_HZ,
            "rate_decimal_MBps": bytes_count * COUNT_HZ / (center * 1e6),
            "transfers_verified": len(samples),
        }
    return {
        "classification": "PHYSICAL_PI_LARGE_VERIFIED_ROM_ATTRIBUTION_SEGMENTED_STREAMING_PRIMITIVE",
        "rom_build_id": expected_id,
        "rom_sha256": expected_sha256,
        "actual_pi_profile": list(required_profile) if required_profile is not None else None,
        "matched_source_mod64k": required_source_mod64k,
        "sram_sha256": meta["save_sha256"],
        "telemetry_sha256": meta["telemetry_sha256"],
        "capture_date": meta["captured_at"],
        "profile": "physical_N64_Expansion_Pak_SC64v2.20.2",
        "valid_matched_guard_signature_samples": len(verified),
        "results": out,
        "limits": [
            "This PI chunk-sequence primitive at this source alignment is not an optimized PI transfer frontier",
            "The CPU/RSP model, all actual neural weights, Engram SD reads and contention are absent",
            "One independent attributable physical capture; prior unattributed SRAM cannot corroborate ROM identity",
            "No generated tokens/s can be inferred from PI-only transfer measurements",
        ],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-id", default=EXPECTED_ID)
    p.add_argument("--expected-sha256", default=EXPECTED_ROM_SHA256)
    p.add_argument("--profile", help="verified lat,pwd,pgs,rls")
    p.add_argument("--source-mod64k", type=int)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    actual_profile = tuple(int(n) for n in a.profile.split(",")) if a.profile else None
    if actual_profile is not None and len(actual_profile) != 4:
        p.error("profile must contain exactly four register numbers")
    report = analyze(a.capture, expected_id=a.expected_id,
                     expected_sha256=a.expected_sha256,
                     required_profile=actual_profile,
                     required_source_mod64k=a.source_mod64k)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: v["rate_decimal_MBps"] for k, v in report["results"].items()}, indent=2))


if __name__ == "__main__":
    main()
