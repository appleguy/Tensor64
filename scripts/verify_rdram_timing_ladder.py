#!/usr/bin/env python3
"""Strict offline verifier for the Pak and RI_REFRESH timing-ladder records."""

from __future__ import annotations

import argparse
import json
import re
import zlib
from pathlib import Path

PREFIX = "T64LADDER,"
ROM_MARKER = "t64_rdram_timing_ladder_probe_v1"


def _bitswap5(value: int) -> int:
    return sum(((value >> bit) & 1) << (4 - bit) for bit in range(5))


def _ras_word(precharge: int, sense: int, imp_restore: int, exp_restore: int) -> str:
    """RAS word as the ROM's ras_make builds it: each 5-bit field bit-reversed, one field per byte."""
    fields = (precharge, sense, imp_restore, exp_restore)
    return f"{sum(_bitswap5(value) << (8 * index) for index, value in enumerate(fields)):08x}"


RAS_BOOT = _ras_word(1, 7, 10, 4)
RAS_CANDIDATE = _ras_word(1, 8, 10, 4)
RAS_CHIP2_TIGHT = _ras_word(1, 1, 1, 1)
assert RAS_BOOT == "040a1c10"
assert RAS_CHIP2_TIGHT == "10101010"
REFRESH_MASK = 0x00010000
CHIPS = (0, 2, 4, 6)
METRICS = ("row_hit", "row_miss", "sequential_fill", "pi64k", "sp64k", "pi_sp_concurrent")


def fields(line: str) -> tuple[str, dict[str, str]]:
    parts = line.split(",")
    tag = parts[1] if len(parts) > 1 else ""
    result = {}
    for item in parts[2:]:
        if "=" in item:
            key, value = item.split("=", 1)
            result[key] = value
    return tag, result


def verify_bytes(data: bytes, profile: str) -> dict:
    errors: list[str] = []
    records: dict[str, list[dict[str, str]]] = {}
    included: list[bytes] = []
    done_rows: list[dict[str, str]] = []
    start_rows: list[dict[str, str]] = []
    framing_bad = False
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return {"schema": "t64_rdram_timing_ladder_strict_v1", "passed": False,
                "errors": [f"capture is not UTF-8: {exc}"]}

    for raw in text.splitlines(keepends=True):
        # The USB stream may include host timestamps before the guest record.
        body = raw.split(" ", 1)[1] if " " in raw else raw
        if not body.startswith(PREFIX):
            continue
        if not body.endswith("\n") or body.endswith("\r\n") or body.count("\n") != 1:
            framing_bad = True
        clean = body[:-1] if body.endswith("\n") else body
        tag, row = fields(clean)
        if tag == "DONE":
            done_rows.append(row)
            continue
        if tag == "AUX_IDLE":
            continue
        included.append((clean + "\n").encode("utf-8"))
        records.setdefault(tag, []).append(row)
        if tag == "START":
            start_rows.append(row)

    if framing_bad:
        errors.append("malformed record newline framing")
    if len(start_rows) != 1:
        errors.append(f"expected one START record, found {len(start_rows)}")
    if len(done_rows) != 1:
        errors.append(f"expected one strict DONE record, found {len(done_rows)}")
    if len(done_rows) == 1:
        done = done_rows[0]
        if done.get("status") != "passed":
            errors.append(f"DONE status is {done.get('status', 'missing')}")
        try:
            count = int(done.get("lines", "-1"))
        except ValueError:
            count = -1
        if count != len(included):
            errors.append(f"DONE line count {done.get('lines', 'missing')} != {len(included)}")
        crc = zlib.crc32(b"".join(included)) & 0xFFFFFFFF
        if done.get("crc32", "").lower() != f"{crc:08x}":
            errors.append(f"DONE CRC {done.get('crc32', 'missing')} != {crc:08x}")

    def one(tag: str) -> dict[str, str]:
        rows = records.get(tag, [])
        if len(rows) != 1:
            errors.append(f"expected one {tag} record, found {len(rows)}")
            return rows[0] if rows else {}
        return rows[0]

    def require(row: dict[str, str], key: str, expected: str, label: str) -> None:
        if row.get(key) != expected:
            errors.append(f"{label}: expected {key}={expected}, found {row.get(key, 'missing')}")

    start = start_rows[0] if start_rows else {}
    require(start, "rom", ROM_MARKER, "ROM identity")
    require(start, "profile", profile, "START profile")
    require(start, "artifact_evidence", "HOST", "build artifact evidence label")
    require(start, "artifact_cleanliness", "UNCLEAN", "build artifact cleanliness")
    require(start, "residuals", "no_physical_execution|no_new_PHYS_integrity_or_timing_observation|"
            "no_EMU_or_SIM_execution|no_throughput_claim|no_independent_review",
            "build artifact residual list")
    if any(records.get(tag) for tag in ("ERROR", "TIMEOUT", "EXCEPTION_RESTORE")):
        errors.append("capture contains an error, timeout, or exception-restore record")
    for row in records.get("INTEGRITY", []):
        if row.get("pass") != "1" or row.get("wrong") != "0":
            errors.append("capture contains an integrity mismatch")
    for row in records.get("CANARY", []):
        for key in ("code_match", "stack_pass", "island_pass"):
            if key in row and row[key] != "1":
                errors.append(f"canary failure: {key}={row[key]}")

    if profile == "pak_slow_control":
        meta = one("META")
        require(meta, "schema", "t64_rdram_timing_ladder_v1", "Pak META")
        require(meta, "boot", "1/7/10/4", "Pak boot state")
        require(meta, "candidate", "1/8/10/4", "Pak candidate")
        require(meta, "selector", "4", "Pak selector")
        require(meta, "dwell_ms", "0", "Pak bounded exposure")
        boots = records.get("BOOT", [])
        if len(boots) != 4 or [int(r.get("chip", "-1")) for r in boots] != list(CHIPS):
            errors.append("initial readback of all four selectors is missing or out of order")
        for row in boots:
            if row.get("raw", "").lower() != RAS_BOOT or row.get("expected", "").lower() != RAS_BOOT or row.get("match") != "1":
                errors.append("initial four-selector boot readback is missing or wrong")
        addr = one("ADDR")
        require(addr, "pass", "1", "chip-0 runtime address preflight")
        before_canary = [r for r in records.get("CANARY", []) if r.get("stage") == "before"]
        if len(before_canary) != 1 or before_canary[0].get("island_pass") != "1":
            errors.append("chip-0 canary was not recorded intact before the write")
        tried = one("TRY")
        require(tried, "selector", "4", "Pak write selector")
        require(tried, "ras", RAS_CANDIDATE, "Pak candidate RAS")
        candidate = one("CANDIDATE_READBACK")
        require(candidate, "pass", "1", "Pak candidate readback")
        candidate_values = candidate.get("readbacks", "").lower().split(":")
        if candidate_values != [RAS_BOOT, RAS_BOOT, RAS_CANDIDATE, RAS_CANDIDATE]:
            errors.append("candidate selector 4/6 readback or unchanged chip-0 selector readback is wrong")
        restore = one("RESTORE")
        require(restore, "profile", "pak_slow_control", "Pak restore")
        require(restore, "attempted", "1", "Pak restore")
        require(restore, "pass", "1", "Pak restore")
        restore_values = restore.get("readbacks", "").lower().split(":")
        if restore_values != [RAS_BOOT] * 4:
            errors.append("restore readback did not return all four selectors to boot values")
        after_canary = [r for r in records.get("CANARY", []) if r.get("stage") == "after_restore"]
        if len(after_canary) != 1 or after_canary[0].get("island_pass") != "1":
            errors.append("chip-0 canary/island changed or was not recorded after restoration")
        positive = one("POSITIVE_CONTROL")
        require(positive, "region", "pak", "Pak error region")
        require(positive, "words", "131072", "Pak check window")
        try:
            wrong = int(positive.get("wrong", "0"))
        except ValueError:
            wrong = 0
        if not 1 <= wrong <= 131072:
            errors.append("Pak positive-control mismatch count must be nonzero and within the Pak window")
        try:
            first = int(positive.get("first", "0"), 16)
        except ValueError:
            first = 0
        if wrong and not 0x400000 <= first < 0x500000:
            errors.append("reported first positive-control mismatch is outside the Pak region")
        finals = records.get("FINAL", [])
        if len(finals) != 4 or [int(r.get("chip", "-1")) for r in finals] != list(CHIPS):
            errors.append("final readback of all four selectors is missing")
        for row in finals:
            if row.get("raw", "").lower() != RAS_BOOT or row.get("boot", "").lower() != RAS_BOOT or row.get("match") != "1":
                errors.append("final four-selector readback is wrong")
        if any(records.get(tag) for tag in ("DWELL", "SAMPLE")):
            errors.append("Pak slow-control must contain one short window and no dwell/timing panel")
    elif profile == "chip2_tight":
        meta = one("META")
        require(meta, "schema", "t64_rdram_timing_ladder_v1", "chip-2 META")
        require(meta, "boot", "1/7/10/4", "chip-2 boot state")
        require(meta, "candidate", "1/1/1/1", "chip-2 candidate")
        require(meta, "selector", "2", "chip-2 selector")
        require(meta, "dwell_ms", "0", "chip-2 bounded exposure")
        require(meta, "reps", "7", "chip-2 paired timing windows")
        boots = records.get("BOOT", [])
        if len(boots) != 4 or [int(r.get("chip", "-1")) for r in boots] != list(CHIPS):
            errors.append("initial readback of all four selectors is missing or out of order")
        for row in boots:
            if row.get("raw", "").lower() != RAS_BOOT or row.get("expected", "").lower() != RAS_BOOT or row.get("match") != "1":
                errors.append("initial four-selector boot readback is missing or wrong")
        addr = one("ADDR")
        require(addr, "pass", "1", "chip-0 runtime address preflight")
        before_canary = [r for r in records.get("CANARY", []) if r.get("stage") == "before"]
        if len(before_canary) != 1 or before_canary[0].get("island_pass") != "1":
            errors.append("chip-0 canary was not recorded intact before the write")
        tried = one("TRY")
        require(tried, "selector", "2", "chip-2 write selector")
        require(tried, "ras", RAS_CHIP2_TIGHT, "chip-2 candidate RAS")
        candidate = one("CANDIDATE_READBACK")
        require(candidate, "pass", "1", "chip-2 candidate readback")
        candidate_values = candidate.get("readbacks", "").lower().split(":")
        if candidate_values != [RAS_BOOT, RAS_CHIP2_TIGHT, RAS_BOOT, RAS_BOOT]:
            errors.append("candidate selector 2 readback or unchanged control selectors are wrong")
        for stage in ("boot", "pre_candidate", "candidate", "restored"):
            seen = {int(r.get("chip", "-1")) for r in records.get("INTEGRITY", [])
                    if r.get("stage") == stage and r.get("pass") == "1" and r.get("wrong") == "0"}
            if seen != set(CHIPS):
                errors.append(f"missing passing four-chip integrity windows for {stage}")
        samples = records.get("SAMPLE", [])
        expected = {(condition, metric, rep) for condition in ("boot", "candidate", "restored")
                    for metric in METRICS for rep in range(1, 8)}
        actual = set()
        for row in samples:
            try:
                actual.add((row.get("condition"), row.get("metric"), int(row.get("rep", "0"))))
                if int(row.get("ticks", "0")) <= 0:
                    errors.append("chip-2 timing sample has nonpositive raw Count ticks")
            except ValueError:
                errors.append("chip-2 timing sample has malformed numeric fields")
        if actual != expected or len(samples) != len(expected):
            errors.append(f"chip-2 paired raw timing sample set incomplete: expected {len(expected)}, found {len(samples)}")
        restore = one("RESTORE")
        require(restore, "profile", "chip2_tight", "chip-2 restore")
        require(restore, "attempted", "1", "chip-2 restore")
        require(restore, "pass", "1", "chip-2 restore")
        restore_values = restore.get("readbacks", "").lower().split(":")
        if restore_values != [RAS_BOOT] * 4:
            errors.append("restore readback did not return all four selectors to boot values")
        after_canary = [r for r in records.get("CANARY", []) if r.get("stage") == "after_restore"]
        if len(after_canary) != 1 or after_canary[0].get("island_pass") != "1":
            errors.append("chip-0 canary/island changed or was not recorded after restoration")
        finals = records.get("FINAL", [])
        if len(finals) != 4 or [int(r.get("chip", "-1")) for r in finals] != list(CHIPS):
            errors.append("final readback of all four selectors is missing")
        for row in finals:
            if row.get("raw", "").lower() != RAS_BOOT or row.get("boot", "").lower() != RAS_BOOT or row.get("match") != "1":
                errors.append("final four-selector readback is wrong")
        if any(records.get(tag) for tag in ("DWELL", "POSITIVE_CONTROL")):
            errors.append("chip-2 confirmation must contain no dwell or positive-control corruption row")
    elif profile == "ri_refresh":
        meta = one("META")
        require(meta, "schema", "t64_rdram_timing_ladder_v1", "RI META")
        field = meta.get("field")
        value = meta.get("value")
        try:
            rung = int(value or "-1")
        except ValueError:
            rung = -1
        if field not in ("clean", "dirty") or not (
                (field == "clean" and 48 <= rung <= 51) or
                (field == "dirty" and 50 <= rung <= 53)):
            errors.append("RI candidate must be one documented build-time rung")
        require(meta, "boot_clean", "52", "RI boot clean delay")
        require(meta, "boot_dirty", "54", "RI boot dirty delay")
        require(meta, "mask", "00010000", "RI dynamic bit mask")
        require(meta, "global", "1", "RI global register scope")
        require(meta, "chips", "0/2/4/6", "RI all-chip integrity coverage")
        require(meta, "reps", "7", "RI paired timing windows")
        register_rows = records.get("REGISTER", [])
        boot_rows = [row for row in register_rows if row.get("phase") == "boot"]
        if len(boot_rows) != 1:
            errors.append(f"expected one RI boot register record, found {len(boot_rows)}")
        boot = boot_rows[0] if boot_rows else {}
        require(boot, "phase", "boot", "RI boot register record")
        try:
            boot_raw = int(boot.get("raw", "0"), 16)
        except ValueError:
            boot_raw = -1
        if boot_raw < 0 or (boot_raw & 0xFF) != 52 or ((boot_raw >> 8) & 0xFF) != 54:
            errors.append("RI boot register snapshot does not contain clean/dirty 52/54")
        if boot.get("clean") != "52" or boot.get("dirty") != "54":
            errors.append("RI boot register decoded clean/dirty fields are missing or wrong")
        candidate_rows = [r for r in records.get("REGISTER", []) if r.get("phase") == "candidate"]
        if len(candidate_rows) != 1:
            errors.append("RI candidate register readback is missing")
        elif candidate_rows[0].get("masked_match") != "1":
            errors.append("RI candidate register readback differs outside the bit-16 mask")
        dwell = {r.get("at"): r for r in records.get("DWELL", [])}
        for point in ("1s", "10s", "60s"):
            row = dwell.get(point)
            if row is None or row.get("pass") != "1" or row.get("other_bits_match") != "1":
                errors.append(f"missing or failed RI dwell check at {point}")
        for stage in ("boot", "pre_candidate", "1s", "10s", "60s", "restored"):
            seen = {int(r.get("chip", "-1")) for r in records.get("INTEGRITY", [])
                    if r.get("stage") == stage and r.get("pass") == "1" and r.get("wrong") == "0"}
            if seen != set(CHIPS):
                errors.append(f"missing passing four-chip integrity windows for {stage}")
        samples = records.get("SAMPLE", [])
        expected = {(condition, metric, rep) for condition in ("boot", "candidate")
                    for metric in METRICS for rep in range(1, 8)}
        actual = set()
        for row in samples:
            try:
                actual.add((row.get("condition"), row.get("metric"), int(row.get("rep", "0"))))
                if int(row.get("ticks", "0")) <= 0:
                    errors.append("RI timing sample has nonpositive raw Count ticks")
            except ValueError:
                errors.append("RI timing sample has malformed numeric fields")
        if actual != expected or len(samples) != len(expected):
            errors.append(f"RI paired raw timing sample set incomplete: expected {len(expected)}, found {len(samples)}")
        tails = records.get("TAIL", [])
        tail_by_condition: dict[str, dict[str, str]] = {}
        for row in tails:
            condition = row.get("condition", "")
            if condition in tail_by_condition:
                errors.append(f"duplicate RI refresh-tail row for {condition}")
            tail_by_condition[condition] = row
        if set(tail_by_condition) != {"boot", "candidate"} or len(tails) != 2:
            errors.append("RI refresh-tail panel set incomplete")
        for condition in ("boot", "candidate"):
            row = tail_by_condition.get(condition, {})
            require(row, "metric", "pi_tail8k", "RI refresh-tail metric")
            require(row, "n", "896", f"RI refresh-tail sample count ({condition})")
            try:
                values = [int(row.get(key, "0")) for key in ("min", "p50", "p95", "p99", "max")]
            except ValueError:
                errors.append(f"RI refresh-tail row has malformed numeric fields ({condition})")
                continue
            if values[0] <= 0:
                errors.append(f"RI refresh-tail row has nonpositive raw Count ticks ({condition})")
            if any(left > right for left, right in zip(values, values[1:])):
                errors.append(f"RI refresh-tail percentiles are not monotone ({condition})")
        restore = next((r for r in records.get("RESTORE", []) if r.get("profile") == "ri_refresh"), {})
        require(restore, "attempted", "1", "RI restore")
        require(restore, "pass", "1", "RI restore")
        final_rows = [r for r in records.get("REGISTER", []) if r.get("phase") == "final"]
        if len(final_rows) != 1 or final_rows[0].get("masked_match") != "1":
            errors.append("RI boot register value was not read back after restore")
        else:
            try:
                final_raw = int(final_rows[0].get("raw", "0"), 16)
                final_boot = int(final_rows[0].get("boot_raw", "-1"), 16)
                if ((final_raw ^ final_boot) & ~REFRESH_MASK) != 0:
                    errors.append("RI final register readback changed a bit outside the bit-16 mask")
            except ValueError:
                errors.append("RI final register readback has malformed raw values")
    else:
        errors.append(f"unknown ladder profile {profile}")

    return {"schema": "t64_rdram_timing_ladder_strict_v1", "evidence_class": "HOST verifier; UNCLEAN",
            "profile": profile, "passed": not errors, "errors": errors,
            "emit_line_count": len(included), "emit_crc32": f"{zlib.crc32(b''.join(included)) & 0xffffffff:08x}",
            "record_counts": {key: len(value) for key, value in sorted(records.items())}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--profile", choices=("pak_slow_control", "ri_refresh", "chip2_tight"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = verify_bytes(args.capture.read_bytes(), args.profile)
    except OSError as exc:
        result = {"schema": "t64_rdram_timing_ladder_strict_v1", "passed": False,
                  "errors": [f"cannot read capture: {exc}"]}
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
