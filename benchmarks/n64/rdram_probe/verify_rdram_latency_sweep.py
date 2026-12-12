#!/usr/bin/env python3
"""Strict offline verifier for an RI_LATENCY one-field sweep capture.

The sweep ROM (`PROBE_ENABLE_RI_LATENCY_SWEEP=1`) captures the boot RI_LATENCY
value, then walks one field value at a time (default 0x0E..0x00 on this
console), restoring the boot register and reading it back after every
candidate. This verifier accepts exactly two outcomes:

* ``complete``: every candidate passed all integrity passes, PI CRC and the
  zero-defined-RI-error check, the boot register was restored and read back
  after every candidate, and the pre/post baseline stress at the boot field
  passed under the same measurement conditions.
* ``frontier_stop``: the first failure is a candidate whose end record shows
  ``restored=1``, ``current=<baseline field>`` and all earlier candidates
  passed. The failing field is the frontier. A stop caused by apply/clear
  failure, a failed restore, a missing stress row or a post-baseline failure
  is not a frontier.

Anything else is a strict failure. Timing rows are raw Count ticks; the
verifier only requires positive values and reports the in-boot bracket drift.
It makes no throughput claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PREFIX = "T64RDRAM,"
KNOWN_TAGS = {
    "ARM", "AUX_IDLE", "AUX_INIT", "AUX_REBOOT", "BASELINE", "BASELINE_READ",
    "DEVICE", "DISCOVERY", "DONE", "ERROR", "FINAL", "LATENCY_BASELINE_STRESS",
    "LATENCY_CANDIDATE", "LATENCY_STRESS", "LATENCY_SWEEP_BEGIN",
    "LATENCY_SWEEP_END", "PATTERN", "PI", "PI_BASELINE", "PI_CRC_FAIL",
    "PI_INIT", "RI_ERROR", "RI_ERROR_CLEAR", "RI_ERROR_DIAGNOSTIC",
    "SNAPSHOT", "START",
}
ALLOWED_AFTER_DONE = {"AUX_IDLE", "AUX_REBOOT"}


class CaptureError(ValueError):
    pass


def body_of(raw: str) -> str | None:
    if raw.startswith(PREFIX):
        return raw
    if " " in raw:
        candidate = raw.split(" ", 1)[1]
        if candidate.startswith(PREFIX):
            return candidate
    return None


def parse_hex(value: str, label: str, errors: list[str]) -> int:
    try:
        return int(value, 16)
    except (TypeError, ValueError):
        errors.append(f"{label} is not a hexadecimal value: {value!r}")
        return -1


def parse_int(value: str, label: str, errors: list[str]) -> int:
    try:
        return int(value, 10)
    except (TypeError, ValueError):
        errors.append(f"{label} is not a decimal value: {value!r}")
        return -1


def verify_bytes(data: bytes, baseline_field: int = 15,
                 expect_candidates: int = 15) -> dict:
    errors: list[str] = []
    records: dict[str, list[dict[str, str]]] = {}
    candidate_kinds: list[tuple[str, dict[str, str]]] = []
    done_seen = False
    framing_bad = False
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return {"schema": "t64_rdram_latency_sweep_strict_v1", "passed": False,
                "verdict": "parse_error", "errors": [f"capture is not UTF-8: {exc}"]}

    for raw in text.splitlines(keepends=True):
        body = body_of(raw)
        if body is None:
            continue
        if not body.endswith("\n") or body.endswith("\r\n") or body.count("\n") != 1:
            framing_bad = True
        clean = body[:-1] if body.endswith("\n") else body
        parts = clean.split(",")
        tag = parts[1] if len(parts) > 1 else ""
        if tag not in KNOWN_TAGS:
            errors.append(f"unknown record tag {tag!r}")
            continue
        if done_seen and tag not in ALLOWED_AFTER_DONE:
            errors.append(f"{tag} record after DONE")
        if tag == "DONE":
            done_seen = True
        named = {}
        for item in parts[2:]:
            if "=" in item:
                key, value = item.split("=", 1)
                named[key] = value
        if tag == "LATENCY_CANDIDATE" and len(parts) > 2 and parts[2] in ("begin", "end"):
            candidate_kinds.append((parts[2], named))
        else:
            records.setdefault(tag, []).append(named)

    if framing_bad:
        errors.append("malformed record newline framing")

    def rows(tag: str) -> list[dict[str, str]]:
        return records.get(tag, [])

    def one(tag: str) -> dict[str, str]:
        found = rows(tag)
        if len(found) != 1:
            errors.append(f"expected one {tag} record, found {len(found)}")
            return found[0] if found else {}
        return found[0]

    def require(row: dict[str, str], key: str, expected: str, label: str) -> None:
        if row.get(key) != expected:
            errors.append(f"{label}: expected {key}={expected}, found {row.get(key, 'missing')}")

    if any(rows(tag) for tag in ("ERROR", "PI_CRC_FAIL")):
        errors.append("capture contains an error or PI CRC failure record")
    for row in rows("RI_ERROR"):
        for key in ("rerror", "werror"):
            if key in row:
                parse_hex(row[key], f"RI_ERROR {key}", errors)

    start = one("START")
    require(start, "schema", "2", "START schema")
    require(start, "writes_compiled", "1", "RI_LATENCY write build")
    require(start, "error_clear_compiled", "1", "RI error-clear build")
    aux = one("AUX_INIT")
    require(aux, "ready", "1", "host arm channel")
    arm = one("ARM")
    require(arm, "source", "aux", "host arm source")
    require(arm, "message", "54364152", "host arm token")
    require(one("BASELINE"), "status", "passed", "scratch integrity baseline")
    require(one("PI_BASELINE"), "status", "passed", "PI baseline")

    begin = one("LATENCY_SWEEP_BEGIN")
    require(begin, "baseline", str(baseline_field), "sweep boot field")
    require(begin, "direction", "-1", "sweep direction")
    require(begin, "candidates", str(expect_candidates), "sweep candidate count")
    require(begin, "max_steps", str(expect_candidates), "sweep step bound")

    baselines = {}
    for row in rows("LATENCY_BASELINE_STRESS"):
        role = row.get("role")
        if role not in ("pre", "post"):
            errors.append(f"unknown baseline stress role {role!r}")
            continue
        if role in baselines:
            errors.append(f"duplicate {role} baseline stress row")
        baselines[role] = row
    pre = baselines.get("pre")
    if pre is None:
        errors.append("missing pre-sweep baseline stress row")
    else:
        require(pre, "field", str(baseline_field), "pre baseline field")
        require(pre, "passed", "1", "pre baseline integrity")
        require(pre, "pi_passed", "1", "pre baseline PI")

    begins = [row for kind, row in candidate_kinds if kind == "begin"]
    ends = [row for kind, row in candidate_kinds if kind == "end"]
    if len(begins) != len(ends):
        errors.append(f"unpaired candidate records: {len(begins)} begin, {len(ends)} end")
    if len(begins) > expect_candidates:
        errors.append(f"candidate attempts exceed the {expect_candidates}-step sweep")

    candidate_rows = []
    registers: set[str] = set()
    expected_fields = list(range(baseline_field - 1, baseline_field - 1 - expect_candidates, -1))
    for index, (brow, erow) in enumerate(zip(begins, ends)):
        field = parse_int(brow.get("field", "-1"), f"candidate {index} begin field", errors)
        efield = parse_int(erow.get("field", "-1"), f"candidate {index} end field", errors)
        if field != expected_fields[index]:
            errors.append(f"candidate {index} field {field} != expected {expected_fields[index]}")
        if efield != field:
            errors.append(f"candidate {index} end field {efield} != begin field {field}")
        if parse_int(brow.get("index", "-1"), f"candidate {index} begin index", errors) != index:
            errors.append(f"candidate begin index out of order at {index}")
        if parse_int(erow.get("index", "-1"), f"candidate {index} end index", errors) != index:
            errors.append(f"candidate end index out of order at {index}")
        register = brow.get("register", "")
        parse_hex(register, f"candidate {index} register", errors)
        if register in registers:
            errors.append(f"candidate {index} repeats register {register}")
        registers.add(register)
        passed = erow.get("passed")
        restored = erow.get("restored")
        ri_errors = parse_int(erow.get("ri_errors", "-1"), f"candidate {index} ri_errors", errors)
        current = parse_int(erow.get("current", "-1"), f"candidate {index} current", errors)
        if restored != "1":
            errors.append(f"candidate {index} (field {field}) did not restore the boot register")
        if current != baseline_field:
            errors.append(f"candidate {index} readback field {current} != baseline {baseline_field}")
        if passed not in ("0", "1"):
            errors.append(f"candidate {index} has malformed passed value {passed!r}")
        stress = [row for row in rows("LATENCY_STRESS") if row.get("field") == str(field)]
        if len(stress) != 1:
            errors.append(f"candidate {index} (field {field}) has {len(stress)} stress rows")
            stress_row = stress[0] if stress else {}
        else:
            stress_row = stress[0]
            ticks = parse_int(stress_row.get("read_ticks", "-1"), f"candidate {index} read_ticks", errors)
            if ticks <= 0:
                errors.append(f"candidate {index} has nonpositive raw Count ticks")
            require(stress_row, "passes", "8", f"candidate {index} stress passes")
            if passed == "1":
                require(stress_row, "passed", "1", f"candidate {index} stress integrity")
                require(stress_row, "pi_passed", "1", f"candidate {index} PI CRC")
            if passed == "1" and ri_errors != 0:
                errors.append(f"candidate {index} passed with ri_errors={ri_errors}")
        candidate_rows.append({
            "index": index, "field": field, "register": register,
            "passed": passed, "ri_errors": ri_errors, "restored": restored,
            "current": current, "read_ticks": stress_row.get("read_ticks"),
        })
        if passed == "0":
            if index != len(ends) - 1:
                errors.append(f"candidate {index} failed but the sweep continued")
            if len(stress) == 1 and stress_row.get("pi_passed") not in ("0", "1"):
                errors.append(f"candidate {index} has malformed pi_passed")
            break

    complete = len(ends) == expect_candidates and all(r.get("passed") == "1" for r in ends)
    if len(ends) == expect_candidates and not complete:
        errors.append("full-length sweep contains a failed candidate")

    if complete:
        sweep_end = one("LATENCY_SWEEP_END")
        require(sweep_end, "status", "passed", "sweep end")
        require(sweep_end, "candidates", str(expect_candidates), "sweep end count")
        post = baselines.get("post")
        if post is None:
            errors.append("missing post-sweep baseline stress row")
        else:
            require(post, "field", str(baseline_field), "post baseline field")
            require(post, "passed", "1", "post baseline integrity")
            require(post, "pi_passed", "1", "post baseline PI")
        final = one("FINAL")
        require(final, "status", "passed", "FINAL status")
        require(final, "ri_errors", "0", "FINAL defined RI errors")
        before = parse_hex(final.get("latency_before", ""), "FINAL latency_before", errors)
        after = parse_hex(final.get("latency_after", ""), "FINAL latency_after", errors)
        if before != after:
            errors.append(f"FINAL boot register changed: {before:08x} -> {after:08x}")
        require(one("DONE"), "status", "passed", "DONE status")
        require(one("DONE"), "mode", "ri_latency_sweep", "DONE mode")
        verdict = "complete"
        stop_field = None
    else:
        last = candidate_rows[-1] if candidate_rows else None
        frontier = (last is not None and last.get("passed") == "0"
                    and last.get("restored") == "1"
                    and last.get("current") == baseline_field
                    and rows("LATENCY_SWEEP_END") == [])
        if frontier:
            final = one("FINAL")
            require(final, "status", "stopped", "FINAL status at frontier")
            require(final, "ri_errors", "0", "FINAL defined RI errors at frontier")
            before = parse_hex(final.get("latency_before", ""), "FINAL latency_before", errors)
            after = parse_hex(final.get("latency_after", ""), "FINAL latency_after", errors)
            if before != after:
                errors.append(f"FINAL boot register changed: {before:08x} -> {after:08x}")
            require(one("DONE"), "status", "stopped", "DONE status at frontier")
            require(one("DONE"), "mode", "ri_latency_sweep", "DONE mode")
            verdict = "frontier_stop"
            stop_field = last.get("field")
        else:
            errors.append("sweep stopped without a restore-verified candidate frontier")
            verdict = "failed"
            stop_field = None

    pre_ticks = post_ticks = None
    if pre:
        pre_ticks = parse_int(pre.get("read_ticks", "-1"), "pre baseline read_ticks", errors)
    if baselines.get("post"):
        post_ticks = parse_int(baselines["post"].get("read_ticks", "-1"), "post baseline read_ticks", errors)
    drift_ppm = None
    if pre_ticks and post_ticks and pre_ticks > 0:
        drift_ppm = round((post_ticks - pre_ticks) * 1_000_000 / pre_ticks, 1)

    return {
        "schema": "t64_rdram_latency_sweep_strict_v1",
        "evidence_class": "HOST verifier; UNCLEAN",
        "verdict": verdict if not errors else "failed",
        "passed": not errors,
        "stop_field": stop_field,
        "baseline_field": baseline_field,
        "expected_candidates": expect_candidates,
        "candidate_attempts": len(ends),
        "candidates": candidate_rows,
        "baseline_pre_ticks": pre_ticks,
        "baseline_post_ticks": post_ticks,
        "baseline_drift_ppm": drift_ppm,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline-field", type=int, default=15)
    parser.add_argument("--expect-candidates", type=int, default=15)
    args = parser.parse_args()
    result = verify_bytes(args.capture.read_bytes(), args.baseline_field,
                          args.expect_candidates)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")
    return 0 if result["passed"] or result["verdict"] == "frontier_stop" else 1


if __name__ == "__main__":
    raise SystemExit(main())
