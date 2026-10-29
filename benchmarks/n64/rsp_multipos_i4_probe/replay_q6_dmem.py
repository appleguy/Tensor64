#!/usr/bin/env python3
"""Verify and replay saved Q6 trace DMEM snapshots against a scalar oracle.

Input is a JSON manifest with an evidence_class (HOST/EMU/SIM/PHYS) and rows
containing m, schedule, trial, fixture, group, and a path to one raw 0xDA0-byte
DMEM state. Snapshot files are never modified. The checker validates decoded
inputs, the final row-group's raw-dot intermediate, each group's scaled output
delta, cumulative output prefixes, and complete repeat/schedule invariants.
The production CLI is pinned to the diagnostic ROM and input-manifest digests
documented by this acquisition contract. HOST fixtures remain generated test
data and never prove that the diagnostic ROM executed on hardware.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

STATE_BYTES = 0xDA0
Q6_DIAGNOSTIC_ROM_SHA256 = "19395aa324c9b92d654888f9c076b637c0cf7bb9b21f84af998ba528519bbfeb"
Q6_INPUT_MANIFEST_SHA256 = "f787c541b16af3ad99f1391f694a901cfced14ac86941eb869c2f74663894adf"
ACT = 0x000
WEIGHT = 0x400
META = 0x800
DOT = 0x940
OUT_LO = 0x960
OUT_HI = 0xB60
ROWS = 32
GROUP_SIZE = 64
GROUPS = 8
EVIDENCE = {"HOST", "EMU", "SIM", "PHYS"}
SCHEDULES = {"A", "S", "N"}


class ReplayError(ValueError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def signed(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return value - (1 << bits) if value & sign else value


def be16(state: bytes, offset: int) -> int:
    return int.from_bytes(state[offset:offset + 2], "big")


def be32(state: bytes, offset: int) -> int:
    return int.from_bytes(state[offset:offset + 4], "big")


def activation(state: bytes, position: int, column: int) -> int:
    return signed(be16(state, ACT + position * GROUP_SIZE * 2 + column * 2), 16)


def weight(state: bytes, row: int, column: int) -> int:
    # A trace command DMAs one 32x64 packed tile into DMEM at WEIGHT.
    offset = WEIGHT + (row // 8) * 256 + (column // 4) * 16 + (row % 8) * 2
    return ((be16(state, offset) >> ((column % 4) * 4)) & 15) - 8


def scale(state: bytes, group: int, row: int) -> int:
    return be16(state, META + (group * 4 + row // 8) * 2)


def metadata_sum(state: bytes, group: int, position: int, m: int) -> int:
    return signed(be32(state, META + 64 + (group * m + position) * 4), 32)


def output(state: bytes, position: int, row: int) -> int:
    offset = position * ROWS * 2 + row * 2
    bits = be16(state, OUT_LO + offset) | (be16(state, OUT_HI + offset) << 16)
    return signed(bits, 32)


def final_dot(state: bytes, row: int) -> int:
    """Decode the final compute_position row block saved in MP_DOT (rows 24-31)."""
    lane = row - 24
    bits = be16(state, DOT + lane * 2) | (be16(state, DOT + 16 + lane * 2) << 16)
    return signed(bits, 32)


def floor_div_512(value: int) -> int:
    return value // 512


def check_snapshot(state: bytes, row: dict[str, Any], prior: list[list[int]]) -> dict[str, Any]:
    m, group = row["m"], row["group"]
    if m not in (1, 2, 4, 8) or group not in range(GROUPS):
        raise ReplayError(f"unsupported M/group in row: m={m}, group={group}")
    if len(state) != STATE_BYTES:
        raise ReplayError(f"snapshot length {len(state)} != 0x{STATE_BYTES:x}")
    mismatches: list[dict[str, int | str]] = []
    expected_prefix = [[0] * ROWS for _ in range(m)]
    if row["schedule"] == "N":
        for p in range(m):
            for r in range(ROWS):
                actual_prefix = output(state, p, r)
                if actual_prefix != 0:
                    mismatches.append({"stage": "N_control_zero_output", "position": p,
                                       "row": r, "expected": 0, "actual": actual_prefix})
    else:
        for p in range(m):
            act_sum = sum(activation(state, p, c) for c in range(GROUP_SIZE))
            actual_sum = metadata_sum(state, group, p, m)
            if actual_sum != act_sum:
                mismatches.append({"stage": "metadata_sum", "position": p,
                                   "expected": act_sum, "actual": actual_sum})
            for r in range(ROWS):
                encoded_dot = sum((weight(state, r, c) + 8) *
                                  activation(state, p, c)
                                  for c in range(GROUP_SIZE))
                dot = encoded_dot - 8 * act_sum
                # MP_DOT is a shared scratch block; after an M-position command it
                # contains only the last position's final row group.
                if r >= 24 and p == m - 1:
                    actual_dot = final_dot(state, r)
                    if actual_dot != encoded_dot:
                        mismatches.append({"stage": "dmem_dot_last_row_group", "position": p,
                                           "row": r, "expected": encoded_dot, "actual": actual_dot})
                contribution = floor_div_512(dot * scale(state, group, r))
                expected_prefix[p][r] = prior[p][r] + contribution
                actual_prefix = output(state, p, r)
                if actual_prefix != expected_prefix[p][r]:
                    mismatches.append({"stage": "output_prefix", "position": p, "row": r,
                                       "expected": expected_prefix[p][r], "actual": actual_prefix})
    if mismatches:
        first = mismatches[0]
        raise ReplayError(f"fixture={row['fixture']} m={m} schedule={row['schedule']} "
                          f"trial={row['trial']} group={group}: {len(mismatches)} mismatch(es); "
                          f"first={first}")
    values = [output(state, p, r) for p in range(m) for r in range(ROWS)]
    return {"m": m, "schedule": row["schedule"], "trial": row["trial"],
            "fixture": row["fixture"], "group": group, "state_sha256": sha256(state),
            "output_prefix_sha256": sha256(b"".join((v & 0xffffffff).to_bytes(4, "big") for v in values)),
            "values": expected_prefix}


def _load_json(path: Path, label: str) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayError(f"invalid {label} JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ReplayError(f"{label} must be a JSON object")
    return value, raw


def _expected_matrix(input_manifest: dict) -> list[tuple[int, str, int, int, int]]:
    runs = input_manifest.get("expected_runs")
    if not isinstance(runs, list) or not runs:
        raise ReplayError("input manifest must declare non-empty expected_runs")
    expected: list[tuple[int, str, int, int, int]] = []
    seen: set[tuple[int, str, int, int]] = set()
    for run in runs:
        try:
            m, schedule, trial, fixture = (run["m"], run["schedule"], run["trial"], run["fixture"])
            groups = run["groups"]
            if (type(m) is not int or m not in (1, 2, 4, 8) or
                    type(schedule) is not str or schedule not in SCHEDULES or
                    type(trial) is not int or trial < 0 or
                    type(fixture) is not int or fixture < 0 or
                    type(groups) is not list or
                    any(type(group) is not int for group in groups) or
                    groups != list(range(GROUPS))):
                raise ValueError
            identity = (m, schedule, trial, fixture)
            if identity in seen:
                raise ReplayError(f"duplicate expected run {identity}")
            seen.add(identity)
            expected.extend((*identity, group) for group in groups)
        except ReplayError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ReplayError(f"malformed expected run {run!r}; each run must declare groups 0..7") from exc
    if not expected:
        raise ReplayError("input manifest declares no expected snapshots")
    return expected


def _decode_capture(capture: bytes, expected_keys: list[tuple[int, str, int, int, int]],
                    input_sha: str) -> dict[tuple[int, str, int, int, int], bytes]:
    try:
        lines = capture.decode("ascii").splitlines()
    except UnicodeDecodeError as exc:
        raise ReplayError("raw acquisition capture is not ASCII") from exc
    start_lines = []
    for line in lines:
        if line.startswith("T64MPQTRACE,START"):
            if not line.startswith("T64MPQTRACE,START,"):
                raise ReplayError("malformed raw capture START record")
            start_lines.append(line)
    if len(start_lines) != 1:
        raise ReplayError("raw capture must contain exactly one START record")
    start_hashes = re.findall(r"(?:^|,)input_manifest_sha256=([^,]*)", start_lines[0])
    if start_hashes != [input_sha]:
        raise ReplayError("raw capture START marker does not bind the supplied input manifest")

    pattern = re.compile(r"^T64MPQTRACE,DMEM,fixture=(\d+),m=(\d+),schedule=([ASN]),"
                         r"repeat=(\d+),g=(\d+),offset=(\d+),hex=([0-9a-f]+)$")
    decoded: dict[tuple[int, str, int, int, int], bytearray] = {}
    coverage: dict[tuple[int, str, int, int, int], bytearray] = {}
    chunk_sequence = []
    expected_set = set(expected_keys)
    for line in lines:
        if not line.startswith("T64MPQTRACE,DMEM"):
            continue
        if not line.startswith("T64MPQTRACE,DMEM,"):
            raise ReplayError("malformed raw DMEM record prefix")
        match = pattern.fullmatch(line)
        if match is None:
            raise ReplayError(f"malformed raw DMEM record: {line[:100]}")
        fixture, m, schedule, trial, group, offset = match.groups()[:6]
        key = (int(m), schedule, int(trial), int(fixture), int(group))
        offset_value = int(offset)
        try:
            data = bytes.fromhex(match.group(7))
        except ValueError as exc:
            raise ReplayError(f"invalid DMEM chunk hex for {key} at offset {offset_value}") from exc
        if key not in expected_set:
            raise ReplayError(f"unexpected raw DMEM run/group key {key}")
        if (not data or len(data) > 64 or offset_value < 0 or offset_value % 64 or
                offset_value + len(data) > STATE_BYTES or
                len(data) != min(64, STATE_BYTES - offset_value)):
            raise ReplayError(f"invalid DMEM chunk for {key} at offset {offset_value}")
        target = decoded.setdefault(key, bytearray(STATE_BYTES))
        seen = coverage.setdefault(key, bytearray(STATE_BYTES))
        if any(seen[offset_value:offset_value + len(data)]):
            raise ReplayError(f"duplicate/overlapping DMEM chunk for {key} at {offset_value}")
        target[offset_value:offset_value + len(data)] = data
        seen[offset_value:offset_value + len(data)] = b"\1" * len(data)
        chunk_sequence.append((key, offset_value))

    expected_chunks = [(key, offset) for key in expected_keys for offset in range(0, STATE_BYTES, 64)]
    if chunk_sequence != expected_chunks:
        raise ReplayError("raw capture DMEM records are missing, extra, duplicate, or reordered")
    for key in expected_keys:
        if key not in coverage or any(byte == 0 for byte in coverage[key]):
            raise ReplayError(f"raw capture is missing a complete DMEM snapshot for {key}")
    return {key: bytes(decoded[key]) for key in expected_keys}


def replay(manifest_path: Path, input_manifest_path: Path, rom_path: Path,
           capture_path: Path, physical_run_json_path: Path | None = None) -> dict[str, Any]:
    raw_manifest = manifest_path.read_bytes()
    try:
        manifest = json.loads(raw_manifest)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayError(f"invalid JSON manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ReplayError("capture manifest must be a JSON object")
    evidence = manifest.get("evidence_class")
    if not isinstance(evidence, str) or evidence not in EVIDENCE:
        raise ReplayError("evidence_class must explicitly be HOST, EMU, SIM, or PHYS")
    input_manifest, raw_inputs = _load_json(input_manifest_path, "input manifest")
    if input_manifest.get("schema") != "tensor64.q6-dmem-inputs.v1":
        raise ReplayError("unsupported Q6 DMEM input manifest")
    input_sha = sha256(raw_inputs)
    if input_sha != Q6_INPUT_MANIFEST_SHA256:
        raise ReplayError("supplied input manifest is not the pinned Q6 diagnostic manifest")
    if manifest.get("input_manifest_sha256") != input_sha:
        raise ReplayError("capture does not bind the supplied input manifest SHA-256")
    rom_sha = sha256(rom_path.read_bytes())
    if rom_sha != Q6_DIAGNOSTIC_ROM_SHA256:
        raise ReplayError("supplied ROM is not the pinned Q6 diagnostic ROM")
    if manifest.get("rom_sha256") != rom_sha:
        raise ReplayError("capture does not bind the supplied ROM SHA-256")
    if manifest.get("schema") != "tensor64.q6-dmem-capture.v1":
        raise ReplayError("unsupported Q6 DMEM capture schema")
    acquisition = manifest.get("acquisition")
    capture_bytes = capture_path.read_bytes()
    if (not isinstance(acquisition, dict) or
            acquisition.get("capture_sha256") != sha256(capture_bytes) or
            acquisition.get("capture_size_bytes") != len(capture_bytes)):
        raise ReplayError("raw acquisition capture does not match its recorded SHA-256/size")
    if evidence == "PHYS":
        if (not isinstance(acquisition, dict) or
                acquisition.get("verified_by") != "verify_q6_dmem_physical.py" or
                physical_run_json_path is None):
            raise ReplayError("PHYS requires the Q6 DMEM verifier receipt and SC64 run.json")
        report_rel = acquisition.get("verification_report")
        if not isinstance(report_rel, str):
            raise ReplayError("PHYS verification report path is missing")
        report_path = (manifest_path.parent / report_rel).resolve()
        if not report_path.is_relative_to(manifest_path.parent.resolve()):
            raise ReplayError("PHYS verification report escapes manifest directory")
        try:
            report_bytes = report_path.read_bytes()
            recorded_report = json.loads(report_bytes)
            from verify_q6_dmem_physical import verify as verify_physical
            verified_report = verify_physical(physical_run_json_path, capture_path,
                                              rom_path, input_manifest_path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise ReplayError(f"PHYS acquisition receipt did not verify: {exc}") from exc
        if (sha256(report_bytes) != acquisition.get("verification_report_sha256") or
                recorded_report != verified_report or
                sha256(physical_run_json_path.read_bytes()) != acquisition.get("run_json_sha256") or
                str(physical_run_json_path.resolve()) != acquisition.get("run_json")):
            raise ReplayError("PHYS verifier report or SC64 run.json binding mismatch")
    if evidence in {"EMU", "SIM"} and (not isinstance(acquisition, dict) or
                                        acquisition.get("kind") not in {"emulator", "simulator"}):
        raise ReplayError(f"{evidence} requires an explicit matching acquisition record")
    if evidence == "HOST" and (not isinstance(acquisition, dict) or
                                acquisition.get("kind") not in {"generated_fixture", "host_capture"}):
        raise ReplayError("HOST requires an explicit host acquisition record")
    expected_keys = _expected_matrix(input_manifest)
    captured_states = _decode_capture(capture_bytes, expected_keys, input_sha)
    rows = manifest.get("snapshots")
    if not isinstance(rows, list) or not rows:
        raise ReplayError("manifest must contain a non-empty snapshots list")
    base = manifest_path.parent
    keyed: dict[tuple[int, str, int, int, int], tuple[dict, bytes]] = {}
    state_hashes: list[dict[str, str]] = []
    for row in rows:
        try:
            m, group = row["m"], row["group"]
            fixture, trial, schedule = row["fixture"], row["trial"], row["schedule"]
            if (type(m) is not int or m not in (1, 2, 4, 8) or
                    type(group) is not int or group not in range(8) or
                    type(fixture) is not int or fixture < 0 or
                    type(trial) is not int or trial < 0 or
                    type(schedule) is not str or schedule not in SCHEDULES):
                raise ValueError
            state_path = (base / row["file"]).resolve()
            if not state_path.is_relative_to(base.resolve()):
                raise ReplayError("snapshot path escapes manifest directory")
            state = state_path.read_bytes()
            recorded_hash = row.get("sha256")
            if not isinstance(recorded_hash, str) or len(recorded_hash) != 64:
                raise ReplayError(f"snapshot row must record SHA-256: {row.get('file')}")
            if sha256(state) != recorded_hash.lower():
                raise ReplayError(f"snapshot SHA-256 mismatch: {row.get('file')}")
            key = (m, schedule, trial, fixture, group)
            if state != captured_states.get(key):
                raise ReplayError(f"snapshot bytes differ from raw acquisition capture: {row.get('file')}")
        except ReplayError:
            raise
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ReplayError(f"malformed/unreadable snapshot row {row!r}: {exc}") from exc
        key = (m, schedule, trial, fixture, group)
        if key in keyed:
            raise ReplayError(f"duplicate snapshot key {key}")
        keyed[key] = (row, state)
        state_hashes.append({"file": row["file"], "sha256": sha256(state)})

    actual_keys = [(row["m"], row["schedule"], row["trial"], row["fixture"], row["group"])
                   for row in rows]
    if actual_keys != expected_keys:
        missing = sorted(set(expected_keys) - set(actual_keys))
        extra = sorted(set(actual_keys) - set(expected_keys))
        if missing or extra:
            raise ReplayError(f"snapshot matrix differs from caller-declared complete matrix: "
                              f"missing={missing[:3]} extra={extra[:3]}")
        raise ReplayError("snapshot matrix is reordered; capture order must match the input manifest")

    replayed: list[dict[str, Any]] = []
    by_run: dict[tuple[int, str, int, int], list[dict[str, Any]]] = {}
    for key in sorted(keyed):
        m, schedule, trial, fixture, group = key
        row, state = keyed[key]
        prior = [[0] * ROWS for _ in range(m)] if group == 0 else None
        if group:
            prev = by_run.get((m, schedule, trial, fixture), [])
            if len(prev) != group:
                raise ReplayError(f"missing/unsorted prefix: M={m} schedule={schedule} "
                                  f"trial={trial} fixture={fixture} group={group}")
            prior = prev[-1]["values"]
        result = check_snapshot(state, row, prior)
        replayed.append(result)
        by_run.setdefault((m, schedule, trial, fixture), []).append(result)

    # Compare complete eight-group output prefixes across schedules and repeats.
    runs = {key: items[-1]["output_prefix_sha256"] for key, items in by_run.items()
            if len(items) == GROUPS}
    checks = []
    for m in sorted({key[0] for key in by_run}):
        fixtures = sorted({key[3] for key in by_run if key[0] == m})
        for fixture in fixtures:
            base_hash = runs.get((m, "A", 0, fixture))
            if base_hash is None:
                continue
            for schedule in ("A", "S"):
                for trial in sorted({key[2] for key in by_run if key[0] == m and key[3] == fixture}):
                    digest = runs.get((m, schedule, trial, fixture))
                    if digest is not None:
                        checks.append({"m": m, "fixture": fixture, "schedule": schedule,
                                       "trial": trial, "matches_A_trial0": digest == base_hash})
                        if digest != base_hash:
                            raise ReplayError(f"repeat/schedule output invariant failed: "
                                              f"M={m}, fixture={fixture}, schedule={schedule}, trial={trial}")
            zero_hash = sha256(bytes(m * ROWS * 4))
            for trial in sorted({key[2] for key in by_run if key[0] == m and key[3] == fixture}):
                digest = runs.get((m, "N", trial, fixture))
                if digest is not None:
                    checks.append({"m": m, "fixture": fixture, "schedule": "N",
                                   "trial": trial, "matches_zero_control": digest == zero_hash})
                    if digest != zero_hash:
                        raise ReplayError(f"N control output invariant failed: M={m}, fixture={fixture}, trial={trial}")
    return {"schema": "t64-q6-dmem-replay.v2", "evidence_class": evidence,
            "manifest_sha256": sha256(raw_manifest), "snapshot_count": len(rows),
            "input_manifest_sha256": input_sha, "rom_sha256": rom_sha,
            "acquisition_capture_sha256": sha256(capture_bytes),
            "acquisition_capture_size_bytes": len(capture_bytes),
            "snapshot_sha256": state_hashes, "replayed": replayed,
            "complete_run_invariants": checks,
            "claim_scope": "DMEM scalar correctness diagnostic; no timing or physical-performance claim"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--physical-run-json", type=Path,
                        help="required when replaying PHYS evidence")
    args = parser.parse_args(argv)
    try:
        report = replay(args.manifest, args.input_manifest, args.rom, args.capture,
                        args.physical_run_json)
    except (OSError, ReplayError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
