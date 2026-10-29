#!/usr/bin/env python3
"""Replay saved Q6 trace DMEM snapshots against an independent scalar oracle.

Input is a JSON manifest with an evidence_class (HOST/EMU/SIM/PHYS) and rows
containing m, schedule, trial, fixture, group, and a path to one raw 0xDA0-byte
DMEM state. Snapshot files are never modified. The checker validates decoded
inputs, the final row-group's raw-dot intermediate, each group's scaled output
delta, cumulative output prefixes, and complete repeat/schedule invariants.
It does not infer where a snapshot came from; evidence_class is carried through.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

STATE_BYTES = 0xDA0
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


def replay(manifest_path: Path) -> dict[str, Any]:
    raw_manifest = manifest_path.read_bytes()
    try:
        manifest = json.loads(raw_manifest)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayError(f"invalid JSON manifest: {exc}") from exc
    evidence = manifest.get("evidence_class")
    if evidence not in EVIDENCE:
        raise ReplayError("evidence_class must explicitly be HOST, EMU, SIM, or PHYS")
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
            if (m not in (1, 2, 4, 8) or group not in range(8) or fixture < 0 or trial < 0
                    or schedule not in SCHEDULES):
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
        except ReplayError:
            raise
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ReplayError(f"malformed/unreadable snapshot row {row!r}: {exc}") from exc
        key = (m, schedule, trial, fixture, group)
        if key in keyed:
            raise ReplayError(f"duplicate snapshot key {key}")
        keyed[key] = (row, state)
        state_hashes.append({"file": row["file"], "sha256": sha256(state)})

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
    return {"schema": "t64-q6-dmem-replay.v1", "evidence_class": evidence,
            "manifest_sha256": sha256(raw_manifest), "snapshot_count": len(rows),
            "snapshot_sha256": state_hashes, "replayed": replayed,
            "complete_run_invariants": checks,
            "claim_scope": "DMEM scalar correctness diagnostic; no timing or physical-performance claim"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        report = replay(args.manifest)
    except (OSError, ReplayError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
