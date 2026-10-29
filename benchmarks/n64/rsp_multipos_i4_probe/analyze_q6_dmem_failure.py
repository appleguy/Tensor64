#!/usr/bin/env python3
"""HOST forensics of the historical Q6 PHYS diagnostic; never accepts a run.

The existing strict transport parser decodes chunks. Arithmetic below uses
struct and direct fixture equations independently of replay_q6_dmem's value
decoders/oracle. Every row is retained, including failures after the first one.
No raw capture or receipt is changed, and no device tools are imported.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct

from replay_q6_dmem import (_decode_capture, _expected_matrix,
                            Q6_DIAGNOSTIC_ROM_SHA256, Q6_INPUT_MANIFEST_SHA256)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def u16(state: bytes, offset: int) -> int:
    return struct.unpack_from(">H", state, offset)[0]


def i16(state: bytes, offset: int) -> int:
    return struct.unpack_from(">h", state, offset)[0]


def planar(state: bytes, low: int, high: int, index: int) -> int:
    value = u16(state, low + index * 2) | u16(state, high + index * 2) << 16
    return value - 0x100000000 if value >= 0x80000000 else value


def analyze(capture: Path, inputs: Path, rom: Path, receipt: Path) -> dict:
    raw, input_raw, rom_raw = capture.read_bytes(), inputs.read_bytes(), rom.read_bytes()
    run_raw = receipt.read_bytes()
    run = json.loads(run_raw)
    assert digest(rom_raw) == Q6_DIAGNOSTIC_ROM_SHA256 == run["rom_sha256"]
    assert digest(input_raw) == Q6_INPUT_MANIFEST_SHA256 == run["input_manifest_sha256"]
    assert digest(raw) == run["capture_sha256"] and len(raw) == run["capture_size_bytes"]
    snapshots = _decode_capture(raw, _expected_matrix(json.loads(input_raw)), digest(input_raw))
    records, groups, input_errors = [], [], []
    expected_prior, actual_prior = {}, {}
    inferred_dots = defaultdict(set)
    prefix_by_run = defaultdict(list)
    totals = dict(rows=0, prefix_mismatches=0, contribution_mismatches=0,
                  saved_raw_dots=0, saved_raw_dot_mismatches=0,
                  saved_dot_to_output_mismatches=0, activation_values=0,
                  packed_weight_values=0, metadata_values=0)
    for key, state in snapshots.items():
        m, schedule, trial, fixture, group = key
        assert fixture == 0, "this independent fixture binding is specifically fixture 0"
        run_key = key[:4]
        previous_expected = expected_prior.get(run_key, [[0] * 32 for _ in range(m)])
        previous_actual = actual_prior.get(run_key, [[0] * 32 for _ in range(m)])
        expected, actual = [[0] * 32 for _ in range(m)], [[0] * 32 for _ in range(m)]
        start = dict(m=m, schedule=schedule, trial=trial, fixture=fixture, group=group)

        def check_input(kind: str, offset: int, observed: int, wanted: int) -> None:
            if observed != wanted:
                input_errors.append(dict(start, kind=kind, offset=offset,
                                         expected=wanted, actual=observed))

        # Bind the entire metadata DMA, including future groups' activation sums.
        for tile in range(32):
            check_input("scale", 0x800 + tile * 2, u16(state, 0x800 + tile * 2), 512)
            totals["metadata_values"] += 1
        for g in range(8):
            for p in range(m):
                wanted = sum(((g * 64 + c) * 173 + p * 97 + 41) % 4093 - 2046
                             for c in range(64))
                offset = 0x840 + (g * m + p) * 4
                check_input("sum", offset, struct.unpack_from(">i", state, offset)[0], wanted)
                totals["metadata_values"] += 1

        weights = []
        for row in range(32):
            vector = []
            for column in range(64):
                offset = 0x400 + (row // 8) * 256 + (column // 4) * 16 + row % 8 * 2
                code = (u16(state, offset) >> (column % 4 * 4)) & 15
                c = group * 64 + column
                wanted = ((row * 7 + c * 11 + (row ^ c) * 3 + 5) >> 1) & 15
                check_input("weight_nibble", offset, code, wanted)
                vector.append(code)
                totals["packed_weight_values"] += 1
            weights.append(vector)

        group_prefix_errors, group_piece_errors, group_dot_errors = 0, 0, 0
        for p in range(m):
            activations = [i16(state, p * 128 + c * 2) for c in range(64)]
            for c, activation in enumerate(activations):
                wanted = ((group * 64 + c) * 173 + p * 97 + 41) % 4093 - 2046
                check_input("activation", p * 128 + c * 2, activation, wanted)
                totals["activation_values"] += 1
            activation_sum = sum(activations)
            for row in range(32):
                encoded_dot = sum(a * w for a, w in zip(activations, weights[row]))
                centered_dot = sum(a * (w - 8) for a, w in zip(activations, weights[row]))
                assert centered_dot == encoded_dot - 8 * activation_sum
                scale = u16(state, 0x800 + (group * 4 + row // 8) * 2)
                piece = centered_dot * scale // 512
                expected[p][row] = previous_expected[p][row] + piece
                actual[p][row] = planar(state, 0x960, 0xB60, p * 32 + row)
                actual_piece = actual[p][row] - previous_actual[p][row]
                item = dict(start, position=p, row=row, expected_raw_dot=encoded_dot,
                            activation_sum=activation_sum, scale=scale,
                            expected_contribution=piece, actual_contribution=actual_piece,
                            expected_prefix=expected[p][row], actual_prefix=actual[p][row])
                if scale == 512:
                    inferred = actual_piece + 8 * activation_sum
                    item["raw_dot_inferred_from_output"] = inferred
                    inferred_dots[(m, schedule, trial, p, row)].add(inferred)
                if p == m - 1 and row >= 24:
                    saved = planar(state, 0x940, 0x950, row - 24)
                    item["saved_raw_dot"] = saved
                    totals["saved_raw_dots"] += 1
                    totals["saved_raw_dot_mismatches"] += saved != encoded_dot
                    group_dot_errors += saved != encoded_dot
                    totals["saved_dot_to_output_mismatches"] += (
                        (saved - 8 * activation_sum) * scale // 512 != actual_piece)
                group_prefix_errors += actual[p][row] != expected[p][row]
                group_piece_errors += actual_piece != piece
                records.append(item)
                totals["rows"] += 1
        totals["prefix_mismatches"] += group_prefix_errors
        totals["contribution_mismatches"] += group_piece_errors
        groups.append(dict(start, state_sha256=digest(state), rows=m * 32,
                           prefix_mismatches=group_prefix_errors,
                           contribution_mismatches=group_piece_errors,
                           saved_raw_dot_mismatches=group_dot_errors))
        expected_prior[run_key], actual_prior[run_key] = expected, actual
        prefix_by_run[run_key].append(actual)

    dot_patterns = [dict(m=k[0], schedule=k[1], trial=k[2], position=k[3], row=k[4],
                         distinct_raw_dots=len(v), values=sorted(v))
                    for k, v in sorted(inferred_dots.items())]
    repeats = []
    for m in (1, 2):
        for schedule in ("A", "S"):
            for p in range(m):
                same = all(a[p] == b[p] for a, b in zip(
                    prefix_by_run[(m, schedule, 0, 0)], prefix_by_run[(m, schedule, 1, 0)]))
                repeats.append(dict(m=m, schedule=schedule, position=p,
                                    all_group_prefixes_repeat=same))
    return dict(
        schema="tensor64.q6-dmem-host-forensics.v1", evidence_class="HOST",
        input_evidence="PHYS_DIAGNOSTIC_UNACCEPTED", data_status="UNCLEAN",
        acquisition_accepted=False, snapshot_count=len(snapshots),
        capture=dict(path=str(capture), sha256=digest(raw), size_bytes=len(raw)),
        rom_sha256=digest(rom_raw), input_manifest_sha256=digest(input_raw),
        run_json_sha256=digest(run_raw), totals=totals, input_errors=input_errors,
        groups=groups, row_values=records, raw_dot_patterns=dot_patterns, repeats=repeats,
        residuals=[
            "Historical acquisition receipt failed its teardown-park gate; it is not upgraded here.",
            "Trace covers fixture 0, M=1/2, A/S, two repeats, eight groups; no M=4/8 or N DMEM trace.",
            "Saved MP_STATE omits absolute DMEM 0x000-0x21f, including the incorrect M=1/2 load windows.",
            "No post-fix RSP execution, EMU/SIM result, physical correctness, or performance is established.",
        ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--run-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.capture, args.input_manifest, args.rom, args.run_json)
    with args.output.open("x", encoding="utf-8") as fp:
        fp.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in
                      ("evidence_class", "input_evidence", "snapshot_count", "totals")}, sort_keys=True))
    print(f"input_errors={len(result['input_errors'])} report_sha256={digest(args.output.read_bytes())}")


if __name__ == "__main__":
    main()
