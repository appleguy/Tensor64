#!/usr/bin/env python3
"""Generated HOST expected-data fixtures and failure-boundary checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).parent))
from replay_q6_dmem import (ACT, DOT, META, OUT_HI, OUT_LO, ROWS, STATE_BYTES,
                            WEIGHT, replay, ReplayError)
from export_q6_dmem_capture import export


def put16(buf: bytearray, off: int, value: int) -> None:
    buf[off:off + 2] = (value & 0xffff).to_bytes(2, "big")


def put32(buf: bytearray, off: int, value: int) -> None:
    buf[off:off + 4] = (value & 0xffffffff).to_bytes(4, "big")


def signed16(buf: bytearray, off: int) -> int:
    value = int.from_bytes(buf[off:off + 2], "big")
    return value - 65536 if value & 0x8000 else value


def make_state(m: int, group: int, fixture: int, schedule: str,
               prior: list[list[int]]) -> tuple[bytes, list[list[int]]]:
    state = bytearray(STATE_BYTES)
    acts = [[(((c * 173 + p * 97 + 41) % 4093) - 2046) for c in range(512)]
            for p in range(m)]
    if fixture == 3:
        acts = [[8191 if ((c + p) & 1) else -8191 for c in range(512)] for p in range(m)]
    for p in range(m):
        for local_column, value in enumerate(acts[p][group * 64:group * 64 + 64]):
            put16(state, ACT + p * 64 * 2 + local_column * 2, value)

    # Preserve the production packed row/column tile address calculation.
    weights = [[(((r * 7 + (group * 64 + c) * 11 + (r ^ (group * 64 + c)) * 3 + 5) >> 1) & 15) - 8
                for c in range(64)] for r in range(ROWS)]
    for r in range(ROWS):
        for c, signed_weight in enumerate(weights[r]):
            off = WEIGHT + (r // 8) * 256 + (c // 4) * 16 + (r % 8) * 2
            packed = int.from_bytes(state[off:off + 2], "big")
            packed = (packed & ~(15 << ((c % 4) * 4))) | ((signed_weight + 8) << ((c % 4) * 4))
            put16(state, off, packed)

    scales = [[1, 257, 511, 512, 513, 1024, 32767, 2048][(group + rb) % 8]
              for rb in range(4)]
    for g in range(8):
        for rb in range(4):
            value = scales[rb] if g == group else [1, 257, 511, 512, 513, 1024, 32767, 2048][(g + rb) % 8]
            put16(state, META + (g * 4 + rb) * 2, value)
    sums = [sum(acts[p][group * 64:group * 64 + 64]) for p in range(m)]
    for p, value in enumerate(sums):
        put32(state, META + 64 + (group * m + p) * 4, value)

    current = [list(values) for values in prior]
    if schedule != "N":
        for p in range(m):
            for r in range(ROWS):
                dot = sum((weights[r][c] + 8) * acts[p][group * 64 + c] for c in range(64))
                # Use mathematical floor, matching signed arithmetic shift semantics.
                contribution = ((dot - 8 * sums[p]) * scales[r // 8]) // 512
                current[p][r] += contribution
                if p == m - 1 and r >= 24:
                    bits = dot & 0xffffffff
                    put16(state, DOT + (r - 24) * 2, bits)
                    put16(state, DOT + 16 + (r - 24) * 2, bits >> 16)
    else:
        current = [[0] * ROWS for _ in range(m)]
    for p in range(m):
        for r in range(ROWS):
            offset = p * ROWS * 2 + r * 2
            put16(state, OUT_LO + offset, current[p][r])
            put16(state, OUT_HI + offset, current[p][r] >> 16)
    return bytes(state), current


def write_bundle(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for m in (1, 2, 4, 8):
        for fixture in (0, 3):
            for schedule in ("A", "S", "N"):
                for trial in (0, 1):
                    prior = [[0] * ROWS for _ in range(m)]
                    for group in range(8):
                        state, prior = make_state(m, group, fixture, schedule, prior)
                        name = f"host_expected_f{fixture}_m{m}_{schedule}_t{trial}_g{group}.dmem"
                        (root / name).write_bytes(state)
                        rows.append({"m": m, "schedule": schedule, "trial": trial,
                                     "fixture": fixture, "group": group, "file": name,
                                     "sha256": hashlib.sha256(state).hexdigest()})
    expected_runs = [{"m": m, "schedule": schedule, "trial": trial,
                      "fixture": fixture, "groups": list(range(8))}
                     for m in (1, 2, 4, 8) for fixture in (0, 3)
                     for schedule in ("A", "S", "N") for trial in (0, 1)]
    input_path = root / "input_manifest.json"
    input_path.write_text(json.dumps({"schema": "tensor64.q6-dmem-inputs.v1",
                                     "fixture_definition": "test-only generated scalar fixtures",
                                     "expected_runs": expected_runs}, indent=2, sort_keys=True) + "\n")
    capture_lines = ["T64MPQTRACE,START,input_manifest_sha256=" +
                     hashlib.sha256(input_path.read_bytes()).hexdigest()]
    for row in rows:
        state = (root / row["file"]).read_bytes()
        for offset in range(0, STATE_BYTES, 64):
            capture_lines.append(f"T64MPQTRACE,DMEM,fixture={row['fixture']},m={row['m']},"
                                 f"schedule={row['schedule']},repeat={row['trial']},g={row['group']},"
                                 f"offset={offset},hex={state[offset:offset + 64].hex()}")
    capture_bytes = ("\n".join(capture_lines) + "\n").encode("ascii")
    rom_path = root / "fixture.z64"
    rom_path.write_bytes(b"test-only ROM identity fixture")
    capture_path = root / "capture.bin"
    capture_path.write_bytes(capture_bytes)
    manifest = {"schema": "tensor64.q6-dmem-capture.v1", "evidence_class": "HOST",
                "acquisition": {"kind": "generated_fixture",
                                "capture_sha256": hashlib.sha256(capture_bytes).hexdigest(),
                                "capture_size_bytes": len(capture_bytes)},
                "input_manifest_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
                "rom_sha256": hashlib.sha256(rom_path.read_bytes()).hexdigest(),
                "origin": "generated expected DMEM; no N64 execution", "snapshots": rows}
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_path


def refresh_capture(root: Path, manifest: dict) -> None:
    input_path = root / "input_manifest.json"
    lines = ["T64MPQTRACE,START,input_manifest_sha256=" +
             hashlib.sha256(input_path.read_bytes()).hexdigest()]
    for row in manifest["snapshots"]:
        state = (root / row["file"]).read_bytes()
        for offset in range(0, STATE_BYTES, 64):
            lines.append(f"T64MPQTRACE,DMEM,fixture={row['fixture']},m={row['m']},"
                         f"schedule={row['schedule']},repeat={row['trial']},g={row['group']},"
                         f"offset={offset},hex={state[offset:offset + 64].hex()}")
    raw = ("\n".join(lines) + "\n").encode("ascii")
    (root / "capture.bin").write_bytes(raw)
    manifest["acquisition"]["capture_sha256"] = hashlib.sha256(raw).hexdigest()
    manifest["acquisition"]["capture_size_bytes"] = len(raw)


def test_generated_host_expected_round_trip_and_layout_edges() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-replay-test-") as tmp:
        manifest = write_bundle(Path(tmp) / "generated")
        report = replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64",
                        manifest.parent / "capture.bin")
        assert report["evidence_class"] == "HOST"
        assert report["snapshot_count"] == 384
        assert len(report["complete_run_invariants"]) == 48
        assert all(item.get("matches_A_trial0", item.get("matches_zero_control"))
                   for item in report["complete_run_invariants"])


def test_rejects_bad_intermediate_and_bad_prefix() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-replay-fail-") as tmp:
        manifest = write_bundle(Path(tmp) / "generated")
        data = json.loads(manifest.read_text())
        row = next(item for item in data["snapshots"] if item["m"] == 8 and item["fixture"] == 3
                   and item["schedule"] == "A" and item["trial"] == 0 and item["group"] == 3)
        state_path = manifest.parent / row["file"]
        state = bytearray(state_path.read_bytes())
        state[OUT_LO + 11] ^= 1
        state_path.write_bytes(state)
        row["sha256"] = hashlib.sha256(state).hexdigest()
        refresh_capture(manifest.parent, data)
        manifest.write_text(json.dumps(data))
        try:
            replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64",
                   manifest.parent / "capture.bin")
        except ReplayError as exc:
            assert "output_prefix" in str(exc)
        else:
            raise AssertionError("corrupted output prefix unexpectedly passed")

        state = bytearray(state_path.read_bytes())
        state[OUT_LO + 11] ^= 1
        state[DOT] ^= 1
        state_path.write_bytes(state)
        row["sha256"] = hashlib.sha256(state).hexdigest()
        refresh_capture(manifest.parent, data)
        manifest.write_text(json.dumps(data))
        try:
            replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64",
                   manifest.parent / "capture.bin")
        except ReplayError as exc:
            assert "dmem_dot_last_row_group" in str(exc)
        else:
            raise AssertionError("corrupted intermediate unexpectedly passed")


def test_rejects_missing_evidence_class() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-replay-schema-") as tmp:
        manifest = write_bundle(Path(tmp) / "generated")
        data = json.loads(manifest.read_text())
        data.pop("evidence_class")
        manifest.write_text(json.dumps(data))
        try:
            replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64",
                   manifest.parent / "capture.bin")
        except ReplayError as exc:
            assert "evidence_class" in str(exc)
        else:
            raise AssertionError("unlabeled data unexpectedly passed")


def test_rejects_snapshot_hash_mismatch() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-replay-hash-") as tmp:
        manifest = write_bundle(Path(tmp) / "generated")
        data = json.loads(manifest.read_text())
        row = data["snapshots"][0]
        state_path = manifest.parent / row["file"]
        state_path.write_bytes(state_path.read_bytes() + b"\0")
        try:
            replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64",
                   manifest.parent / "capture.bin")
        except ReplayError as exc:
            assert "SHA-256 mismatch" in str(exc)
        else:
            raise AssertionError("modified raw snapshot unexpectedly passed integrity check")


def test_requires_complete_declared_matrix_and_rejects_physical_label_elevation() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-replay-matrix-") as tmp:
        manifest = write_bundle(Path(tmp) / "generated")
        data = json.loads(manifest.read_text())
        data["snapshots"] = [row for row in data["snapshots"] if not (
            row["m"] == 8 and row["fixture"] == 3 and row["schedule"] == "A" and
            row["trial"] == 1 and row["group"] == 7)]
        manifest.write_text(json.dumps(data))
        try:
            replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64",
                   manifest.parent / "capture.bin")
        except ReplayError as exc:
            assert "matrix differs" in str(exc)
        else:
            raise AssertionError("missing terminal group unexpectedly passed")

        data = json.loads(manifest.read_text())
        data["snapshots"] = json.loads(write_bundle(Path(tmp) / "regenerated").read_text())["snapshots"]
        data["evidence_class"] = "PHYS"
        manifest.write_text(json.dumps(data))
        try:
            replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64",
                   manifest.parent / "capture.bin")
        except ReplayError as exc:
            assert "PHYS requires" in str(exc)
        else:
            raise AssertionError("metadata-only PHYS elevation unexpectedly passed")


def test_rejects_duplicate_and_reordered_snapshot_rows() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-replay-order-") as tmp:
        manifest = write_bundle(Path(tmp) / "generated")
        data = json.loads(manifest.read_text())
        data["snapshots"].append(dict(data["snapshots"][0]))
        manifest.write_text(json.dumps(data))
        try:
            replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64",
                   manifest.parent / "capture.bin")
        except ReplayError as exc:
            assert "duplicate snapshot key" in str(exc)
        else:
            raise AssertionError("duplicate snapshot row unexpectedly passed")

        data["snapshots"].pop()
        data["snapshots"][0], data["snapshots"][1] = data["snapshots"][1], data["snapshots"][0]
        manifest.write_text(json.dumps(data))
        try:
            replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64",
                   manifest.parent / "capture.bin")
        except ReplayError as exc:
            assert "reordered" in str(exc)
        else:
            raise AssertionError("reordered snapshot rows unexpectedly passed")


def test_raw_capture_export_binds_inputs_rom_and_preserves_bytes() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-export-") as tmp:
        root = Path(tmp)
        input_path = root / "inputs.json"
        input_path.write_text(json.dumps({"schema": "tensor64.q6-dmem-inputs.v1",
                                         "expected_runs": [{"m": 1, "schedule": "A", "trial": 0,
                                                            "fixture": 0, "groups": list(range(8))}]},
                                        sort_keys=True) + "\n")
        rom = root / "trace.z64"
        rom.write_bytes(b"trace ROM fixture")
        capture_lines = ["T64MPQTRACE,START,input_manifest_sha256=" +
                         hashlib.sha256(input_path.read_bytes()).hexdigest()]
        prior = [[0] * ROWS]
        states = {}
        for group in range(8):
            state, prior = make_state(1, group, 0, "A", prior)
            states[group] = state
            for offset in range(0, STATE_BYTES, 64):
                block = state[offset:offset + 64]
                capture_lines.append(f"T64MPQTRACE,DMEM,fixture=0,m=1,schedule=A,repeat=0,"
                                     f"g={group},offset={offset},hex={block.hex()}")
        capture = root / "capture.log"
        capture.write_text("\n".join(capture_lines) + "\n")
        out = root / "exported"
        result = export(capture, input_path, rom, out, "EMU")
        assert result["snapshot_bytes"] == STATE_BYTES
        for group, state in states.items():
            assert (out / "snapshots" / f"f0_m1_A_t0_g{group}.dmem").read_bytes() == state
        replay(out / "manifest.json", input_path, rom, capture)

        broken = root / "broken.log"
        broken.write_text("\n".join(line for line in capture_lines if "g=7," not in line) + "\n")
        try:
            export(broken, input_path, rom, root / "broken-export", "EMU")
        except ReplayError as exc:
            assert "missing a complete raw DMEM snapshot" in str(exc)
        else:
            raise AssertionError("capture missing terminal group unexpectedly exported")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-fixture", type=Path, help="preserve a generated HOST expected-data bundle")
    args = parser.parse_args()
    if args.write_fixture:
        manifest = write_bundle(args.write_fixture)
        report = replay(manifest, manifest.parent / "input_manifest.json",
                        manifest.parent / "fixture.z64", manifest.parent / "capture.bin")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    test_generated_host_expected_round_trip_and_layout_edges()
    test_rejects_bad_intermediate_and_bad_prefix()
    test_rejects_missing_evidence_class()
    test_rejects_snapshot_hash_mismatch()
    test_requires_complete_declared_matrix_and_rejects_physical_label_elevation()
    test_rejects_duplicate_and_reordered_snapshot_rows()
    test_raw_capture_export_binds_inputs_rom_and_preserves_bytes()
    print("PASS Q6 DMEM replay/export: complete matrix, acquisition/input/ROM binding, raw-byte preservation and PHYS elevation guard")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
