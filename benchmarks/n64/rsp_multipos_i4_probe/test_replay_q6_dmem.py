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

HERE = Path(__file__).parent
INPUT_SOURCE = HERE / "q6_dmem_input_manifest.json"
ROM_SOURCE = HERE / "rsp_multipos_q6_value_trace.z64"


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
    input_bytes = INPUT_SOURCE.read_bytes()
    inputs = json.loads(input_bytes)
    input_path = root / "input_manifest.json"
    input_path.write_bytes(input_bytes)
    rom_path = root / "fixture.z64"
    rom_path.write_bytes(ROM_SOURCE.read_bytes())
    rows = []
    for run in inputs["expected_runs"]:
        m, schedule, trial, fixture = (run["m"], run["schedule"],
                                       run["trial"], run["fixture"])
        prior = [[0] * ROWS for _ in range(m)]
        for group in run["groups"]:
            state, prior = make_state(m, group, fixture, schedule, prior)
            name = f"host_expected_f{fixture}_m{m}_{schedule}_t{trial}_g{group}.dmem"
            (root / name).write_bytes(state)
            rows.append({"m": m, "schedule": schedule, "trial": trial,
                         "fixture": fixture, "group": group, "file": name,
                         "sha256": hashlib.sha256(state).hexdigest()})
    capture_lines = ["T64MPQTRACE,START,input_manifest_sha256=" +
                     hashlib.sha256(input_path.read_bytes()).hexdigest()]
    for row in rows:
        state = (root / row["file"]).read_bytes()
        for offset in range(0, STATE_BYTES, 64):
            capture_lines.append(f"T64MPQTRACE,DMEM,fixture={row['fixture']},m={row['m']},"
                                 f"schedule={row['schedule']},repeat={row['trial']},g={row['group']},"
                                 f"offset={offset},hex={state[offset:offset + 64].hex()}")
    capture_bytes = ("\n".join(capture_lines) + "\n").encode("ascii")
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


def replace_capture(manifest_path: Path, raw: bytes, *, bind: bool = True) -> None:
    data = json.loads(manifest_path.read_text())
    (manifest_path.parent / "capture.bin").write_bytes(raw)
    if bind:
        data["acquisition"]["capture_sha256"] = hashlib.sha256(raw).hexdigest()
        data["acquisition"]["capture_size_bytes"] = len(raw)
    manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def test_generated_host_expected_round_trip() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-replay-test-") as tmp:
        manifest = write_bundle(Path(tmp) / "generated")
        report = replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64",
                        manifest.parent / "capture.bin")
        capture_bytes = (manifest.parent / "capture.bin").read_bytes()
        assert report["evidence_class"] == "HOST"
        assert report["snapshot_count"] == 64
        assert report["acquisition_capture_sha256"] == hashlib.sha256(capture_bytes).hexdigest()
        assert report["acquisition_capture_size_bytes"] == len(capture_bytes)
        assert len(report["complete_run_invariants"]) == 8
        assert all(item.get("matches_A_trial0", item.get("matches_zero_control"))
                   for item in report["complete_run_invariants"])


def test_rejects_bad_intermediate_and_bad_prefix() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-replay-fail-") as tmp:
        manifest = write_bundle(Path(tmp) / "generated")
        data = json.loads(manifest.read_text())
        row = next(item for item in data["snapshots"] if item["m"] == 2 and item["fixture"] == 0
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
            row["m"] == 2 and row["fixture"] == 0 and row["schedule"] == "A" and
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


def test_rejects_incomplete_extra_duplicate_reordered_and_mismatched_capture_chunks() -> None:
    def cases(lines: list[str]) -> list[tuple[str, list[str], str]]:
        indices = [i for i, line in enumerate(lines) if line.startswith("T64MPQTRACE,DMEM,")]
        first, second = indices[:2]
        missing = lines[:first] + lines[first + 1:]
        extra = list(lines)
        extra.append(lines[first].replace("fixture=0", "fixture=9", 1))
        duplicate = list(lines)
        duplicate.insert(second, lines[first])
        reordered = list(lines)
        reordered[first], reordered[second] = reordered[second], reordered[first]
        wrong_run = list(lines)
        wrong_run[first] = wrong_run[first].replace("m=1", "m=8", 1)
        wrong_group = list(lines)
        wrong_group[first] = wrong_group[first].replace("g=0", "g=1", 1)
        wrong_fixture = list(lines)
        wrong_fixture[first] = wrong_fixture[first].replace("fixture=0", "fixture=1", 1)
        truncated = list(lines)
        prefix, hex_data = truncated[first].rsplit("hex=", 1)
        truncated[first] = prefix + "hex=" + hex_data[:-2]
        malformed = list(lines)
        malformed[first] = malformed[first].replace("T64MPQTRACE,DMEM,", "T64MPQTRACE,DMEM", 1)
        return [
            ("missing", missing, "missing, extra, duplicate, or reordered"),
            ("extra identity", extra, "unexpected raw DMEM run/group key"),
            ("duplicate", duplicate, "duplicate/overlapping DMEM chunk"),
            ("reordered", reordered, "missing, extra, duplicate, or reordered"),
            ("wrong run", wrong_run, "unexpected raw DMEM run/group key"),
            ("wrong group", wrong_group, "duplicate/overlapping DMEM chunk"),
            ("wrong fixture", wrong_fixture, "unexpected raw DMEM run/group key"),
            ("truncated", truncated, "invalid DMEM chunk"),
            ("malformed prefix", malformed, "malformed raw DMEM record prefix"),
        ]

    with tempfile.TemporaryDirectory(prefix="t64-q6-capture-chunks-") as tmp:
        manifest = write_bundle(Path(tmp) / "base")
        original = (manifest.parent / "capture.bin").read_text().splitlines()
        for name, changed_lines, expected_error in cases(original):
            case_root = Path(tmp) / name.replace(" ", "-")
            case_manifest = write_bundle(case_root)
            # Mutations target the same deterministic record ordering as the base bundle.
            raw = ("\n".join(changed_lines) + "\n").encode("ascii")
            replace_capture(case_manifest, raw)
            try:
                replay(case_manifest, case_manifest.parent / "input_manifest.json",
                       case_manifest.parent / "fixture.z64", case_manifest.parent / "capture.bin")
            except ReplayError as exc:
                assert expected_error in str(exc), f"{name}: {exc}"
            else:
                raise AssertionError(f"{name} capture chunk unexpectedly passed")


def test_rejects_unbound_capture_and_unpinned_rom_or_input_manifest() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-capture-binding-") as tmp:
        root = Path(tmp)
        manifest = write_bundle(root / "capture")
        capture = manifest.parent / "capture.bin"
        changed = capture.read_bytes() + b"unbound trailing bytes"
        replace_capture(manifest, changed, bind=False)
        try:
            replay(manifest, manifest.parent / "input_manifest.json", manifest.parent / "fixture.z64", capture)
        except ReplayError as exc:
            assert "raw acquisition capture does not match" in str(exc)
        else:
            raise AssertionError("unbound raw-capture change unexpectedly passed")

        manifest = write_bundle(root / "rom")
        data = json.loads(manifest.read_text())
        rom = manifest.parent / "fixture.z64"
        rom.write_bytes(rom.read_bytes() + b"modified")
        data["rom_sha256"] = hashlib.sha256(rom.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(data))
        try:
            replay(manifest, manifest.parent / "input_manifest.json", rom,
                   manifest.parent / "capture.bin")
        except ReplayError as exc:
            assert "not the pinned Q6 diagnostic ROM" in str(exc)
        else:
            raise AssertionError("a newly declared ROM digest unexpectedly passed")

        manifest = write_bundle(root / "input")
        data = json.loads(manifest.read_text())
        inputs = manifest.parent / "input_manifest.json"
        inputs.write_bytes(inputs.read_bytes() + b"\n")
        data["input_manifest_sha256"] = hashlib.sha256(inputs.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(data))
        try:
            replay(manifest, inputs, manifest.parent / "fixture.z64",
                   manifest.parent / "capture.bin")
        except ReplayError as exc:
            assert "not the pinned Q6 diagnostic manifest" in str(exc)
        else:
            raise AssertionError("a newly declared input manifest digest unexpectedly passed")


def test_raw_capture_export_binds_inputs_rom_and_preserves_bytes() -> None:
    with tempfile.TemporaryDirectory(prefix="t64-q6-export-") as tmp:
        root = Path(tmp)
        source_manifest = write_bundle(root / "source")
        input_path = source_manifest.parent / "input_manifest.json"
        rom = source_manifest.parent / "fixture.z64"
        capture = source_manifest.parent / "capture.bin"
        original_capture = capture.read_bytes()
        out = root / "exported"
        result = export(capture, input_path, rom, out, "HOST")
        assert result["snapshot_bytes"] == STATE_BYTES
        assert capture.read_bytes() == original_capture
        source_rows = {
            (row["m"], row["schedule"], row["trial"], row["fixture"], row["group"]): row
            for row in json.loads(source_manifest.read_text())["snapshots"]
        }
        for row in result["snapshots"]:
            key = (row["m"], row["schedule"], row["trial"], row["fixture"], row["group"])
            source_state = source_manifest.parent / source_rows[key]["file"]
            exported_state = out / row["file"]
            assert exported_state.read_bytes() == source_state.read_bytes()
        replay(out / "manifest.json", input_path, rom, capture)

        broken = root / "broken.log"
        broken.write_text("\n".join(
            line for line in original_capture.decode("ascii").splitlines()
            if not line.startswith("T64MPQTRACE,DMEM,fixture=0,m=2,schedule=A,repeat=1,g=7,")) + "\n")
        try:
            export(broken, input_path, rom, root / "broken-export", "HOST")
        except ReplayError as exc:
            assert "missing, extra, duplicate, or reordered" in str(exc)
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
    test_generated_host_expected_round_trip()
    test_rejects_bad_intermediate_and_bad_prefix()
    test_rejects_missing_evidence_class()
    test_rejects_snapshot_hash_mismatch()
    test_requires_complete_declared_matrix_and_rejects_physical_label_elevation()
    test_rejects_duplicate_and_reordered_snapshot_rows()
    test_rejects_incomplete_extra_duplicate_reordered_and_mismatched_capture_chunks()
    test_rejects_unbound_capture_and_unpinned_rom_or_input_manifest()
    test_raw_capture_export_binds_inputs_rom_and_preserves_bytes()
    print("PASS Q6 DMEM replay/export: complete matrix, acquisition/input/ROM binding, raw-byte preservation and PHYS elevation guard")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
