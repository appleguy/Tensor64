#!/usr/bin/env python3
"""Run Tensor64 U05-A compute-only RSP capture after a real N64 power-cycle.

This wrapper is intentionally conservative. It will not touch physical hardware
unless --ack-physical-power-cycle is supplied. It verifies the exact staged ROM
and ELF, uploads that ROM, leaves the SC64/N64 completely untouched for the
quiet benchmark window, captures SRAM afterward, and performs a second strict
(non-partial) extractor pass. Success means the accepted U05-A evidence is
complete, not merely archived.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "dist/cost-primitives-rev4/rsp_compute"
ROM = ARTIFACT_DIR / "Cost-Primitives-Schema17-Rev4-rsp_compute-PI5-7-15-1.z64"
ELF = ARTIFACT_DIR / "Cost-Primitives-Schema17-Rev4-rsp_compute-PI5-7-15-1.elf"
MANIFEST = ARTIFACT_DIR / "manifest.json"

EXPECTED_ROM_SHA256 = "faa10a7c27ce5fda53122a4cea0381e8cb053541aec8e614114a9bbff5653637"
EXPECTED_ELF_SHA256 = "f1af0eb6b2d742cf257a216b87cab971f239212ec3167caee4194bd1b653c10a"
EXPECTED_BUILD_ID = "t64rom1:6b880597c1e4fb5c0aba0697"
EXPECTED_SOURCE_COMMIT = "6b880597c1e4fb5c0aba0697f38e609699d2a11e"
EXPECTED_FEATURES = {2048, 4096, 8192, 16384, 49152}
EXPECTED_SAMPLES = {0, 1, 2}


class U05Error(RuntimeError):
    pass


def run(cmd: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        capture_output=capture,
        check=False,
    )


def guard() -> None:
    cp = run([str(ROOT / "scripts/check_upstream_main_only.sh")], capture=True)
    if cp.returncode:
        raise U05Error(cp.stdout + cp.stderr)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_staged_artifact() -> dict[str, object]:
    guard()
    if not MANIFEST.is_file() or not ROM.is_file() or not ELF.is_file():
        raise U05Error("staged U05 artifact is incomplete")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    checks = {
        "artifact_kind": manifest.get("artifact_kind"),
        "schema": manifest.get("schema"),
        "revision": manifest.get("cost_primitive_revision"),
        "scope": manifest.get("cost_primitive_scope"),
        "source_commit": manifest.get("source_commit"),
        "tracked_source_dirty": manifest.get("tracked_source_dirty"),
        "rom_build_id": manifest.get("rom_build_id"),
        "expected_cost_rows": manifest.get("expected_capture_rows", {}).get("cost_rows"),
        "rom_sha256": sha256(ROM),
        "elf_sha256": sha256(ELF),
    }
    expected = {
        "artifact_kind": "tensor64_cost_primitives_rev4_physical_build",
        "schema": 17,
        "revision": 4,
        "scope": "rsp_compute",
        "source_commit": EXPECTED_SOURCE_COMMIT,
        "tracked_source_dirty": False,
        "rom_build_id": EXPECTED_BUILD_ID,
        "expected_cost_rows": 15,
        "rom_sha256": EXPECTED_ROM_SHA256,
        "elf_sha256": EXPECTED_ELF_SHA256,
    }
    if checks != expected:
        raise U05Error(
            "staged U05 artifact differs from the accepted candidate:\n"
            + json.dumps({"actual": checks, "expected": expected}, indent=2, sort_keys=True)
        )
    if EXPECTED_BUILD_ID.encode("ascii") not in ROM.read_bytes():
        raise U05Error("expected embedded ROM build ID is absent")
    return checks


def parse_fields(line: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in line.rstrip().split(",")[2:]:
        key, sep, value = item.partition("=")
        if sep:
            result[key] = value
    return result


def strict_acceptance(capture_dir: Path) -> dict[str, object]:
    raw = capture_dir / "telemetry.sav"
    if not raw.is_file():
        raise U05Error(f"capture lacks telemetry.sav: {capture_dir}")

    strict = capture_dir / "strict-telemetry.txt"
    cp = run(
        [
            sys.executable,
            str(ROOT / "benchmarks/n64/extract_hardware_telemetry.py"),
            str(raw),
            "-o",
            str(strict),
        ],
        capture=True,
    )
    (capture_dir / "strict-extractor.stdout.txt").write_text(
        cp.stdout, encoding="utf-8"
    )
    (capture_dir / "strict-extractor.stderr.txt").write_text(
        cp.stderr, encoding="utf-8"
    )
    if cp.returncode:
        raise U05Error(
            "strict U05 extractor rejected the capture; evidence bundle retained at "
            f"{capture_dir}\n{cp.stderr}"
        )

    metadata = json.loads((capture_dir / "metadata.json").read_text(encoding="utf-8"))
    association = metadata.get("rom_telemetry_association", {})
    artifacts = metadata.get("artifacts", {})
    if association.get("verified") is not True:
        raise U05Error("capture ROM/telemetry association is not verified")
    if association.get("rom_build_id") != EXPECTED_BUILD_ID:
        raise U05Error("capture reports the wrong embedded ROM build ID")
    if artifacts.get("rom", {}).get("sha256") != EXPECTED_ROM_SHA256:
        raise U05Error("capture retained the wrong ROM")
    if artifacts.get("elf", {}).get("sha256") != EXPECTED_ELF_SHA256:
        raise U05Error("capture retained the wrong ELF")

    lines = strict.read_text(encoding="utf-8").splitlines()
    if f"META,rom_build_id={EXPECTED_BUILD_ID}" not in lines:
        raise U05Error("strict telemetry lacks the expected ROM build ID")
    rows = [line for line in lines if line.startswith("T64BENCH,COST_PRIMITIVE,")]
    if len(rows) != 15:
        raise U05Error(f"expected exactly 15 compute-only rows, found {len(rows)}")

    features: Counter[int] = Counter()
    samples: dict[int, set[int]] = {}
    for line in rows:
        fields = parse_fields(line)
        if fields.get("event_kind") != "RSP_GEMV_CHUNK":
            raise U05Error("U05 capture contains a non-RSP primitive row")
        if fields.get("feature_kind") != "macs":
            raise U05Error("U05 RSP row does not use MAC feature semantics")
        if fields.get("work_boundary") != "rsp_vector_dot_compute_only":
            raise U05Error("U05 RSP row is not compute-only")
        if fields.get("probe_chunk_rows") != "32":
            raise U05Error("U05 probe_chunk_rows is not 32")
        if fields.get("probe_group_columns") != "64":
            raise U05Error("U05 probe_group_columns is not 64")
        if fields.get("verify_match") != "1":
            raise U05Error("U05 numerical verification failed")
        feature = int(fields["feature_value"], 0)
        sample = int(fields["sample"], 0)
        features[feature] += 1
        samples.setdefault(feature, set()).add(sample)

    if set(features) != EXPECTED_FEATURES:
        raise U05Error(f"wrong U05 MAC feature set: {sorted(features)}")
    if any(features[feature] != 3 for feature in EXPECTED_FEATURES):
        raise U05Error(f"U05 feature counts are not three each: {dict(features)}")
    if any(samples[feature] != EXPECTED_SAMPLES for feature in EXPECTED_FEATURES):
        raise U05Error(f"U05 sample IDs are incomplete: {samples}")
    if "STATUS,cost_primitives,passed" not in lines:
        raise U05Error("U05 strict telemetry lacks passing STATUS")
    if "T64BENCH,DONE" not in lines:
        raise U05Error("U05 strict telemetry lacks final DONE")

    accepted = {
        "status": "accepted_complete_compute_only_rsp",
        "capture_dir": str(capture_dir),
        "rom_sha256": EXPECTED_ROM_SHA256,
        "elf_sha256": EXPECTED_ELF_SHA256,
        "rom_build_id": EXPECTED_BUILD_ID,
        "row_count": len(rows),
        "feature_counts": dict(sorted(features.items())),
        "work_boundary": "rsp_vector_dot_compute_only",
        "numerical_verification": "passed",
    }
    (capture_dir / "u05-acceptance.json").write_text(
        json.dumps(accepted, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return accepted


def capture_after_quiet_window(quiet_seconds: float) -> Path:
    label = "u05-rsp-compute-schema17-rev4-6b88059-after-power-cycle"
    upload = run(
        [
            sys.executable,
            str(ROOT / "scripts/sc64_live.py"),
            "upload",
            "--reboot",
            "--label",
            label,
            "--timeout",
            "20",
            str(ROM),
        ],
        capture=True,
    )
    sys.stdout.write(upload.stdout)
    sys.stderr.write(upload.stderr)
    if upload.returncode:
        raise U05Error(f"SC64 upload/reboot failed with exit {upload.returncode}")

    print(
        f"U05 quiet window: {quiet_seconds:.1f}s; "
        "no AUX/SRAM/debug access will occur during this interval.",
        flush=True,
    )
    time.sleep(quiet_seconds)

    capture = run(
        [
            sys.executable,
            str(ROOT / "scripts/sc64_capture.py"),
            "--label",
            label,
            "--rom",
            str(ROM),
            "--elf",
            str(ELF),
            "--build-flags",
            (
                "MODEL_HARDWARE_TELEMETRY=1 MODEL_COST_PRIMITIVES=1 "
                "COST_PRIMITIVE_REVISION=4 COST_PRIMITIVE_SCOPE=rsp_compute "
                "BENCH_PI_LAT=40 BENCH_PI_PWD=0 BENCH_PI_PGS=15 BENCH_PI_RLS=0"
            ),
            "--expansion-pak",
            "present",
            "--notes",
            (
                "U05 compute-only RSP physical capture after acknowledged real "
                "N64 power-cycle; host performed no SC64/AUX/SRAM/debug access "
                f"during {quiet_seconds:.1f}-second post-upload benchmark window."
            ),
        ],
        capture=True,
    )
    sys.stdout.write(capture.stdout)
    sys.stderr.write(capture.stderr)
    if capture.returncode:
        raise U05Error(f"physical capture failed with exit {capture.returncode}")

    capture_dir = None
    for line in reversed([item.strip() for item in capture.stdout.splitlines()]):
        candidate = Path(line)
        if candidate.is_dir():
            capture_dir = candidate
            break
    if capture_dir is None:
        raise U05Error("could not identify physical capture output directory")
    return capture_dir.resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify exact staged U05 artifact without touching the SC64",
    )
    parser.add_argument(
        "--ack-physical-power-cycle",
        action="store_true",
        help="required acknowledgement that the N64 has just received a real power-cycle",
    )
    parser.add_argument(
        "--quiet-seconds",
        type=float,
        default=15.0,
        help="host-quiet interval after upload/reboot before SRAM capture",
    )
    args = parser.parse_args()

    checks = verify_staged_artifact()
    if args.verify_only:
        print(json.dumps({"status": "u05_ready", **checks}, indent=2, sort_keys=True))
        return 0
    if not args.ack_physical_power_cycle:
        raise U05Error(
            "refusing physical U05 run without --ack-physical-power-cycle"
        )
    if args.quiet_seconds < 10.0:
        raise U05Error("U05 quiet window must be at least 10 seconds")

    capture_dir = capture_after_quiet_window(args.quiet_seconds)
    accepted = strict_acceptance(capture_dir)
    print(json.dumps(accepted, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except U05Error as exc:
        sys.stderr.write(f"U05 ERROR: {exc}\n")
        raise SystemExit(2)
