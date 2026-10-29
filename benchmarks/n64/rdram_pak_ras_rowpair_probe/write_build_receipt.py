#!/usr/bin/env python3
"""Write the committed HOST/UNCLEAN build receipt used by the Lead's runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE_FILES = (
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/README.md",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/Makefile",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/main.c",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/gen_cases.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/probe_contract.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/verify_capture.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/test_probe.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/dry_run.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/write_build_receipt.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/preregistration.json",
    "benchmarks/n64/rdram_ras_probe/main.c",
    "benchmarks/n64/rdram_ras_probe/record_format.h",
    "benchmarks/n64/rdram_ras_probe/t64_stack_entry.S",
    "benchmarks/n64/crash_recovery.c",
    "benchmarks/n64/crash_recovery.h",
    "benchmarks/n64/sc64aux.c",
    "benchmarks/n64/sc64aux.h",
    "scripts/run_rdram_probe_physical.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True,
                                   stderr=subprocess.PIPE).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--rebuild-rom", type=Path, required=True)
    parser.add_argument("--elf", type=Path, required=True)
    parser.add_argument("--case-list", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--build-log", type=Path, required=True)
    parser.add_argument("--toolchain-root", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--build-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rom, rebuilt_rom, elf = args.rom.resolve(), args.rebuild_rom.resolve(), args.elf.resolve()
    case_path, build_dir = args.case_list.resolve(), args.build_dir.resolve()
    log_path, toolchain = args.build_log.resolve(), args.toolchain_root.resolve()
    output = args.output.resolve()
    if not all(path.is_file() for path in (rom, rebuilt_rom, elf, case_path, log_path)):
        raise SystemExit("ROM, ELF, case list, and build log must exist")
    if not case_path.is_relative_to(build_dir) or not rom.is_relative_to(build_dir):
        raise SystemExit("ROM and generated case list must remain inside the recorded private build directory")
    case_list = json.loads(case_path.read_text(encoding="utf-8"))
    prereg = json.loads((HERE / "preregistration.json").read_text(encoding="utf-8"))
    if (case_list.get("schema") != "t64_rdram_pak_ras_rowpair_cases_v1" or
            len(case_list.get("cases", [])) != 12 or case_list.get("reps") != 7):
        raise SystemExit("generated case list differs from the frozen SCO-225 protocol")
    rom_bytes = rom.read_bytes()
    if rom_bytes != rebuilt_rom.read_bytes():
        raise SystemExit("forced rebuild ROM is not byte-identical to the first build")
    if b"t64_rdram_pak_ras_rowpair_v1" not in rom_bytes or args.build_id.encode() not in rom_bytes:
        raise SystemExit("ROM identity/build marker is absent from the linked image")
    commit = git("rev-parse", args.source_commit)
    git("merge-base", "--is-ancestor", commit, "HEAD")
    for name in SOURCE_FILES:
        path = REPO / name
        if not path.is_file() or git("ls-files", "--error-unmatch", "--", name) != name:
            raise SystemExit(f"source is not tracked: {name}")
        if git("status", "--porcelain", "--untracked-files=all", "--", name):
            raise SystemExit(f"source is not clean: {name}")
        committed = subprocess.check_output(["git", "-C", str(REPO), "show", f"{commit}:{name}"])
        if committed != path.read_bytes():
            raise SystemExit(f"source differs from source commit: {name}")
    manifest_hash = canonical_sha256(case_list)
    prereg_path = HERE / "preregistration.json"
    receipt = {
        "schema": "t64_rdram_pak_ras_rowpair_build_receipt_v1",
        "evidence_class": "HOST",
        "label": "UNCLEAN",
        "dirty": False,
        "dirty_scope": "all receipt-pinned build inputs were clean and byte-matched source_commit; unrelated checkout edits were not build inputs",
        "build_id": args.build_id,
        "source_commit": commit,
        "source_files_sha256": {name: sha256(REPO / name) for name in SOURCE_FILES},
        "physical_runner_sha256": sha256(REPO / "scripts/run_rdram_probe_physical.py"),
        "rom_path": str(rom),
        "rom_bytes": len(rom_bytes),
        "rom_sha256": sha256(rom),
        "elf_path": str(elf),
        "elf_sha256": sha256(elf),
        "build_dir": str(build_dir),
        "build_log_path": str(log_path),
        "build_log_sha256": sha256(log_path),
        "toolchain_root": str(toolchain),
        "toolchain_gcc_version": subprocess.check_output(
            [str(toolchain / "bin/mips64-elf-gcc"), "--version"], text=True
        ).splitlines()[0],
        "case_list_path": str(case_path),
        "case_list_sha256": manifest_hash,
        "case_list_file_sha256": sha256(case_path),
        "preregistration_path": str(prereg_path),
        "preregistration_sha256": canonical_sha256(prereg),
        "preregistration_file_sha256": sha256(prereg_path),
        "rom_rebuilt_byte_identical": True,
        "rebuilt_rom_path": str(rebuilt_rom),
        "rebuilt_rom_sha256": sha256(rebuilt_rom),
        "physical_upload_performed": False,
        "physical_measurement_performed": False,
        "emulator_execution": False,
        "gpu_training": False,
        "independent_review": False,
        "residuals": [
            "The host build is not evidence of behavior on a physical console.",
            "Ares functional execution is a separate best-effort check and cannot replace the Lead's locked run.",
            "Capture remains UNCLEAN and has no independent review or clean-data claim.",
            "This test does not cover streaming workloads, other consoles, tokens per second, or field isolation.",
        ],
        "physical_run_recipe": {
            "runner": "scripts/run_rdram_probe_physical.py",
            "done_prefix": "T64RAS,DONE,status=passed",
            "capture_root": "/Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-pak-ras-rowpair",
            "lock": "canonical shared SC64 lock via sc64_session",
            "rom_readback": "required byte-for-byte SHA-256 check after capture",
            "teardown": "park ROM teardown with the shared lock procedure",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in
                      ("schema", "evidence_class", "label", "build_id", "source_commit", "rom_sha256")},
                     indent=2, sort_keys=True))
    print(f"receipt_sha256={sha256(output)} path={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
