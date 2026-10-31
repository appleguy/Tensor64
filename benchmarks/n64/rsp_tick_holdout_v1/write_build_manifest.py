#!/usr/bin/env python3
"""Create a non-overwritable exact HOST build/input hash receipt."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DEFAULT_N64_INST = "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain"
ROM_SOURCE_COMMIT = "dbe307e0f4ecbc2ab4631727a9dd30474cd3db29"
DEST = HERE / "build_manifest_v2.json"


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_digest(root: Path):
    digest = hashlib.sha256()
    count = total = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix().encode()
        content_hash = bytes.fromhex(sha(path))
        size = path.stat().st_size
        digest.update(rel + b"\0" + size.to_bytes(8, "big") + content_hash)
        count += 1
        total += size
    return {"sha256_tree": digest.hexdigest(), "files": count, "bytes": total}


def record(root: Path, paths):
    def label(path):
        try:
            return str(path.relative_to(root))
        except ValueError:
            return str(path)
    return [{"path": label(path), "sha256": sha(path),
             "bytes": path.stat().st_size} for path in paths]


def main():
    if DEST.exists():
        raise SystemExit("refusing to overwrite immutable build manifest")
    n64_inst = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_N64_INST).resolve()
    if not (HERE / "rsp_tick_holdout_v1_v2.z64").is_file():
        raise SystemExit("ROM has not been built")
    local_sources = [HERE / name for name in (
        "Makefile", "SPEC.md", "main.c", "parse_capture.py", "predict.py",
        "rsp_tick_holdout_0000.S", "rsp_tick_holdout_0128.S",
        "rsp_tick_holdout_0512.S", "rsp_tick_holdout_2048.S",
        "build_v2.log", "build_v2.commands.txt",
    )]
    shared_sources = [ROOT / name for name in (
        "benchmarks/n64/crash_recovery.c", "benchmarks/n64/crash_recovery.h",
        "benchmarks/n64/hardware_telemetry.h", "benchmarks/n64/sc64aux.c",
        "benchmarks/n64/sc64aux.h",
    )]
    binaries = [HERE / "rsp_tick_holdout_v1_v2.z64", HERE / "build_v2/rsp_tick_holdout_v1_v2.elf"]
    imem = [HERE / f"build_v2/rsp_tick_holdout_{mode}.imem.bin"
            for mode in ("0000", "0128", "0512", "2048")]
    if any(not path.is_file() for path in local_sources + shared_sources + binaries + imem):
        raise SystemExit("one or more source/build/hash inputs are missing")
    tools = [n64_inst / "bin" / name for name in (
        "mips64-elf-gcc", "mips64-elf-as", "mips64-elf-ld",
        "mips64-elf-objcopy", "mips64-elf-size", "n64tool", "n64elfcompress",
    )]
    support = [n64_inst / "include/n64.mk"] + [
        n64_inst / "mips64-elf/lib" / name for name in
        ("libdragon.a", "libdragonsys.a", "n64.ld", "rsp.ld")
    ]
    if any(not path.is_file() for path in tools + support):
        raise SystemExit("toolchain support input missing")
    payload = {
        "evidence": "HOST build artifact; no emulator or physical execution",
        "fixture": "T64-TICK-HOLDOUT-LAUNCH-HALT-V1",
        "rom_source_commit": ROM_SOURCE_COMMIT,
        "rom_build_id": "T64_TICK_HOLDOUT_LAUNCH_HALT_V1_HOST_V2",
        "build_command": "make -B -C benchmarks/n64/rsp_tick_holdout_v1 N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain TH_BUILD_ID=T64_TICK_HOLDOUT_LAUNCH_HALT_V1_HOST_V2 BUILD_DIR=build_v2 TH_ROM_NAME=rsp_tick_holdout_v1_v2",
        "build_log": "benchmarks/n64/rsp_tick_holdout_v1/build_v2.log",
        "command_expansion": "benchmarks/n64/rsp_tick_holdout_v1/build_v2.commands.txt",
        "rom": record(ROOT, binaries),
        "rsp_microcode_imem_bytes": record(ROOT, imem),
        "capture_parser": record(ROOT, [HERE / "parse_capture.py"]),
        "source_inputs": record(ROOT, local_sources + shared_sources),
        "toolchain": {
            "install_path": str(n64_inst),
            "version": {"gcc": "mips64-elf-gcc 16.2.0", "assembler": "GNU assembler 2.45"},
            "full_install_tree": tree_digest(n64_inst),
            "executables": record(ROOT, tools),
            "build_support": record(ROOT, support),
        },
        "limitations": [
            "Build identity does not prove ROM upload or execution.",
            "RSP .text bytes are extracted from each linked microcode ELF.",
            "CPU launch/poll overhead remains uncalibrated; predictions are SIM only.",
        ],
    }
    data = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()
    DEST.write_bytes(data)
    print(json.dumps({"path": str(DEST.relative_to(ROOT)),
                      "sha256": hashlib.sha256(data).hexdigest(),
                      "toolchain_tree": payload["toolchain"]["full_install_tree"]}))


if __name__ == "__main__":
    main()
