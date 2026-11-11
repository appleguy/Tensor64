#!/usr/bin/env python3
"""Create a pinned SC64 idle ROM and publish its digest-pinned teardown copy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/sc64_park")
DEFAULT_OUTPUT = PRIVATE_ROOT / "v2"
SOURCE_ROOT = ROOT / "benchmarks/n64/sc64_park"
SOURCES = [
    SOURCE_ROOT / "main.c",
    SOURCE_ROOT / "Makefile",
    ROOT / "benchmarks/n64/sc64aux.c",
    ROOT / "benchmarks/n64/sc64aux.h",
    ROOT / "benchmarks/n64/crash_recovery.c",
    ROOT / "benchmarks/n64/crash_recovery.h",
    ROOT / "benchmarks/n64/hardware_telemetry.h",
    ROOT / "benchmarks/n64/common/t64_status.c",
    ROOT / "benchmarks/n64/common/t64_status.h",
]


def zhash(path: Path) -> str:
    cp = subprocess.run(["zhash", str(path)], check=True, text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return cp.stdout.strip().split()[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-publish", action="store_true", help="build without changing the pinned park image")
    args = parser.parse_args()
    out = args.output.expanduser().resolve()
    if not out.is_relative_to(PRIVATE_ROOT.resolve()):
        raise SystemExit(f"output must be under {PRIVATE_ROOT}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)

    inst = Path(os.environ.get("N64_INST", str(Path.home() / ".local/share/n64-toolchain"))).expanduser().resolve()
    env = dict(os.environ)
    env["PATH"] = str(inst / "bin") + os.pathsep + env.get("PATH", "")
    scratch_root = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign")
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sc64-park-", dir=scratch_root) as temp:
        work = Path(temp)
        (work / "toolchain").symlink_to(inst, target_is_directory=True)
        env["N64_INST"] = "toolchain"
        repo_copy = work / "repo"
        (repo_copy / "benchmarks/n64").mkdir(parents=True)
        for name in ("sc64aux.c", "sc64aux.h", "crash_recovery.c", "crash_recovery.h", "hardware_telemetry.h"):
            shutil.copyfile(ROOT / "benchmarks/n64" / name, repo_copy / "benchmarks/n64" / name)
        shutil.copytree(ROOT / "benchmarks/n64/common", repo_copy / "benchmarks/n64/common")
        source_copy = work / "src"
        shutil.copytree(SOURCE_ROOT, source_copy)
        for name in ("sc64aux.h", "crash_recovery.h"):
            shutil.copyfile(ROOT / "benchmarks/n64" / name, work / name)
        shutil.copytree(ROOT / "benchmarks/n64/common", work / "common")
        (work / "obj").mkdir()
        subprocess.run(
            ["make", "-f", "src/Makefile", "-j4", "PROJECT_ROOT=repo",
             "SOURCE_DIR=src", "BUILD_DIR=obj", "ROM_BUILD_ID=t64_sc64_park", "all"],
            cwd=work, env=env, check=True,
        )
        built = work / "t64_sc64_park.z64"
        if not built.is_file():
            raise SystemExit("park ROM was not produced")
        rom = out / "t64_sc64_park.z64"
        shutil.copyfile(built, rom)

    current_rom = PRIVATE_ROOT / "current.z64"
    current_pin = PRIVATE_ROOT / "current.sha256"
    current_rom.parent.mkdir(parents=True, exist_ok=True)
    digest = zhash(rom)
    if not args.no_publish:
        for target, content in ((current_rom, rom.read_bytes()), (current_pin, f"{digest}  current.z64\n".encode("ascii"))):
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as stream:
                temp_path = Path(stream.name)
                stream.write(content)
            temp_path.replace(target)

    manifest = {
        "schema": "t64-sc64-park-rom-build-v1",
        "repository_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {str(path.relative_to(ROOT)): zhash(path) for path in SOURCES},
        "toolchain": {
            "n64_mk_sha256": zhash(inst / "include/n64.mk"),
            "mips64_elf_gcc_sha256": zhash(inst / "bin/mips64-elf-gcc"),
            "libdragon_archive_sha256": zhash(inst / "mips64-elf/lib/libdragon.a"),
        },
        "rom": {"path": str(rom), "sha256": digest, "bytes": rom.stat().st_size},
        "teardown_copy": {"path": str(current_rom), "sha256_file": str(current_pin)},
        "physical_upload_performed": False,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    subprocess.run(["zhash", str(rom)], check=True)
    print(f"park ROM sha256: {digest}")
    print(f"manifest: {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
