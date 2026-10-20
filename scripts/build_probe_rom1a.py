#!/usr/bin/env python3
"""Build Probe ROM 1a and write an immutable local build manifest."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "benchmarks" / "n64" / "probe_rom1a"
DEFAULT_OUTPUT = Path("/Volumes/NVM/AI Coding Projects/Tensor64-work/probe-rom1a-20261019-bb6e")
DEFAULT_OBJ = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64-probe-rom1a-20261019-bb6e-obj")


def run(cmd: list[str], *, cwd: Path = ROOT, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(cmd, cwd=cwd, env=env, text=True, check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return result.stdout


def zhash(path: Path) -> str:
    output = run(["zhash", str(path)])
    return output.split()[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--obj", type=Path, default=DEFAULT_OBJ)
    parser.add_argument("--n64-inst", type=Path,
                        default=Path(os.environ["N64_INST"]) if os.environ.get("N64_INST") else None)
    args = parser.parse_args()
    if args.n64_inst is None:
        raise SystemExit("provide --n64-inst or N64_INST pointing to a visible NVM toolchain")
    output = args.output.resolve()
    obj = args.obj.resolve()
    # Not resolve(): the toolchain symlink targets a path with spaces, which breaks libdragon's n64.mk include.
    n64_inst = args.n64_inst.absolute()
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")
    if obj.exists():
        raise SystemExit(f"refusing to overwrite existing object directory: {obj}")
    if (PROJECT / "probe_rom1a.z64").exists():
        raise SystemExit("refusing to overwrite existing probe_rom1a.z64")
    if not (n64_inst / "bin" / "n64tool").is_file():
        raise SystemExit(f"native n64tool not found under {n64_inst}")
    run(["bash", "scripts/check_upstream_main_only.sh"])

    source_files = [
        PROJECT / "Makefile",
        PROJECT / "main.c",
        PROJECT / "rsp_i4_probe.S",
        PROJECT / "oracle_contract.h",
        PROJECT / "manifest.json",
        ROOT / "benchmarks" / "n64" / "hardware_telemetry.h",
        ROOT / "benchmarks" / "n64" / "sc64aux.h",
        ROOT / "benchmarks" / "n64" / "crash_recovery.h",
        ROOT / "benchmarks" / "n64" / "kernels" / "rsp_scaled_i4.S",
        ROOT / "benchmarks" / "n64" / "hardware_telemetry.c",
        ROOT / "benchmarks" / "n64" / "sc64aux.c",
        ROOT / "benchmarks" / "n64" / "crash_recovery.c",
    ]
    source_args = [str(path.relative_to(ROOT)) for path in source_files]
    for diff_args in (["git", "diff", "--quiet", "--"],
                      ["git", "diff", "--cached", "--quiet", "--"]):
        result = subprocess.run(diff_args + source_args, cwd=ROOT, check=False)
        if result.returncode:
            raise SystemExit("a ROM 1a build dependency is tracked and dirty")

    commit = run(["git", "rev-parse", "HEAD"]).strip()
    rom_build_id = f"t64rom1:{commit[:24]}"
    env = dict(os.environ)
    env["N64_INST"] = str(n64_inst)
    env["PATH"] = str(n64_inst / "bin") + os.pathsep + env.get("PATH", "")
    obj.mkdir(parents=True, exist_ok=True)
    rom_source = PROJECT / "probe_rom1a.z64"
    elf_source = obj / "probe_rom1a.elf"
    try:
        build_log = run([
            "make", "-C", str(PROJECT),
            f"BUILD_DIR={obj}",
            f"ROM_BUILD_ID={rom_build_id}",
            "all",
        ], env=env)
    except BaseException:
        if rom_source.exists():
            rom_source.unlink()
        raise
    if not rom_source.is_file() or not elf_source.is_file():
        if rom_source.exists():
            rom_source.unlink()
        raise SystemExit("native build did not produce both ROM and ELF")
    rom_stage = obj / "probe_rom1a.bundle.z64"
    elf_stage = obj / "probe_rom1a.bundle.elf"
    rom_stage.write_bytes(rom_source.read_bytes())
    elf_stage.write_bytes(elf_source.read_bytes())
    rom_source.unlink()
    run([sys.executable, str(ROOT / "benchmarks" / "n64" / "patch_telemetry_rom_header.py"),
         str(rom_stage)])

    data = rom_stage.read_bytes()
    if data[0x3B:0x3E] != b"NZL":
        raise SystemExit("ROM does not carry the required 32 KiB SRAM marker")
    if rom_build_id.encode() not in data:
        raise SystemExit("ROM is missing its build identity")

    static_manifest = json.loads((PROJECT / "manifest.json").read_text(encoding="utf-8"))
    manifest = {
        **static_manifest,
        "artifact_kind": "tensor64_probe_rom1a_native_build",
        "source_commit": commit,
        "build_dependencies_clean": True,
        "rom_build_id": rom_build_id,
        "build_command": f"make -C benchmarks/n64/probe_rom1a BUILD_DIR={obj} ROM_BUILD_ID={rom_build_id}",
        "source_sha256": {str(path.relative_to(ROOT)): zhash(path) for path in source_files},
        "toolchain": {
            "prefix": str(n64_inst),
            "n64tool_sha256": zhash(n64_inst / "bin" / "n64tool"),
            "mips_gcc": run([str(n64_inst / "bin" / "mips64-elf-gcc"), "--version"], env=env).splitlines()[0],
            "n64_mk_sha256": zhash(n64_inst / "include" / "n64.mk"),
            "libdragon_sha256": zhash(n64_inst / "mips64-elf" / "lib" / "libdragon.a"),
        },
        "rom": {
            "path": str(output / rom_stage.name.replace(".bundle", "")),
            "sha256": zhash(rom_stage),
            "bytes": rom_stage.stat().st_size,
            "save_header_0x3b_0x3e": data[0x3B:0x3E].hex(),
        },
        "elf": {
            "path": str(output / elf_stage.name.replace(".bundle", "")),
            "sha256": zhash(elf_stage),
            "bytes": elf_stage.stat().st_size,
        },
        "physical_upload_performed": False,
        "physical_measurement_taken": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "build.log").write_text(build_log, encoding="utf-8")
    rom_path = output / "probe_rom1a.z64"
    elf_path = output / "probe_rom1a.elf"
    rom_stage.replace(rom_path)
    elf_stage.replace(elf_path)
    temp = output / "manifest.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, output / "manifest.json")
    print(json.dumps({"rom": str(rom_path), "rom_sha256": manifest["rom"]["sha256"],
                      "elf": str(elf_path), "manifest": str(output / "manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
