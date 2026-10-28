#!/usr/bin/env python3
"""Build the host-only stock RDRAM timing probe and write its provenance receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "benchmarks/n64/rdram_stock_timing_probe"
PREDICTION = ROOT / "docs/research_notes/rdram_stock_timing_prediction_v1.json"
DEFAULT_OUT = Path("/Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v3")
ROM_IN_REPO = PROBE / "t64_rdram_stock_probe.z64"
HEAP_LIMIT = 0x80000
SOURCES = [
    Path("scripts/build_rdram_stock_timing_probe.py"),
    Path("benchmarks/n64/rdram_stock_timing_probe/main.c"),
    Path("benchmarks/n64/rdram_stock_timing_probe/Makefile"),
    Path("benchmarks/n64/rdram_stock_timing_probe/gen_cases.py"),
    Path("benchmarks/n64/rdram_stock_timing_probe/verify_capture.py"),
    Path("benchmarks/n64/rdram_stock_timing_probe/test_verify_capture.py"),
    Path("benchmarks/n64/rdram_stock_timing_probe/test_physical_runner_preflight.py"),
    Path("scripts/run_rdram_probe_physical.py"),
    Path("benchmarks/n64/crash_recovery.c"),
    Path("benchmarks/n64/crash_recovery.h"),
    Path("benchmarks/n64/sc64aux.c"),
    Path("benchmarks/n64/sc64aux.h"),
    Path("benchmarks/n64/gen_pi_payload.py"),
    Path("docs/research_notes/rdram_stock_timing_prediction_v1.json"),
]


def run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json_sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def source_sha() -> str:
    digest = hashlib.sha256()
    for rel in sorted(SOURCES):
        path = ROOT / rel
        digest.update(rel.as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def inspect_elf_layout(elf: Path, objdump: Path) -> tuple[str, int]:
    result = subprocess.run([str(objdump), "-h", str(elf)], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"objdump failed:\n{result.stdout}")
    sections = []
    lines = result.stdout.splitlines()
    for index, line in enumerate(lines[:-1]):
        match = re.match(r"\s*\d+\s+(\.\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+", line)
        if not match or "ALLOC" not in lines[index + 1]:
            continue
        name, size_hex, vma_hex = match.groups()
        size = int(size_hex, 16)
        if size == 0:
            continue
        vma = int(vma_hex, 16)
        physical = vma & 0x1FFFFFFF
        end = physical + size
        sections.append({"name": name, "size": size, "vma": vma, "physical_start": physical, "physical_end": end})
        if end > HEAP_LIMIT:
            raise RuntimeError(f"ELF allocated section {name} ends at 0x{end:x}, beyond heap limit 0x{HEAP_LIMIT:x}")
    if not sections:
        raise RuntimeError("objdump did not report any allocated ELF sections")
    return result.stdout, max(section["physical_end"] for section in sections)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n64-inst", default=os.environ.get("N64_INST", "/Users/tech/.local/share/n64-toolchain"))
    parser.add_argument("--allow-dirty", action="store_true", help="allow a local exploratory build; receipt is marked dirty")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        print(f"refusing to replace existing output directory: {output}", file=sys.stderr)
        return 2
    if not Path(args.n64_inst, "include/n64.mk").is_file():
        print(f"libdragon n64.mk not found under N64_INST={args.n64_inst}", file=sys.stderr)
        return 2
    if ROM_IN_REPO.exists():
        print(f"refusing to overwrite existing build artifact: {ROM_IN_REPO}", file=sys.stderr)
        return 2

    guard = run([str(ROOT / "scripts/check_upstream_main_only.sh")], cwd=ROOT)
    if guard.returncode:
        print(guard.stdout, file=sys.stderr)
        return guard.returncode

    source_paths = [p.as_posix() for p in SOURCES]
    dirty_result = run(["git", "status", "--porcelain", "--", *source_paths], cwd=ROOT)
    if dirty_result.returncode:
        print(dirty_result.stdout, file=sys.stderr)
        return dirty_result.returncode
    dirty = bool(dirty_result.stdout.strip())
    if dirty and not args.allow_dirty:
        print("refusing to build dirty source paths; commit the probe or use --allow-dirty for a local check:\n" +
              dirty_result.stdout, file=sys.stderr)
        return 1

    source_digest = source_sha()
    commit = run(["git", "rev-parse", "--short=9", "HEAD"], cwd=ROOT)
    if commit.returncode:
        print(commit.stdout, file=sys.stderr)
        return commit.returncode
    commit_id = commit.stdout.strip()
    commit_full = run(["git", "rev-parse", "HEAD"], cwd=ROOT)
    if commit_full.returncode:
        print(commit_full.stdout, file=sys.stderr)
        return commit_full.returncode
    commit_full_id = commit_full.stdout.strip()
    build_id = f"{commit_id}-{source_digest[:12]}" + ("-dirty" if dirty else "")
    output.mkdir(parents=True)
    obj = output / "obj"
    obj.mkdir()
    test_env = dict(os.environ)
    test_env["PYTHONDONTWRITEBYTECODE"] = "1"
    test = run([sys.executable, "-m", "unittest", "discover", "-s", str(PROBE), "-p", "test_*.py", "-v"],
               cwd=ROOT, env=test_env)
    (output / "host-tests.log").write_text(test.stdout, encoding="utf-8")
    if test.returncode:
        print(test.stdout, file=sys.stderr)
        return test.returncode

    env = dict(os.environ)
    env["N64_INST"] = args.n64_inst
    build_cmd = ["make", "-C", str(PROBE), f"N64_INST={args.n64_inst}", f"BUILD_DIR={obj}",
                 f"T64_RDSTOCK_BUILD_ID={build_id}", "-B", "all"]
    build = run(build_cmd, cwd=ROOT, env=env)
    (output / "build.log").write_text(build.stdout, encoding="utf-8")
    if build.returncode:
        print(build.stdout[-5000:], file=sys.stderr)
        return build.returncode
    if "warning:" in build.stdout.lower():
        print("compiler warning(s) present; inspect build.log", file=sys.stderr)
    if not ROM_IN_REPO.is_file():
        print("make succeeded but did not produce the expected ROM", file=sys.stderr)
        return 2

    rom = output / "t64_rdram_stock_probe.z64"
    shutil.copyfile(ROM_IN_REPO, rom)
    ROM_IN_REPO.unlink()
    elf_source = obj / "t64_rdram_stock_probe.elf"
    if not elf_source.is_file():
        print("make succeeded but did not produce the expected ELF", file=sys.stderr)
        return 2
    shutil.copyfile(elf_source, output / elf_source.name)
    objdump = Path(args.n64_inst) / "bin/mips64-elf-objdump"
    try:
        section_map, max_phys_end = inspect_elf_layout(elf_source, objdump)
    except (OSError, RuntimeError) as exc:
        print(f"ELF layout check failed: {exc}", file=sys.stderr)
        return 2
    (output / "elf_sections.txt").write_text(section_map, encoding="utf-8")
    case_source = obj / "case_list.json"
    pi_source = obj / "fsroot/stock_pi.bin"
    if not case_source.is_file() or not pi_source.is_file():
        print("make succeeded but omitted case list or PI payload", file=sys.stderr)
        return 2
    shutil.copyfile(case_source, output / "case_list.json")
    shutil.copyfile(pi_source, output / "stock_pi.bin")
    case_list = json.loads((output / "case_list.json").read_text(encoding="utf-8"))
    prediction_sha = sha256(PREDICTION)
    if source_sha() != source_digest:
        print("a source input changed during the build; refusing to issue a receipt", file=sys.stderr)
        return 2
    receipt = {
        "schema": "t64_rdram_stock_build_receipt_v1",
        "build_id": build_id,
        "source_commit": commit_id,
        "source_commit_full": commit_full_id,
        "source_sha256": source_digest,
        "source_paths": source_paths,
        "rom": str(rom),
        "rom_sha256": sha256(rom),
        "rom_bytes": rom.stat().st_size,
        "physical_runner_path": "scripts/run_rdram_probe_physical.py",
        "physical_runner_sha256": sha256(ROOT / "scripts/run_rdram_probe_physical.py"),
        "elf_sha256": sha256(output / elf_source.name),
        "elf_section_map_sha256": sha256(output / "elf_sections.txt"),
        "elf_max_allocated_phys_end": max_phys_end,
        "heap_limit_phys": HEAP_LIMIT,
        "case_list_sha256": canonical_json_sha(case_list),
        "prediction_path": str(PREDICTION),
        "prediction_sha256": prediction_sha,
        "pi_asset_sha256": sha256(output / "stock_pi.bin"),
        "case_count": len(case_list["cases"]),
        "repetitions": case_list["reps"],
        "dirty_sources": dirty,
        "physical_run_performed": False,
        "build_command": build_cmd,
    }
    (output / "build_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in ("build_id", "rom", "rom_sha256", "case_count", "repetitions")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
