#!/usr/bin/env python3
"""Build the RDRAM console suite ROM and write a provenance receipt.

Runs the host verifier tests, builds one stock-settings ROM with the libdragon
toolchain, checks that every allocated ELF section stays inside the chip-0
recovery island, and records ROM, source, case-list, asset and tool hashes.
"""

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
PROBE = ROOT / "benchmarks/n64/rdram_console_suite"
sys.path.insert(0, str(PROBE))
import pi_profile  # noqa: E402

ROM_IN_REPO = PROBE / "t64_rdram_console_suite.z64"
HEAP_LIMIT = 0x80000
SOURCE_PATHS = [
    Path("scripts/build_rdram_console_suite.py"),
    Path("scripts/run_rdram_console_suite_physical.py"),
    Path("benchmarks/n64/rdram_console_suite/main.c"),
    Path("benchmarks/n64/rdram_console_suite/pi_profile.py"),
    Path("benchmarks/n64/rdram_console_suite/test_pi_profile.py"),
    Path("benchmarks/n64/rdram_console_suite/verify_isolation.py"),
    Path("benchmarks/n64/rdram_console_suite/test_isolation_domains.py"),
    Path("benchmarks/n64/rdram_console_suite/Makefile"),
    Path("benchmarks/n64/rdram_console_suite/gen_cases.py"),
    Path("benchmarks/n64/rdram_console_suite/verify_capture.py"),
    Path("benchmarks/n64/rdram_console_suite/test_verify_capture.py"),
    Path("benchmarks/n64/rdram_console_suite/t64_stack_entry.S"),
    Path("benchmarks/n64/rdram_console_suite/README.md"),
    Path("benchmarks/n64/crash_recovery.c"),
    Path("benchmarks/n64/crash_recovery.h"),
    Path("benchmarks/n64/hardware_telemetry.h"),
    Path("benchmarks/n64/sc64aux.c"),
    Path("benchmarks/n64/sc64aux.h"),
    Path("benchmarks/n64/common/t64_status.c"),
    Path("benchmarks/n64/common/t64_status.h"),
    Path("benchmarks/n64/gen_pi_payload.py"),
]


def run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json_sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def source_sha(paths: list[str]) -> str:
    digest = hashlib.sha256()
    for rel in sorted(paths):
        path = ROOT / rel
        digest.update(rel.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def git_value(args: list[str]) -> str | None:
    cp = run(["git", *args], cwd=ROOT)
    return cp.stdout.strip() if cp.returncode == 0 else None


def inspect_elf_layout(elf: Path, objdump: Path, nm: Path) -> tuple[str, int, str]:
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
        sections.append({"name": name, "size": size, "vma": vma,
                         "physical_start": physical, "physical_end": end})
        if end > HEAP_LIMIT:
            raise RuntimeError(f"ELF allocated section {name} ends at 0x{end:x}, "
                               f"beyond the island heap limit 0x{HEAP_LIMIT:x}")
    if not sections:
        raise RuntimeError("objdump did not report any allocated ELF sections")
    symbols = subprocess.run([str(nm), str(elf)], text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, check=False)
    stack = ""
    for line in symbols.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] == "__stack":
            stack = parts[0]
            break
    if not stack:
        raise RuntimeError("ELF does not define __stack")
    if (int(stack, 16) & 0x1FFFFFFF) != 0x1F0000:
        raise RuntimeError(f"stack symbol {stack} is not the island top 0x801F0000")
    return result.stdout, max(section["physical_end"] for section in sections), stack


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pi-profile", choices=tuple(pi_profile.PROFILES), default=pi_profile.DEFAULT,
                    help="E3fix (default) or explicit stock-gateware comparison")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--n64-inst", default=os.environ.get("N64_INST", "/Users/tech/.local/share/n64-toolchain"))
    ap.add_argument("--source-commit", help="suite branch commit when the tree is an archive without .git")
    ap.add_argument("--source-dirty", action="store_true", help="record an intentionally dirty archive")
    args = ap.parse_args()

    output = args.output.expanduser().resolve()
    if output.exists():
        print(f"refusing to replace existing output directory: {output}", file=sys.stderr)
        return 2
    if not Path(args.n64_inst, "include/n64.mk").is_file():
        print(f"libdragon n64.mk not found under N64_INST={args.n64_inst}", file=sys.stderr)
        return 2
    missing = [rel.as_posix() for rel in SOURCE_PATHS if not (ROOT / rel).is_file()]
    if missing:
        print(f"missing sources: {missing}", file=sys.stderr)
        return 2
    if ROM_IN_REPO.exists():
        print(f"refusing to overwrite existing build artifact: {ROM_IN_REPO}", file=sys.stderr)
        return 2

    paths = [p.as_posix() for p in SOURCE_PATHS]
    source_digest = source_sha(paths)
    git_head = args.source_commit or git_value(["rev-parse", "HEAD"]) or "archive"
    git_short = git_head[:9] if git_head != "archive" else "archive"
    dirty = args.source_dirty or bool((git_value(["status", "--porcelain"]) or "").strip())
    build_id = f"{git_short}-{source_digest[:12]}" + ("-dirty" if dirty else "") + "-" + args.pi_profile

    output.mkdir(parents=True)
    obj = output / "obj"
    obj.mkdir()
    test_env = dict(os.environ)
    test_env["PYTHONDONTWRITEBYTECODE"] = "1"
    test = run([sys.executable, "-m", "unittest", "discover", "-s", str(PROBE),
                "-p", "test_*.py", "-v"], cwd=ROOT, env=test_env)
    (output / "host-tests.log").write_text(test.stdout, encoding="utf-8")
    if test.returncode:
        print(test.stdout[-6000:], file=sys.stderr)
        return test.returncode

    env = dict(os.environ)
    env["N64_INST"] = args.n64_inst
    build_cmd = ["make", "-C", str(PROBE), f"N64_INST={args.n64_inst}", f"BUILD_DIR={obj}",
                 f"T64_RDSUITE_BUILD_ID={build_id}", f"T64_SUITE_PWD={pi_profile.PROFILES[args.pi_profile][1][1]}", "-B", "all"]
    build = run(build_cmd, cwd=ROOT, env=env)
    (output / "build.log").write_text(build.stdout, encoding="utf-8")
    if build.returncode:
        print(build.stdout[-6000:], file=sys.stderr)
        return build.returncode
    if "warning:" in build.stdout.lower():
        print("compiler warning(s) present; inspect build.log", file=sys.stderr)
    if not ROM_IN_REPO.is_file():
        print("make succeeded but did not produce the expected ROM", file=sys.stderr)
        return 2

    rom = output / "t64_rdram_console_suite.z64"
    shutil.copyfile(ROM_IN_REPO, rom)
    ROM_IN_REPO.unlink()
    elf_source = obj / "t64_rdram_console_suite.elf"
    if not elf_source.is_file():
        print("make succeeded but did not produce the expected ELF", file=sys.stderr)
        return 2
    shutil.copyfile(elf_source, output / elf_source.name)
    objdump = Path(args.n64_inst) / "bin/mips64-elf-objdump"
    nm = Path(args.n64_inst) / "bin/mips64-elf-nm"
    try:
        section_map, max_phys_end, stack_symbol = inspect_elf_layout(elf_source, objdump, nm)
    except (OSError, RuntimeError) as exc:
        print(f"ELF layout check failed: {exc}", file=sys.stderr)
        return 2
    (output / "elf_sections.txt").write_text(section_map, encoding="utf-8")
    case_source = obj / "case_list.json"
    pi_source = obj / "fsroot/suite_pi.bin"
    if not case_source.is_file() or not pi_source.is_file():
        print("make succeeded but omitted case list or PI payload", file=sys.stderr)
        return 2
    shutil.copyfile(case_source, output / "case_list.json")
    shutil.copyfile(pi_source, output / "suite_pi.bin")
    case_list = json.loads((output / "case_list.json").read_text(encoding="utf-8"))
    rom_bytes = rom.read_bytes()
    if b"rom=t64_rdram_console_suite_v1" not in rom_bytes:
        print("ROM does not carry the expected START identity marker", file=sys.stderr)
        return 2
    if source_sha(paths) != source_digest:
        print("a source input changed during the build; refusing to issue a receipt", file=sys.stderr)
        return 2

    runner = ROOT / "scripts/run_rdram_console_suite_physical.py"
    verifier = PROBE / "verify_capture.py"
    receipt = {
        "schema": pi_profile.SCHEMA,
        "pi": pi_profile.describe(args.pi_profile),
        "pi_policy_sha256": sha256(PROBE / "pi_profile.py"),
        "build_id": build_id,
        "source_commit": git_short,
        "source_commit_full": git_head,
        "source_tree": "git" if git_head != "archive" else "archive",
        "source_sha256": source_digest,
        "source_paths": paths,
        "source_dirty": dirty,
        "rom": str(rom),
        "rom_sha256": sha256(rom),
        "rom_bytes": rom.stat().st_size,
        "elf_sha256": sha256(output / elf_source.name),
        "elf_section_map_sha256": sha256(output / "elf_sections.txt"),
        "elf_max_allocated_phys_end": max_phys_end,
        "stack_symbol": stack_symbol,
        "heap_limit_phys": HEAP_LIMIT,
        "case_list_path": str(output / "case_list.json"),
        "case_list_sha256": canonical_json_sha(case_list),
        "case_list_file_sha256": sha256(output / "case_list.json"),
        "pi_asset_sha256": sha256(output / "suite_pi.bin"),
        "case_count": len(case_list["cases"]),
        "pattern_count": len(case_list["patterns"]),
        "retention_count": len(case_list["retention"]),
        "repetitions": case_list["reps"],
        "physical_runner_path": "scripts/run_rdram_console_suite_physical.py",
        "physical_runner_sha256": sha256(runner),
        "verifier_path": "benchmarks/n64/rdram_console_suite/verify_capture.py",
        "verifier_sha256": sha256(verifier),
        "toolchain": str(Path(args.n64_inst).resolve()),
        "toolchain_gcc_sha256": sha256(Path(args.n64_inst) / "bin/mips64-elf-gcc"),
        "build_command": build_cmd,
        "build_log_sha256": sha256(output / "build.log"),
        "configuration": {
            "profile": "stock_settings",
            "timing_register_writes": "none",
            "memory_size_bytes": 8 * 1024 * 1024,
            "expansion_pak_required": True,
            "count_hz_nominal": 46875000,
            "vi": "disabled during the run",
        },
        "physical_run_performed": False,
        "evidence_class": "HOST-BUILD",
    }
    (output / "build_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in
                      ("build_id", "rom", "rom_sha256", "case_count", "repetitions",
                       "elf_max_allocated_phys_end", "stack_symbol")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
