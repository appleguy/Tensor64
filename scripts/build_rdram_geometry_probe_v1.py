#!/usr/bin/env python3
"""Build the B-P2 v2 RDRAM geometry probe ROM from committed sources.

Refuses dirty sources.  Output (ROM, ELF, case_list.json, build_receipt.json)
goes to /Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_bp2_v2/ by
default.  Host-only: no console access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "benchmarks" / "n64" / "rdram_geometry_probe"
N64 = ROOT / "benchmarks" / "n64"
DEFAULT_OUT = Path("/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_bp2_v2")
SOURCES = [
    PROBE / "main.c", PROBE / "main_stability.c", PROBE / "gen_cases.py", PROBE / "Makefile",
    PROBE / "verify_capture.py", PROBE / "verify_stability_capture.py", Path(__file__).resolve(),
    N64 / "crash_recovery.c", N64 / "crash_recovery.h", N64 / "sc64aux.c", N64 / "sc64aux.h",
    N64 / "gen_pi_payload.py", N64 / "patch_telemetry_rom_header.py",
]
SESSION_ESTIMATE_S = 90


def run(cmd, **kw) -> str:
    return subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw).stdout


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(SOURCES):
        h.update(str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, help="new private output directory; defaults depend on suite")
    ap.add_argument("--n64-inst", default=os.environ.get("N64_INST", "/Users/tech/.local/share/n64-toolchain"))
    ap.add_argument("--allow-dirty", action="store_true", help="test builds only; the build id is marked dirty")
    ap.add_argument("--suite", choices=("geometry", "boundary"), default="geometry")
    args = ap.parse_args()

    guard = subprocess.run([str(ROOT / "scripts" / "check_upstream_main_only.sh")], cwd=ROOT,
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if guard.returncode:
        print("warning: optional upstream-main check failed; continuing per repository instructions: "
              + guard.stdout.strip(), file=sys.stderr)
    paths = [str(p.relative_to(ROOT)) for p in SOURCES]
    dirty = run(["git", "status", "--porcelain", "--"] + paths, cwd=ROOT).strip()
    if dirty and not args.allow_dirty:
        print("refusing to build: dirty sources:\n" + dirty, file=sys.stderr)
        return 1
    commit = run(["git", "rev-parse", "--short=9", "HEAD"], cwd=ROOT).strip()
    shash = source_hash()
    build_id = f"{commit}-{shash[:12]}-{args.suite}" + ("-dirty" if dirty else "")

    out = args.output or (DEFAULT_OUT.with_name("build_boundary_v1") if args.suite == "boundary" else DEFAULT_OUT)
    if out.exists():
        print(f"refusing to overwrite preserved build directory: {out}", file=sys.stderr)
        return 1
    obj = out / "obj"
    obj.mkdir(parents=True)
    env = dict(os.environ, N64_INST=args.n64_inst)
    log = subprocess.run(
        ["make", "-C", str(PROBE), f"N64_INST={args.n64_inst}", f"BUILD_DIR={obj}",
         f"T64_RDGEO_BUILD_ID={build_id}", f"T64_RDGEO_SUITE={args.suite}", "-B", "all"],
        env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (out / "build.log").write_text(log.stdout, encoding="utf-8")
    if log.returncode:
        print(log.stdout[-3000:], file=sys.stderr)
        return log.returncode
    if "warning:" in log.stdout:
        print("compiler warnings present; see build.log", file=sys.stderr)
    rom = out / "t64_rdram_geometry.z64"
    elf = out / "t64_rdram_geometry.elf"
    shutil.copyfile(PROBE / "t64_rdram_geometry.z64", rom)
    (PROBE / "t64_rdram_geometry.z64").unlink()
    shutil.copyfile(obj / "t64_rdram_geometry.elf", elf)
    run([sys.executable, str(N64 / "patch_telemetry_rom_header.py"), str(rom)])
    shutil.copyfile(PROBE / "case_list.json", out / "case_list.json")

    receipt = {
        "schema": "t64_rdram_geometry_build_v1",
        "build_id": build_id,
        "suite": args.suite,
        "git_commit": run(["git", "rev-parse", "HEAD"], cwd=ROOT).strip(),
        "source_hash_sha256": shash,
        "sources": {str(p.relative_to(ROOT)): sha256(p) for p in sorted(SOURCES)},
        "rom": {"path": str(rom), "sha256": sha256(rom), "bytes": rom.stat().st_size},
        "elf": {"path": str(elf), "sha256": sha256(elf)},
        "case_list_sha256": sha256(out / "case_list.json"),
        "case_count": len(json.loads((out / "case_list.json").read_text())["cases"]),
        "toolchain": run([f"{args.n64_inst}/bin/mips64-elf-gcc", "--version"]).splitlines()[0],
        "sdk_files_sha256": {name: sha256(Path(args.n64_inst) / name) for name in
                             ("include/n64.mk", "mips64-elf/include/n64sys.h", "mips64-elf/include/dma.h", "mips64-elf/lib/libdragon.a")},
        "session_estimate_seconds": SESSION_ESTIMATE_S,
        "dirty": bool(dirty),
    }
    (out / "build_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("build_id", "rom", "case_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
