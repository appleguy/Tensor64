#!/usr/bin/env python3
"""Rebuild a pinned C2K staged ROM without re-exporting model weights or replay rows.

Copies an existing build's immutable assets and source into a new arm. A short
EMU arm can take prompt zero and a decode prefix; its oracle is sliced identically.
An SD arm keeps the source geometry, all prompts, and real SD mode intact.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import build_cdb3_console as build  # noqa: E402
from scripts import c2k_rsp_resident as resident  # noqa: E402

RECEIPT = "c2k-runtime-build-receipt-20261210.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=("baseline", *resident.MODES))
    parser.add_argument("--short", type=int, metavar="DECODE_TOKENS")
    args = parser.parse_args()
    base, out = args.baseline.resolve(), args.output.resolve()
    rec = json.loads((base / RECEIPT).read_text())
    rom = Path(rec["rom"])
    if build.digest(rom) != rec["rom_sha256"] or rom.parent != base:
        raise ValueError("unbound or changed baseline ROM")
    emu = rec["rom_mode"] == "emu"
    if rec["ctx"] != 256 or rec["rom_mode"] not in ("emu", "sd"):
        raise ValueError("this transform is for ctx256 C2K only")
    options = rec.get("speed_options", {})
    if "pi_pwd" not in options:
        raise ValueError("rebuild a baseline with explicit PI settings before transforming old ROMs")
    if options.get("rsp_residency", "baseline") != "baseline":
        raise ValueError("parent already has an RSP transform")
    if options.get("overlap_attn") or options.get("overlap_ffn"):
        raise ValueError("build overlapped variants directly with --rsp-residency paired")
    work, source = out / "build", out / "source"
    out.mkdir(parents=True)
    shutil.copytree(base / "source", source)
    fs = work / "obj/fsroot"
    shutil.copytree(base / "build/obj/fsroot", fs)
    cdir = source / build.b.CORE
    hashes0 = {str(p.relative_to(source)): build.digest(p) for p in sorted(source.rglob("*")) if p.is_file()}
    if args.short is not None:
        if not emu or not 0 < args.short <= rec["decode_tokens"]:
            raise ValueError("only an EMU decode prefix can be shortened")
        layout = cdir / "x5v6_cdb3_layout.h"
        text, n = re.subn(r"(?m)^#define CDB3_DECODE_TOKENS \d+u$",
                          f"#define CDB3_DECODE_TOKENS {args.short}u", layout.read_text())
        if n != 1:
            raise ValueError("decode limit anchor drift")
        layout.write_text(text)
        (fs / "prompts.bin").write_bytes(build.prompt_blob([rec["prompts"][0]["ids"]]))
        rec.update(prompts=rec["prompts"][:1], prompt_sha256=rec["prompt_sha256"][:1],
                   decode_tokens=args.short, decode=[rec["decode"][0][:args.short]])
        if (probe := rec.get("probe")) and probe.get("enabled"):
            raise ValueError("use a non-stage-probe baseline for a short comparison")
    if args.arm != "baseline":
        resident.stage(cdir, args.arm)
    rec["speed_options"]["rsp_residency"] = args.arm
    result = build.build_rom(source, work, build.INST, rec["config_sha256"], emu, True,
                             options, probe=rec.get("probe", {}).get("enabled", False))
    rec.update(rom=str(result), rom_bytes=result.stat().st_size, rom_sha256=build.digest(result),
               rsp_residency=args.arm, parent_rom_sha256=build.digest(rom), parent_receipt=str(base / RECEIPT))
    build.write_json(out / RECEIPT, rec)
    hashes = {str(p.relative_to(source)): build.digest(p) for p in sorted(source.rglob("*")) if p.is_file()}
    assets = {p.name: build.digest(p) for p in sorted(fs.iterdir()) if p.is_file()}
    build.write_json(out / "c2k-rsp-staged-inputs-20261210.json",
                     dict(source=hashes, changed=[p for p in hashes if hashes[p] != hashes0.get(p)], assets=assets))
    print(result)


if __name__ == "__main__":
    main()
