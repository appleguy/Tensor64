#!/usr/bin/env python3
"""Create four SOL5 VI-mode ROM variants by patching only the tagged mode word."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

MAGIC = bytes.fromhex("54365649")  # T6VI, ROM is z64 big-endian
MODE_NAMES = {0: "inherit", 1: "off", 2: "320x240_16bpp_ntsc", 3: "640x480_32bpp_480i_ntsc"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--output-root", required=True, type=Path)
    args = ap.parse_args()
    base = args.base.resolve()
    root = args.output_root.resolve()
    if root.exists() and set(p.name for p in root.iterdir()) != {"base"}:
        raise SystemExit(f"output root exists and contains files other than base/: {root}")
    rom_path = base / "e2e_decoder_v1.z64"
    rom = rom_path.read_bytes()
    hits = [i for i in range(len(rom)) if rom.startswith(MAGIC, i)]
    if len(hits) != 1:
        raise SystemExit(f"expected one T6VI tag in base ROM, found {len(hits)}")
    patch_offset = hits[0] + 4
    if rom[patch_offset:patch_offset + 4] != bytes(4):
        raise SystemExit("base VI mode word is not zero")
    if not (base / "e2e_decoder_v1.elf").is_file() or not (base / "expected.json").is_file():
        raise SystemExit("base build lacks ELF or expected.json")
    base_meta = json.loads((base / "manifest.json").read_text())
    base_sha = sha(rom)
    if base_meta.get("rom_sha256") != base_sha:
        raise SystemExit("base manifest ROM digest mismatch")

    outputs = []
    root.mkdir(parents=True, exist_ok=True)
    for mode, name in MODE_NAMES.items():
        out = root / f"vi_mode_{mode}"
        out.mkdir()
        patched = bytearray(rom)
        patched[patch_offset:patch_offset + 4] = mode.to_bytes(4, "big")
        (out / "e2e_decoder_v1.z64").write_bytes(patched)
        for filename in ["e2e_decoder_v1.elf", "expected.json"]:
            shutil.copyfile(base / filename, out / filename)
        for src in sorted(base.glob("prompt_*.txt")):
            shutil.copyfile(src, out / src.name)
        if (base / "prompts.json").exists():
            shutil.copyfile(base / "prompts.json", out / "prompts.json")
        meta = dict(base_meta)
        meta["rom_sha256"] = sha(patched)
        meta["vi_mode"] = mode
        meta["vi_mode_name"] = name
        meta["vi_mode_patch"] = {
            "base_rom_sha256": base_sha,
            "patch_offset": patch_offset,
            "patch_offset_hex": f"0x{patch_offset:x}",
            "patched_value": mode,
            "patched_value_be_hex": mode.to_bytes(4, "big").hex(),
            "patched_rom_sha256": meta["rom_sha256"],
        }
        (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        outputs.append({"mode": mode, "path": str(out), "rom_sha256": meta["rom_sha256"]})

    # Assert every ROM differs from the one common base at exactly its mode word.
    for item in outputs:
        candidate = (Path(item["path"]) / "e2e_decoder_v1.z64").read_bytes()
        diffs = [i for i, (a, b) in enumerate(zip(rom, candidate)) if a != b]
        if len(candidate) != len(rom) or any(i not in range(patch_offset, patch_offset + 4) for i in diffs):
            raise SystemExit(f"mode {item['mode']} differs outside the 4-byte patch: {diffs[:8]}")
        if int.from_bytes(candidate[patch_offset:patch_offset + 4], "big") != item["mode"]:
            raise SystemExit(f"mode {item['mode']} patch value mismatch")
        if sha((Path(item["path"]) / "e2e_decoder_v1.elf").read_bytes()) != base_meta["elf_sha256"]:
            raise SystemExit(f"mode {item['mode']} ELF differs from base")
    print(json.dumps({"base_rom_sha256": base_sha, "patch_offset": patch_offset,
                      "variants": outputs, "verified_differences_confined_to_four_mode_bytes": True,
                      "same_elf_sha256": base_meta["elf_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
