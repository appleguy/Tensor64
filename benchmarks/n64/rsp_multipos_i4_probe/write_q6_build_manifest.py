#!/usr/bin/env python3
"""Write the committed Q6 build identity after a host build."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[3]
PROBE = Path(__file__).resolve().parent
OBJCOPY = Path("/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf-objcopy")
SOURCES = (
    "benchmarks/n64/rsp_multipos_i4_probe/main_q6.c",
    "benchmarks/n64/rsp_multipos_i4_probe/test_q6_boot_stages.py",
    "benchmarks/n64/rsp_multipos_i4_probe/test_q6_contract.c",
    "benchmarks/n64/rsp_multipos_i4_probe/test_q6_rsp_vu_hazards.py",
    "benchmarks/n64/rsp_multipos_i4_probe/test_q6_activation_address.py",
    "benchmarks/n64/rsp_multipos_i4_probe/runner_capture_binding.py",
    "benchmarks/n64/rsp_multipos_i4_probe/test_runner_capture_binding.py",
    "benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6.S",
    "benchmarks/n64/rsp_multipos_i4_probe/rsp_scaled_i4_prod.S",
    "benchmarks/n64/rsp_multipos_i4_probe/q6_contract.h",
    "benchmarks/n64/rsp_multipos_i4_probe/q6_mailbox_wire.h",
    "benchmarks/n64/rsp_multipos_i4_probe/q6_mailbox_writer.h",
    "benchmarks/n64/rsp_multipos_i4_probe/q6_candidate_contract.json",
    "benchmarks/n64/rsp_multipos_i4_probe/q6_expected_output_hashes.json",
    "benchmarks/n64/rsp_multipos_i4_probe/Makefile.q6",
    "benchmarks/n64/rsp_multipos_i4_probe/write_q6_build_manifest.py",
    "benchmarks/n64/rdram_ras_probe/t64_stack_entry.S",
    "benchmarks/n64/kernels/gemv_i4.c",
    "benchmarks/n64/kernels/t64_kernels.h",
    "benchmarks/n64/sc64aux.c",
    "benchmarks/n64/sc64aux.h",
    "benchmarks/n64/crash_recovery.c",
    "benchmarks/n64/crash_recovery.h",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rsp_section(elf: Path, section: str) -> dict:
    with tempfile.TemporaryDirectory(dir="/Volumes/NVM/AI_Agent_Runtime/tmp") as scratch:
        output = Path(scratch) / f"rsp-{section}.bin"
        subprocess.run([str(OBJCOPY), "-O", "binary", "-j", f".{section}",
                        str(elf), str(output)], check=True)
        data = output.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def runtime_buffer_addresses(map_path: Path) -> dict[str, int]:
    """Extract fixed main_q6 BSS addresses and apply the guest's PhysicalAddr mask."""
    lines = map_path.read_text(encoding="utf-8").splitlines()
    symbols = {
        "codes": "codes",
        "scales": "scales",
        "acts": "act_groups",
        "metadata": "metadata",
        "outputs": "output_planes",
    }
    addresses = {}
    for key, symbol in symbols.items():
        section = f".bss.{symbol}"
        found = None
        for index, line in enumerate(lines):
            if not re.match(rf"^\s*{re.escape(section)}(?:\s|$)", line):
                continue
            candidates = [line]
            if line.strip() == section and index + 1 < len(lines):
                candidates.append(lines[index + 1])
            for candidate in candidates:
                match = re.search(
                    r"0x([0-9a-fA-F]+)\s+0x[0-9a-fA-F]+\s+obj_q6/main_q6\.o(?:\s|$)",
                    candidate,
                )
                if match:
                    found = int(match.group(1), 16) & 0x00FFFFFF
                    break
            if found is not None:
                break
        if found is None:
            raise ValueError(f"link map is missing main_q6 buffer section {section}")
        if found & 0x0F:
            raise ValueError(f"link map buffer {symbol} is not 16-byte aligned")
        addresses[key] = found
    return addresses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=PROBE / "rsp_multipos_q6_candidate.z64")
    parser.add_argument("--elf", type=Path, default=PROBE / "obj_q6/rsp_multipos_q6_candidate.elf")
    parser.add_argument("--rsp-object", type=Path, default=PROBE / "obj_q6/rsp_multipos_q6.o")
    parser.add_argument("--rsp-elf", type=Path, default=PROBE / "obj_q6/rsp_multipos_q6.elf")
    parser.add_argument("--map", type=Path, default=PROBE / "obj_q6/rsp_multipos_q6_candidate.map")
    parser.add_argument("--output", type=Path, default=PROBE / "q6_build_manifest.json")
    args = parser.parse_args()

    source_hashes = {name: sha(ROOT / name) for name in SOURCES}
    rom = args.rom.resolve()
    elf = args.elf.resolve()
    rsp_object = args.rsp_object.resolve()
    rsp_elf = args.rsp_elf.resolve()
    link_map = args.map.resolve()
    rom_rel = "benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_candidate.z64"
    doc = {
        "schema": "tensor64.q6-build-manifest.v1",
        "candidate": "RSP 32x512 production-Q6 multi-position",
        "rom": {"path": rom_rel, "sha256": sha(rom), "size_bytes": rom.stat().st_size},
        "elf_sha256": sha(elf),
        "rsp_object_sha256": sha(rsp_object),
        "rsp_overlay": {
            "elf_sha256": sha(rsp_elf),
            "elf_size_bytes": rsp_elf.stat().st_size,
            "text": rsp_section(rsp_elf, "text"),
            "dmem": rsp_section(rsp_elf, "data"),
        },
        "link_map": {
            "path": "benchmarks/n64/rsp_multipos_i4_probe/obj_q6/rsp_multipos_q6_candidate.map",
            "sha256": sha(link_map),
        },
        "runtime_buffers_physical24": runtime_buffer_addresses(link_map),
        "source_sha256": source_hashes,
        "build_command": "make -f Makefile.q6 candidate-check",
        "note": "The repo-pinned verifier reopens this manifest and compares every listed source blob to the same committed tree.",
    }
    output = args.output
    output.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output}: ROM sha256={doc['rom']['sha256']} size={doc['rom']['size_bytes']}")


if __name__ == "__main__":
    main()
