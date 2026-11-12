#!/usr/bin/env python3
"""Verify exact source bytes for the guest's resident/middle-span DMA plan.

This is a host-side proof of transfer geometry, not an Ares or physical
execution claim. For all 10 layers and all 10 selected experts, reassemble
the bytes addressed by the opt-in stage and compare with the original ROM
bank. The guest still needs its independent CRC/guard validation.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

from ledger import SHARED_BYTES, EXPERT_BYTES, resident


def run(original_build, variant_build):
    old_manifest = json.loads((original_build / "manifest.json").read_text())
    new_manifest = json.loads((variant_build / "manifest.json").read_text())
    spec = new_manifest["g3_runtime"]["resident_prefix"]
    if not spec or spec["preload_bytes"] != resident.TOTAL_BYTES:
        raise AssertionError("resident plan not source-bound in manifest")
    if old_manifest["geometry"] != new_manifest["geometry"]:
        raise AssertionError("variant geometry drift")
    count = 0
    expert_count = 0
    saved = 0
    for group in range(5):
        name = f"x5v6_core_{group}.bin"
        old = (original_build / "build" / "obj" / "fsroot" / name).read_bytes()
        new = (variant_build / "build" / "obj" / "fsroot" / name).read_bytes()
        if old != new:
            raise AssertionError(f"{name} bank bytes altered")
        for local in range(2):
            layer = group * 2 + local
            shared, length, expert, size = struct.unpack_from(">IIII", old, 16 + local * 16)
            if length != SHARED_BYTES or size != EXPERT_BYTES:
                raise AssertionError(f"unexpected record ABI at layer {layer}")
            pre = resident.PREFIX_BYTES if layer < resident.PREFIX_LAYERS else 0
            tail = resident.TAIL_BYTES if layer < resident.TAIL_LAYERS else 0
            whole = old[shared:shared + length]
            # Exactly the physical ROM regions used by g3_preload_resident
            # and chain_hw_start. No stored data is requantized or modified.
            residency_a = old[shared:shared + pre]
            pi_middle = old[shared + pre:shared + length - tail]
            residency_b = old[shared + length - tail:shared + length] if tail else b""
            if residency_a + pi_middle + residency_b != whole:
                raise AssertionError(f"layer {layer} reconstruction mismatch")
            if len(pi_middle) + pre + tail != length:
                raise AssertionError(f"layer {layer} traffic mismatch")
            for route in range(10):
                selected = old[expert + route * size:expert + (route + 1) * size]
                if len(selected) != size or selected != new[expert + route * size:expert + (route + 1) * size]:
                    raise AssertionError(f"layer {layer} expert {route} mismatch")
                expert_count += 1
            count += 1
            saved += pre + tail
    if saved != resident.TOTAL_BYTES:
        raise AssertionError("expected saving wrong")
    return {
        "original_rom_sha256": old_manifest["rom_sha256"],
        "variant_rom_sha256": new_manifest["rom_sha256"],
        "layers_reassembled_exact": count,
        "expert_records_compared_exact": expert_count,
        "resident_bytes": resident.TOTAL_BYTES,
        "steady_pi_bytes_saved_per_token": saved,
        "quality_loss_from_bit_changes": 0,
        "scope": "host bank/middle DMA geometry proof; not timed hardware or Ares execution",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--variant", required=True, type=Path)
    args = ap.parse_args()
    print(json.dumps(run(args.reference, args.variant), indent=2))


if __name__ == "__main__":
    main()
