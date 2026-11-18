"""Host-only lossless codec screen on the exact Falcon bank; emits sizes, not assets."""
from __future__ import annotations

import argparse
import json
import lzma
from pathlib import Path
import zlib

from codesign.event_sim.falcon_w8_source_tick import BANK_SHA, entries
from codesign.rdram_placer.falcon_w8_transport_gate import MIB, PI_REFERENCE, TARGET_MS, byte_budget


def code_slabs(bank, directory):
    """Extract true rows in original slab/group order; keep exact signed byte bits."""
    for e in directory:
        for slab in range(e.count):
            live = min(e.slab_rows, e.true_rows - slab * e.slab_rows)
            if live <= 0:
                raise ValueError("matrix has an entirely padded slab")
            off = e.offset + slab * e.slab_bytes
            stride = e.slab_rows * 32
            pieces = []
            for g in range(e.cols // 32):
                base = off + g * stride
                end = base + live * 32
                if any(bank[end:base + stride]):
                    raise ValueError("nonzero code outside true rows")
                pieces.append(bank[base:end])
            yield b"".join(pieces)


def verified_size(value, compress, decompress):
    encoded = compress(value)
    if decompress(encoded) != value:
        raise ValueError("lossless round trip failed")
    return len(encoded)


def transport(size, resident, budget):
    if min(size, resident, budget) < 0:
        raise ValueError("negative byte count")
    crossing = max(0, size - resident)
    return {"encoded_bytes": size, "crossing_bytes_after_free_residency": crossing,
            "shortfall_at_pi_reference_bytes": max(0, crossing - budget)}


def audit(bank):
    directory = entries(bank)
    slabs = list(code_slabs(bank, directory))
    stream = b"".join(slabs)
    expected = sum(e.true_rows * e.cols for e in directory)
    if len(stream) != expected:
        raise ValueError("wrong extracted code length")
    sizes = {
        "zlib_level_9_independent_slabs": sum(
            verified_size(s, lambda b: zlib.compress(b, 9), zlib.decompress) for s in slabs
        ),
        "xz_preset_6_single_stream": verified_size(
            stream, lambda b: lzma.compress(b, preset=6), lzma.decompress
        ),
    }
    resident = 8 * MIB
    budget = byte_budget(PI_REFERENCE, TARGET_MS)
    return dict(
        evidence="HOST_CODEC_SIZES_CODE_BYTES_ONLY",
        bank_sha256=BANK_SHA, code_bytes=len(stream), slabs=len(slabs),
        target_ms=TARGET_MS, shared_pi_reference_bytes_per_s=PI_REFERENCE,
        shared_pi_byte_budget=budget, free_encoded_residency_bytes=resident,
        largest_total_encoding_that_could_fit_bytes=resident + budget,
        codecs={name: transport(size, resident, budget) for name, size in sizes.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.bank.read_bytes()), indent=2, sort_keys=True))
