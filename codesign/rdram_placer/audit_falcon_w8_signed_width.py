"""Screen independently decodable signed 32-code blocks, without making an asset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from codesign.event_sim.falcon_w8_source_tick import BANK_SHA, entries
from codesign.rdram_placer.audit_falcon_w8_lossless import code_slabs, transport
from codesign.rdram_placer.falcon_w8_transport_gate import MIB, PI_REFERENCE, TARGET_MS, byte_budget


def width_counts(encoded):
    """Verify two's-complement pack/unpack for every group of 32 true codes."""
    if not encoded or len(encoded) % 32:
        raise ValueError("nonempty whole 32-code blocks required")
    codes = np.frombuffer(encoded, dtype=np.int8).reshape(-1, 32).astype(np.int16)
    magnitude = np.maximum(codes.max(axis=1), -1 - codes.min(axis=1))
    widths = np.searchsorted([1, 2, 4, 8, 16, 32, 64], magnitude, side="right") + 1
    counts = []
    for width in range(1, 9):
        rows = codes[widths == width]
        counts.append(len(rows))
        if not len(rows):
            continue
        shifts = np.arange(width, dtype=np.int16)
        bits = (rows[:, :, None] >> shifts) & 1
        packed = np.packbits(bits.reshape(-1, 32 * width), axis=1, bitorder="little")
        if packed.shape[1] != 4 * width:
            raise ValueError("incorrect packed width")
        unpacked = np.unpackbits(packed, axis=1, bitorder="little").reshape(-1, 32, width)
        unsigned = (unpacked * (1 << shifts)).sum(axis=2)
        sign = 1 << (width - 1)
        if not np.array_equal((unsigned ^ sign) - sign, rows):
            raise ValueError("signed round trip failed")
    return counts


def audit(bank):
    directory = entries(bank)
    slabs = list(code_slabs(bank, directory))
    if sum(map(len, slabs)) != sum(e.true_rows * e.cols for e in directory):
        raise ValueError("wrong true code length")
    blocks = {"head": [0] * 8, "body": [0] * 8}
    for i, slab in enumerate(slabs):
        key = "head" if i < directory[0].count else "body"
        blocks[key] = [a + b for a, b in zip(blocks[key], width_counts(slab), strict=True)]
    budget = byte_budget(PI_REFERENCE, TARGET_MS)
    payload = sum(4 * (i + 1) * n for counts in blocks.values() for i, n in enumerate(counts))
    block_count = sum(map(sum, blocks.values()))
    # Optimistically charge a single densely packed 3-bit width stream.
    # No offset/index, per-slab alignment, scales, state, or repeated embedding fetch.
    width_bytes = (3 * block_count + 7) // 8
    return dict(
        evidence="HOST_CODE_ROUND_TRIP_AND_CONDITIONAL_TRANSPORT_ONLY",
        bank_sha256=BANK_SHA, codes_verified=32 * block_count, blocks_by_width_1_to_8=blocks,
        target_ms=TARGET_MS, shared_pi_reference_bytes_per_s=PI_REFERENCE,
        free_encoded_residency_bytes=8 * MIB, pi_reference_budget_bytes=budget,
        packed_code_payload_bytes=payload, optimistic_width_table_bytes=width_bytes,
        **transport(payload + width_bytes, 8 * MIB, budget),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.bank.read_bytes()), indent=2, sort_keys=True))
