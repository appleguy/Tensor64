"""Offline row staging study for the held Falcon W8 bank; no timing or device I/O."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .falcon_w8_source_tick import BANK_SHA, SECTOR, Entry, card_commands, entries, lower


def reads(e: Entry, slab: int, row: int, count: int):
    """Yield (bank offset, tile offset, byte count) in tile layout order."""
    if not (0 <= slab < e.count and 0 <= row < e.slab_rows and
            0 < count <= e.slab_rows - row):
        raise ValueError("row tile outside original slab")
    base = e.offset + slab * e.slab_bytes
    if count == e.slab_rows:
        yield base, 0, e.slab_bytes
        return
    for width, src, dst in ((32, base, 0), (4, base + e.code_bytes, count * e.cols)):
        for group in range(e.cols // 32):
            yield (src + (group * e.slab_rows + row) * width,
                   dst + group * count * width, count * width)


def transport(ranges):
    totals: Counter = Counter()
    for src, dst, size in ranges:
        # All body destinations are aligned when the tile cap and source
        # slab rows are multiples of 32. Embedding fragments never take a
        # direct branch (each one is smaller than a sector).
        if dst % 8 and size >= SECTOR:
            raise ValueError("unaligned destination outside modeled cases")
        calls = card_commands(src, size)
        totals.update(payload_bytes=size, commands=len(calls),
                      sector_bytes=sum(n * SECTOR for _, n, _, _ in calls),
                      bounce_copy_bytes=sum(n for _, _, direct, n in calls if not direct))
    return totals


def verify_roundtrip(bank: bytes, matrices: list[Entry], cap: int):
    """Return bytes compared after inverse placement of every packed row tile."""
    if cap <= 0:
        raise ValueError("positive tile cap required")
    compared = 0
    for e in matrices:
        for slab in range(e.count):
            base = e.offset + slab * e.slab_bytes
            restored = bytearray(e.slab_bytes)
            for r in range(0, e.slab_rows, cap):
                count = min(cap, e.slab_rows - r)
                tile = bytearray(count * e.cols * 9 // 8)
                for src, dst, n in reads(e, slab, r, count):
                    tile[dst:dst + n] = bank[src:src + n]
                # Inverse indexes from each original matrix plane and the
                # unchanged consumer's group-major indexing in the tile.
                for g in range(e.cols // 32):
                    for width, orig, local in ((32, 0, 0), (4, e.code_bytes, count * e.cols)):
                        old = orig + (g * e.slab_rows + r) * width
                        new = local + g * count * width
                        size = count * width
                        restored[old:old + size] = tile[new:new + size]
            if restored != bank[base:base + e.slab_bytes]:
                raise ValueError("repacked tiles do not reproduce source slab")
            compared += len(restored)
    return compared


def study(bank: bytes):
    matrices = entries(bank)
    if any(e.slab_rows % 32 for e in matrices):
        raise ValueError("unexpected slab rows")
    head = matrices[0]
    base = lower(matrices, 783)
    emb = Counter()
    for slab in range(head.count):
        for row in range(head.slab_rows):
            t = transport(reads(head, slab, row, 1))
            emb[tuple(sorted(t.items()))] += 1
    variants = []
    for cap in (32, 64, 128, 256, 512, 1024, max(e.slab_rows for e in matrices)):
        body, logits = Counter(), Counter()
        for i, e in enumerate(matrices):
            part = body if i else logits
            for slab in range(e.count):
                for row in range(0, e.slab_rows, cap):
                    part.update(transport(reads(e, slab, row, min(cap, e.slab_rows - row))))
        if (body["payload_bytes"] != base["sections"]["body"]["payload_bytes"] or
                logits["payload_bytes"] != base["sections"]["head"]["payload_bytes"]):
            raise ValueError("staging traffic does not cover every source row")
        variants.append(dict(row_cap=cap, staging_bytes=max(
            min(cap, e.slab_rows) * e.cols * 9 // 8 for e in matrices),
            body=body, head=logits, body_and_head=body + logits))
    return dict(evidence="STATIC_NO_TIMING", bank_sha256=BANK_SHA, baseline=dict(
        total=base["total"], **base["sections"]),
        embedding_cost_distribution=[dict(tokens=n, **dict(k)) for k, n in sorted(emb.items())],
        embedding_roundtrip_bytes=verify_roundtrip(bank, [head], 1),
        tile_roundtrip_row_cap=256, tile_roundtrip_bytes=verify_roundtrip(bank, matrices, 256),
        variants=variants)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    print(json.dumps(study(parser.parse_args().bank.read_bytes()), indent=2, sort_keys=True))
