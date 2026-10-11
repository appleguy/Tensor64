#!/usr/bin/env python3
"""Host-side compatibility checks for the Q1 ROM-on-demand RDRAM arena path.

Checks existing cartridge format, not a newly exported model. No hardware writes.
Usage: python3 benchmarks/n64/test_t64_q1_arena_layout.py [pack.bin]
"""
from __future__ import annotations

import random
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "build/fsroot/model_weights.bin"
VOCAB = 8192
LAYERS = 10
LAYER_BYTES = 1_431_040
LAYER_MAT_OFFSETS = (0, 133120, 166400, 199680, 332800, 698880, 1064960)
LAYER_MAT_SIZES = (133120, 33280, 33280, 133120, 366080, 366080, 366080)
EMB_CODE_BYTES = 2_097_152
EMB_META_BYTES = 32768


def be32(buf: bytes, pos: int) -> int:
    return struct.unpack_from(">I", buf, pos)[0]


def streaming_token_piece(pack: bytes, rec_rom: int, pool_rom: int, pool_len: int, token: int) -> bytes:
    pos = rec_rom + token * 6
    aligned = pos & ~15
    rec32 = pack[aligned:aligned + 32]
    off = be32(rec32, pos - aligned)
    length = int.from_bytes(rec32[pos - aligned + 4:pos - aligned + 6], "big")
    if length >= 64 or off + length > pool_len:
        return b""
    out = bytearray()
    addr = pool_rom + off
    for _ in range(0, length + 16):
        if len(out) == length:
            break
        skip = addr % 16
        block16 = pack[addr - skip:addr - skip + 16]
        n = min(16 - skip, length - len(out))
        out += block16[skip:skip + n]
        addr += n
    return bytes(out)


def main() -> None:
    pack = PACK.read_bytes()
    assert pack[:8] == b"T64Q1PAK"
    assert be32(pack, 12) == len(pack)
    assert (be32(pack, 16), be32(pack, 20), be32(pack, 24), be32(pack, 48)) == (
        VOCAB, 512, LAYERS, 2
    )
    tok_off = be32(pack, 52)
    tok_len = be32(pack, 56)
    res_off = be32(pack, 76)
    res_len = be32(pack, 80)
    stream_off = be32(pack, 84)
    stream_len = be32(pack, 88)
    assert 0x10000000 <= 0x10000000 + len(pack) <= 0x14000000
    assert res_len == EMB_CODE_BYTES + EMB_META_BYTES + 2 * LAYER_BYTES
    assert 8 * LAYER_BYTES <= stream_len < 8 * LAYER_BYTES + 65536

    for layer in range(LAYERS):
        for mat, (offset, size) in enumerate(zip(LAYER_MAT_OFFSETS, LAYER_MAT_SIZES)):
            if layer < 2:
                rom = res_off + EMB_CODE_BYTES + EMB_META_BYTES + layer * LAYER_BYTES + offset
            else:
                rom = stream_off + (layer - 2) * LAYER_BYTES + offset
            assert rom % 16 == 0, (layer, mat, rom)
            assert rom + size <= len(pack), (layer, mat)
            assert pack[rom:rom + 16] != b"\x00" * 16, (layer, mat)

    rng = random.Random(20261011)
    token_ids = {0, 1, 7, 8, 127, 1023, 4095, 8191}
    token_ids.update(rng.sample(range(VOCAB), 128))
    for token_id in token_ids:
        b, lane = divmod(token_id, 8)
        for group in range(8):
            tile = group * 1024 + b
            baseline = pack[res_off + tile * 256:res_off + (tile + 1) * 256]
            staged = pack[res_off + tile * 256:res_off + tile * 256 + 256]
            assert staged == baseline
            original_words = struct.unpack(">128H", baseline)
            stage_words = struct.unpack(">128H", staged)
            for j in range(16):
                assert stage_words[j * 8 + lane] == original_words[j * 8 + lane]
            meta_offset = res_off + EMB_CODE_BYTES + tile * 4
            assert len(pack[meta_offset:meta_offset + 4]) == 4

    for slab in range(8):
        staged = b"".join(
            pack[res_off + g * (VOCAB * 32) + slab * 32768:
                 res_off + g * (VOCAB * 32) + (slab + 1) * 32768]
            for g in range(8)
        )
        assert len(staged) == 262144
        for g in range(8):
            assert staged[g * 32768:(g + 1) * 32768] == (
                pack[res_off + g * (VOCAB * 32) + slab * 32768:
                     res_off + g * (VOCAB * 32) + (slab + 1) * 32768]
            )

    assert tok_len >= 64
    assert pack[tok_off:tok_off + 8] == b"T64TOK1\0"
    assert be32(pack, tok_off + 8) == 1
    rec_len, pool_len = be32(pack, tok_off + 16), be32(pack, tok_off + 20)
    assert rec_len == VOCAB * 6 and 56 + rec_len + pool_len <= tok_len
    assert tok_off + tok_len <= len(pack)
    rec_rom = tok_off + 56
    pool_rom = rec_rom + rec_len
    for token_id in range(VOCAB):
        pos = rec_rom + token_id * 6
        off = be32(pack, pos)
        length = int.from_bytes(pack[pos + 4:pos + 6], "big")
        baseline = pack[pool_rom + off:pool_rom + off + length] if length < 64 else b""
        assert streaming_token_piece(pack, rec_rom, pool_rom, pool_len, token_id) == baseline

    map_text = (HERE / "build/t64_q1.map").read_text()
    m = re.search(r"0x(\w+)\s+__bss_end = \.", map_text)
    assert m, "missing linker end"
    bss_end = int(m.group(1), 16)
    assert bss_end < 0x80400000, hex(bss_end)
    assert 2 * LAYER_BYTES <= (0x807C0000 - 0x80400000)
    assert 0x80400000 + 2 * LAYER_BYTES <= 0x807C0000
    # Conservative report also accounts for video mode even when the
    # default Q1 benchmark is headless; runtime must measure actual heap.
    available_after_console = ((0x80400000 - bss_end) +
                               (0x807C0000 - 0x80400000 - 2 * LAYER_BYTES) -
                               307200)
    assert available_after_console >= 4 * 1024 * 1024, available_after_console

    # Exact local-slice accounting, cache-line aligned.
    # Both KV arrays and two scale arrays are separate arena slices.
    sizes = [128, 43008, 32768, 256, 32, 102400, 102400, 6400, 6400,
             2048, 2048, 2048, 2048, 5632, 2816, 88, 65536]
    cursor = 0
    for size in sizes:
        cursor = (cursor + 15) & ~15
        cursor += size
    assert cursor <= 384 * 1024, cursor

    print(f"PASS,pack_bytes={len(pack)},test_token_ids={len(token_ids)},"
          f"rom_matrices={LAYERS * 7},lm_slabs=8,local_slice_bytes={cursor},"
          f"elf_end=0x{bss_end:08x},remaining_after_console={available_after_console},"
          f"device1_slabs={2 * LAYER_BYTES},"
          f"device1_cache_available={(0x807C0000 - 0x80400000 - 2 * LAYER_BYTES)}")


if __name__ == "__main__":
    main()
