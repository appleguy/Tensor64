"""Tests for the per-pack weight check directory generator and the insert-only property of the ROM source blocks."""
from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "benchmarks/n64/rsp_lane_sum_probe"))
import sigref  # noqa: E402
import wcheck_directory as wd  # noqa: E402

SHAPES_F1344 = [(512, 512), (128, 512), (128, 512), (512, 512), (1344, 512), (1344, 512), (512, 1344)]
PRE_WCHECK_COMMIT = "129884ad"   # last main.c before any wcheck block


def test_numpy_signature_matches_plain_loop():
    data = os.urandom(8192)
    assert wd.lane_signature(data) == wd.lane_signature_ref(data)


def test_signature_matches_independent_probe_reference():
    for mode in range(4):   # sigref rebuilds the probe fixture tiles independently of this module
        tile = sigref.weight_image(mode)
        assert wd.lane_signature(tile).hex() == sigref.signature_hex(mode)


def test_signature_is_order_independent_across_tiles_but_not_across_lanes():
    tiles = [os.urandom(1024) for _ in range(3)]
    a = wd.lane_signature(b"".join(tiles))
    b = wd.lane_signature(b"".join(reversed(tiles)))
    assert a == b
    flipped = bytearray(b"".join(tiles)); flipped[100] ^= 0x01
    assert wd.lane_signature(bytes(flipped)) != a


def test_overlap_chunk_signatures_combine_to_the_full_matrix_signature():
    # W7 splits F=1344 rows into seven 192-row chunks. Each chunk starts at a
    # 1,024-byte boundary, so the three 16-bit lane sums combine modulo 2^16.
    matrix = os.urandom(1344 * 512 // 2)
    chunk_bytes = 192 * 512 // 2
    parts = [wd.lane_signature(matrix[i:i + chunk_bytes])
             for i in range(0, len(matrix), chunk_bytes)]
    combined = bytearray(wd.SIG_BYTES)
    for part in parts:
        for i in range(0, wd.SIG_BYTES, 2):
            value = (((combined[i] << 8) | combined[i + 1]) +
                     ((part[i] << 8) | part[i + 1])) & 0xffff
            combined[i] = value >> 8
            combined[i + 1] = value & 0xff
    assert len(parts) == 7
    assert bytes(combined) == wd.lane_signature(matrix)


def test_fletcher64_known_values_and_wrap():
    assert wd.fletcher64(b"\0" * 16) == (0, 0)
    assert wd.fletcher64(struct.pack(">QQ", 1, 2)) == (3, 4)          # s1 = 1+2, s2 = 1 + 3
    s1, s2 = wd.fletcher64(struct.pack(">QQ", (1 << 64) - 1, 2))
    assert (s1, s2) == (1, ((1 << 64) - 1 + 1) & ((1 << 64) - 1))      # wraps mod 2^64


def test_layer_regions_match_registered_geometry():
    reg = wd.layer_regions(SHAPES_F1344)
    assert reg["cpu_off"] == 1_370_496                                   # manifest cpu_read_offset
    assert sum(sl for (_, _, _, sl) in reg["mats"]) == 10_624            # seven scale ranges
    assert 1_378_688 - reg["cpu_off"] == 8_192                           # norms + two step embeds
    assert wd.ENTRY_BYTES == 7 * wd.SIG_BYTES + 16


def _fake_core(layers: int = 2, record: int = 1_378_688) -> bytes:
    head = bytearray(b"T64X5G02" + struct.pack(">II", layers, 0))
    pos = 64
    for _ in range(layers):
        head.extend(struct.pack(">II", pos, record)); pos += record
    head.extend(b"\0" * (64 - len(head)))
    return bytes(head) + os.urandom(layers * record)


def test_append_directory_header_growth_and_entries():
    core = _fake_core()
    out = wd.append_directory(core, SHAPES_F1344)
    off, cnt = struct.unpack_from(">II", out, 32)
    assert out[40:48] == wd.MAGIC and cnt == 2 and off % 64 == 0 and off == len(core)
    assert len(out) == off + 2 * wd.ENTRY_BYTES
    assert out[:32] == core[:32] and out[48:len(core)] == core[48:]      # existing parse untouched
    rec0 = core[64:64 + 1_378_688]
    assert out[off:off + wd.ENTRY_BYTES] == wd.layer_entry(rec0, SHAPES_F1344)


def test_entry_detects_single_bit_errors_in_every_covered_region():
    reg = wd.layer_regions(SHAPES_F1344)
    rec = bytearray(os.urandom(1_378_688))
    base = wd.layer_entry(bytes(rec), SHAPES_F1344)
    for m, (co, cl, so, sl) in enumerate(reg["mats"]):
        c = bytearray(rec); c[co + cl // 2] ^= 0x10                       # code: caught by that matrix's signature
        e = wd.layer_entry(bytes(c), SHAPES_F1344)
        assert e[m * 48:(m + 1) * 48] != base[m * 48:(m + 1) * 48] and e[336:] == base[336:]
        s = bytearray(rec); s[so + sl // 2] ^= 0x01                       # scale: caught by the Fletcher
        e = wd.layer_entry(bytes(s), SHAPES_F1344)
        assert e[:336] == base[:336] and e[336:] != base[336:]
    for off in (reg["cpu_off"], reg["cpu_off"] + 4096, 1_378_688 - 4):    # norm, step embed, last word
        t = bytearray(rec); t[off] ^= 0x80
        assert wd.layer_entry(bytes(t), SHAPES_F1344)[336:] != base[336:]


def test_wcheck_blocks_are_insert_only():
    """Stripping the nine guarded blocks from x5v6_main.c gives back the pre-wcheck file byte for byte."""
    cur = (ROOT / "benchmarks/n64/heldout_x5_v6/x5v6_main.c").read_text()
    stripped, n = re.subn(r"(?s)/\* X5V6_WCHECK_BLOCK_BEGIN \*/\n.*?/\* X5V6_WCHECK_BLOCK_END \*/\n", "", cur)
    assert n == 9
    old = subprocess.check_output(["git", "show", f"{PRE_WCHECK_COMMIT}:benchmarks/n64/heldout_x5_v6/x5v6_main.c"], cwd=ROOT, text=True)
    assert stripped == old
