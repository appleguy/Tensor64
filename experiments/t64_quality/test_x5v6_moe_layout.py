"""MoE compact on-cart layout contract, independent of hardware."""
from __future__ import annotations

import struct

from scripts import x5v6_moe as m
import pytest


def fixture_expert() -> dict[str, bytes]:
    out = {}
    for name in m.FFN_MATS:
        rows, cols = (m.F, 512) if name != "wd" else (512, m.F)
        out[name + ".codes"] = bytes([0x88]) * m.code_bytes(rows, cols)
        out[name + ".scales"] = bytes([0x08, 0x00]) * (m.scale_bytes(rows, cols) // 2)
    return out


def test_cart_group_and_exact_compact_strides() -> None:
    expert = fixture_expert()
    bank = [[expert] * 14, [expert] * 14]
    shared_size = 64 * 101
    src = bytearray(b"T64X5G02" + struct.pack(">II", 2, 0) + b"\0" * 16)
    src += b"\0" * (64 - len(src))
    struct.pack_into(">IIII", src, 16, 64, shared_size, 64 + shared_size, shared_size)
    src.extend(b"A" * (2 * shared_size))
    assert len(src) == 64 + 2 * shared_size
    packed = m.make_group(bytes(src), bank, 14)
    entries = m.validate_group(packed, 14)
    assert entries[0]["shared_off"] == 64
    assert entries[1]["shared_off"] == entries[0]["expert_off"] + 14 * m.expert_size()
    assert entries[0]["expert_bytes"] == m.expert_size() == len(m.pack_expert(expert))
    assert len(packed) < 64 * 1024 * 1024
    assert m.code_bytes(512, 672) == 172032
    assert m.scale_bytes(512, 672) == 1408
    assert m.code_bytes(672, 512) == 172032
    assert m.scale_bytes(672, 512) == 1344
    assert m.code_bytes(512, 672) != m.code_bytes(512, 704)
    assert m.expert_size() < 2 * 672 * 512  # not a padded 704-column bank


def test_compaction_matches_tile_order() -> None:
    codes = bytes((i % 251 for i in range(m.code_bytes(512, 704))))
    scales = bytes((i % 251 for i in range(m.scale_bytes(512, 704))))
    c, s = m.compact_704("wd", codes, scales)
    assert len(c) == m.code_bytes(512, 672)
    assert s == scales
    assert c[:512 * 640 // 2] == codes[:512 * 640 // 2]
    full_start = 512 * 640 // 2
    assert c[full_start:full_start + 128] == codes[full_start:full_start + 128]
    assert c[full_start + 128:full_start + 256] == codes[full_start + 256:full_start + 384]
    codes = bytes((i % 251 for i in range(m.code_bytes(704, 512))))
    scales = bytes((i % 251 for i in range(m.scale_bytes(704, 512))))
    c, s = m.compact_704("wg", codes, scales)
    assert len(c) == m.code_bytes(672, 512)
    assert len(s) == m.scale_bytes(672, 512)
    assert c[0:256] == codes[:256]
    assert c[84 * 256:85 * 256] == codes[88 * 256:89 * 256]


@pytest.mark.parametrize("experts", [8, 14])
def test_moe_route_matches_independent_reference(tmp_path: Path, experts: int) -> None:
    """CPU hash on the ROM and oracle must agree with an independent Python source."""
    import subprocess
    src = tmp_path / "routes.c"
    src.write_text('#include <stdio.h>\n#include "x5v6_moe.h"\n'
                   'int main(void){float x[512];uint8_t r[6];'
                   'for(unsigned i=0;i<512;i++)x[i]=(float)((int)(i%73)-36)/64.0f;'
                   f'x5v6_moe_routes(x,6,{experts},r);'
                   'for(unsigned i=0;i<6;i++)printf("%u\\n",(unsigned)r[i]);return 0;}\n')
    exe = tmp_path / "routes"
    subprocess.run(["cc", "-std=c11", "-O2", "-I" + str(m.base.ROOT / "benchmarks/n64/heldout_x5_v6"),
                    str(src), "-lm", "-o", str(exe)], check=True)
    got = [int(x) for x in subprocess.check_output([str(exe)], text=True).split()]
    mask = 0xffffffff
    h = 0x811c9dc5
    for i in range(32):
        idx = (i * 31) & 511
        q = idx % 73 - 36
        h = ((h ^ (q & mask)) * 0x01000193) & mask
    want = []
    for layer in range(6):
        z = h ^ ((0x9e3779b9 * (layer + 1)) & mask)
        z = ((z ^ (z >> 16)) * 0x7feb352d) & mask
        z = ((z ^ (z >> 15)) * 0x846ca68b) & mask
        z ^= z >> 16
        want.append(z % experts)
    assert got == want


def _shared_src(shared_size: int = 64 * 101) -> bytes:
    src = bytearray(b"T64X5G02" + struct.pack(">II", 2, 0) + b"\0" * 16)
    src += b"\0" * (64 - len(src))
    struct.pack_into(">IIII", src, 16, 64, shared_size, 64 + shared_size, shared_size)
    src.extend(b"A" * shared_size + b"B" * shared_size)
    return bytes(src)


def test_gap_moves_layer1_past_hole_and_keeps_contents() -> None:
    bank = [[fixture_expert()] * 8, [fixture_expert()] * 8]
    plain = m.make_group(_shared_src(), bank, 8)
    gapped = m.make_group(_shared_src(), bank, 8, gap=64 * 1000)
    e0, e1 = m.validate_group(plain, 8), m.validate_group(gapped, 8)
    assert e1[0] == e0[0] and len(gapped) == len(plain) + 64 * 1000
    assert e1[1]["shared_off"] == e0[1]["shared_off"] + 64 * 1000 and e1[1]["expert_off"] == e1[1]["shared_off"] + e1[1]["shared_bytes"]
    pool0_end = e0[0]["expert_off"] + 8 * e0[0]["expert_bytes"]
    assert gapped[pool0_end:pool0_end + 64 * 1000] == b"\0" * (64 * 1000)
    assert gapped[e1[1]["shared_off"]:] == plain[e0[1]["shared_off"]:]
    assert m.read_ranges(gapped, 8) == [(0, 64), (e1[0]["shared_off"], pool0_end),
                                        (e1[1]["shared_off"], len(gapped))]
    with pytest.raises(ValueError):
        m.make_group(_shared_src(), bank, 8, gap=32)
    bad = bytearray(plain)  # layer 1 starting inside layer 0's pool still fails
    struct.pack_into(">II", bad, 32, e0[1]["shared_off"] - 64, e0[1]["shared_bytes"])
    with pytest.raises(ValueError):
        m.validate_group(bytes(bad), 8)


def test_cart_window_violations() -> None:
    usb, end = m.USB_DEBUG_ROM_OFF, m.USB_DEBUG_ROM_OFF + m.USB_DEBUG_RESERVE
    assert m.cart_window_violations({"a.bin": {"rom_offset": usb - 4096, "bytes": 4096}}, {}) == []
    assert len(m.cart_window_violations({"a.bin": {"rom_offset": usb - 4096, "bytes": 4097}}, {})) == 1
    assert len(m.cart_window_violations({"a.bin": {"rom_offset": end - 1, "bytes": 64}}, {})) == 1
    assert m.cart_window_violations({"a.bin": {"rom_offset": end, "bytes": 64}}, {}) == []
    # a never-read gap may span the window; read ranges on both sides are fine
    core = {"c.bin": {"rom_offset": usb - 128, "bytes": 2 * m.USB_DEBUG_RESERVE}}
    assert m.cart_window_violations(core, {"c.bin": [(0, 64), (64, 128), (128 + m.USB_DEBUG_RESERVE, 2 * m.USB_DEBUG_RESERVE)]}) == []
    assert len(m.cart_window_violations(core, {"c.bin": [(0, 129)]})) == 1
    assert len(m.cart_window_violations({"s.bin": {"rom_offset": m.SAVE_ROM_OFF - 64, "bytes": 128}}, {})) == 1
