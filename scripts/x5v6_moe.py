"""X5 v6 compact MoE cartridge packer. Host-only, no console/device access.

Each physical layer has one shared record then E fixed-stride FFN expert
records, all 64-byte aligned. The runtime stages shared+ONE routed expert
into one 3-slot ring entry with two PI DMAs.
"""
from __future__ import annotations

import struct
from typing import Mapping

import numpy as np

from scripts import build_heldout_x5_pingpong_v3 as base

F = 672
SOURCE_F = 704
MAGIC = b"T64MOE01"
ORACLE_MAGIC = b"T64MOEH1"
FFN_MATS = ("wg", "wu", "wd")
# Cart bytes the guest must never read weights from (ROM offsets, cart = 0x10000000 + offset):
# libdragon usb_sc64_write DMAs every USB debug write to DEBUG_ADDRESS = 64 MiB - 8 MiB
# (n64-reference libdragon src/usb.c:28, include/usb.h:13); stderr is line-buffered (BUFSIZ 1024),
# so one write is ~1 KiB; reserve 1 MiB. SC64 SRAM save (our telemetry) is the last 128 KiB.
USB_DEBUG_ROM_OFF = 0x3800000
USB_DEBUG_RESERVE = 1 << 20
SAVE_ROM_OFF = 0x3FE0000


def code_bytes(rows: int, cols: int) -> int:
    return rows * cols // 2


def scale_bytes(rows: int, cols: int) -> int:
    return (rows // 8) * ((cols + 63) // 64) * 2


def compact_704(name: str, codes: bytes, scales: bytes) -> tuple[bytes, bytes]:
    """Drop 32 columns in wd and 32 rows in wg/wu; preserve all 11 scale groups."""
    if name in ("wg", "wu"):
        c = np.frombuffer(codes, dtype=np.uint8).reshape(8, SOURCE_F // 8, 256)[:, :F // 8, :]
        s = np.frombuffer(scales, dtype=np.uint8).reshape(8, SOURCE_F // 8, 2)[:, :F // 8, :]
        result = c.tobytes(), s.tobytes()
        rows, cols = F, 512
    elif name == "wd":
        tiles = np.frombuffer(codes, dtype=np.uint8).reshape(11, 512 // 8, 256)
        result = tiles[:10].tobytes() + tiles[10, :, :128].tobytes(), scales
        rows, cols = 512, F
    else:
        raise ValueError(f"not an FFN matrix: {name}")
    if len(result[0]) != code_bytes(rows, cols) or len(result[1]) != scale_bytes(rows, cols):
        raise AssertionError("compact matrix extent mismatch")
    return result


def compact_shared(sections: Mapping[str, bytes], layers: int) -> dict[str, bytes]:
    out = dict(sections)
    for layer in range(layers):
        for name in FFN_MATS:
            c, s = compact_704(name, sections[f"L{layer}.{name}.codes"], sections[f"L{layer}.{name}.scales"])
            out[f"L{layer}.{name}.codes"] = c
            out[f"L{layer}.{name}.scales"] = s
    return out


def synth_experts(seed: int, layers: int, count: int) -> list[list[dict[str, bytes]]]:
    if count not in (8, 14):
        raise ValueError("MoE experts must be 8 or 14")
    rng = np.random.default_rng(seed + 3001)
    result = []
    for layer in range(layers):
        bank = []
        for e in range(count):
            mats = {}
            for name in FFN_MATS:
                rows, cols = (SOURCE_F, base.D_MODEL) if name != "wd" else (base.D_MODEL, SOURCE_F)
                c, s = base.rand_mat(rng, rows, cols, 0.5 / np.sqrt(cols))
                c, s = compact_704(name, c, s)
                mats[name + ".codes"] = c
                mats[name + ".scales"] = s
            bank.append(mats)
        result.append(bank)
    return result


def synth_experts_aligned(seed: int, layers: int, count: int, width: int) -> list[list[dict[str, bytes]]]:
    """Exact full 64-column RSP tiles, no legacy F672 compaction/tail."""
    if count < 1 or count > 32 or width < 64 or width % 64:
        raise ValueError("expert count or width")
    rng = np.random.default_rng(seed + 3001)
    result = []
    for _ in range(layers):
        bank = []
        for _ in range(count):
            mats = {}
            for name in FFN_MATS:
                rows, cols = (width, base.D_MODEL) if name != "wd" else (base.D_MODEL, width)
                codes, scales = base.rand_mat(rng, rows, cols, 0.5 / np.sqrt(cols))
                mats[name + ".codes"] = codes
                mats[name + ".scales"] = scales
            bank.append(mats)
        result.append(bank)
    return result


def pack_expert(mats: Mapping[str, bytes]) -> bytes:
    record = bytearray()
    for name in FFN_MATS:
        for part in ("codes", "scales"):
            record.extend(b"\0" * (base.align(len(record)) - len(record)))
            record.extend(mats[f"{name}.{part}"])
    record.extend(b"\0" * (base.align(len(record)) - len(record)))
    return bytes(record)


def expert_size(width: int = F) -> int:
    o = 0
    for name in FFN_MATS:
        rows, cols = (width, base.D_MODEL) if name != "wd" else (base.D_MODEL, width)
        for size in (code_bytes(rows, cols), scale_bytes(rows, cols)):
            o = base.align(o) + size
    return base.align(o)


def make_group(shared_group: bytes, bank: list[list[dict[str, bytes]]], count: int, width: int = F,
               gap: int = 0) -> bytes:
    """gap = zero bytes between layer 0's pool and layer 1's shared record (never read; e.g. the USB window)."""
    if len(bank) != 2 or shared_group[:8] != b"T64X5G02":
        raise ValueError("expected 2-layer shared group")
    if gap < 0 or gap % 64:
        raise ValueError("MoE gap must be a non-negative multiple of 64")
    result = bytearray(b"\0" * 64)
    fields = []
    for local in range(2):
        shared_off, shared_len = struct.unpack_from(">II", shared_group, 16 + 8 * local)
        assert shared_off % 64 == 0 and shared_len % 64 == 0
        if local:
            result.extend(b"\0" * gap)
        off = base.align(len(result))
        result.extend(b"\0" * (off - len(result)))
        result.extend(shared_group[shared_off:shared_off + shared_len])
        exp_off = base.align(len(result))
        result.extend(b"\0" * (exp_off - len(result)))
        exp_size = expert_size(width)
        for mats in bank[local]:
            record = pack_expert(mats)
            if len(record) != exp_size:
                raise ValueError("expert records must have fixed compact size")
            result.extend(record)
        fields.append((off, shared_len, exp_off, exp_size))
    result[0:16] = MAGIC + struct.pack(">II", 2, count)
    for i, row in enumerate(fields):
        struct.pack_into(">IIII", result, 16 + i * 16, *row)
    validate_group(bytes(result), count, width)
    return bytes(result)


def validate_group(blob: bytes, count: int, width: int = F) -> list[dict[str, int]]:
    if blob[:8] != MAGIC or len(blob) < 64 or struct.unpack_from(">II", blob, 8) != (2, count):
        raise ValueError("bad MoE group header")
    result = []
    for l in range(2):
        off, n, eo, en = struct.unpack_from(">IIII", blob, 16 + 16 * l)
        if (off | n | eo | en) & 63 or en != expert_size(width) or off < 64 or eo != off + n:
            raise ValueError("MoE layout alignment/size mismatch")
        if eo + count * en > len(blob):
            raise ValueError("expert pool exceeds group")
        result.append(dict(shared_off=off, shared_bytes=n, expert_off=eo, expert_bytes=en))
    if result[1]["shared_off"] < result[0]["expert_off"] + count * result[0]["expert_bytes"]:
        raise ValueError("MoE layer pools overlap")
    if result[-1]["expert_off"] + count * result[-1]["expert_bytes"] != len(blob):
        raise ValueError("unexpected MoE trailing bytes")
    return result


def read_ranges(blob: bytes, count: int, width: int = F) -> list[tuple[int, int]]:
    """Byte ranges of a group the guest reads: header, then per layer shared record + expert pool."""
    return [(0, 64)] + [(v["shared_off"], v["expert_off"] + count * v["expert_bytes"])
                        for v in validate_group(blob, count, width)]


def cart_window_violations(layout: Mapping[str, Mapping[str, int]],
                           ranges: Mapping[str, list[tuple[int, int]]]) -> list[str]:
    """Runtime-read ROM bytes inside the USB debug window or the save area (empty = OK)."""
    bad = []
    usb = (USB_DEBUG_ROM_OFF, USB_DEBUG_ROM_OFF + USB_DEBUG_RESERVE)
    for name, where in sorted(layout.items()):
        for lo, hi in ranges.get(name, [(0, where["bytes"])]):
            a, b = where["rom_offset"] + lo, where["rom_offset"] + hi
            if a < usb[1] and b > usb[0]:
                bad.append(f"{name}[{lo:#x},{hi:#x}) = ROM [{a:#x},{b:#x}) overlaps USB debug window [{usb[0]:#x},{usb[1]:#x})")
            if b > SAVE_ROM_OFF:
                bad.append(f"{name}[{lo:#x},{hi:#x}) = ROM [{a:#x},{b:#x}) reaches the SC64 save area at {SAVE_ROM_OFF:#x}")
    return bad


def make_oracle_bank(experts: list[list[dict[str, bytes]]], count: int, width: int = F) -> bytes:
    out = bytearray(ORACLE_MAGIC + struct.pack(">II", len(experts), count))
    for bank in experts:
        for expert in bank:
            out.extend(pack_expert(expert))
    if expert_size(width) != len(pack_expert(experts[0][0])):
        raise ValueError("expert oracle width mismatch")
    return bytes(out)
