"""Static whole-slab Falcon W8 placement; does not make a cart or SD image."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import struct

from codesign.event_sim.falcon_w8_source_tick import BANK_SHA, SECTOR, card_commands, entries

CART_START = 0x10000000
LOW_END = 0x13800000  # stop before USB aperture; never assume upper cart access
HELD_ROM_SHA = "9b04f1fddce144f5f2469dbc5ac4bb217612d3389bf0b98711104abafb6b0a3d"
ENCODER_BYTES = 1_506_868
ENCODER_SHA = "07c11b0b33d01e3e8649998f977b5e2d24ad16e71366a3c3f68ec72cfa304bd9"
ALIGN = 16


def align(n):
    return (n + ALIGN - 1) & -ALIGN


@dataclass(frozen=True)
class Slab:
    tensor: int
    index: int
    offset: int
    size: int
    sector: int
    calls: int


def inventory(directory):
    result = []
    for i, e in enumerate(directory):
        for j in range(e.count):
            start = e.offset + j * e.slab_bytes
            ops = card_commands(start, e.slab_bytes)
            result.append(Slab(i, j, start, e.slab_bytes, SECTOR * sum(n for _, n, _, _ in ops), len(ops)))
    return result


def knapsack(slabs, max_bytes):
    costs = [align(s.size) for s in slabs]
    # The budget may not share the weight GCD; it is safe to floor it.
    unit = gcd(*costs) if costs else 1
    states = [(0, 0, 0)] * (max_bytes // unit + 1)
    for i, (s, size) in enumerate(zip(slabs, costs, strict=True)):
        w = size // unit
        for used in range(len(states) - 1, w - 1, -1):
            b, c, mask = states[used - w]
            trial = (b + s.sector, c + s.calls, mask | (1 << i))
            if trial[:2] > states[used][:2]:
                states[used] = trial
    mask = states[-1][2]
    return [s for i, s in enumerate(slabs) if mask & (1 << i)]


def leftover(slabs, cart):
    remaining = set(slabs) - set(cart)
    cold_head = [s for s in remaining if s.tensor == 0]
    regular = sum(s.sector for s in remaining), sum(s.calls for s in remaining)
    extra = max(((s.sector, s.calls) for s in cold_head), default=(0, 0))
    return tuple(a + b for a, b in zip(regular, extra, strict=True))


def select(slabs, max_bytes):
    if max_bytes < 0 or not slabs:
        raise ValueError("nonnegative slab capacity and nonempty directory required")
    head = [s for s in slabs if s.tensor == 0]
    body = [s for s in slabs if s.tensor != 0]
    if not head or len({(s.sector, s.calls) for s in head}) != 1:
        raise ValueError("the worst-case objective requires uniform tied head transport")
    # If any tied head slab is cold, worst-case embedding is one full
    # original fetch. Otherwise there is no additional raw-SD read.
    options = [knapsack(slabs, max_bytes)]
    head_bytes = sum(align(s.size) for s in head)
    if head_bytes <= max_bytes:
        options.append(head + knapsack(body, max_bytes - head_bytes))
    return sorted(min(options, key=lambda hot: (leftover(slabs, hot), sum(align(s.size) for s in hot))),
                  key=lambda s: (s.tensor, s.index))


def plan(bank, rom, reserve, capacity, *, encoder=None, full=False):
    directory = entries(bank)
    if sha256(rom).hexdigest() != HELD_ROM_SHA:
        raise ValueError("static envelope requires the pinned raw-SD ROM (not TestFS)")
    if reserve < 0 or not 0 < capacity <= LOW_END - CART_START:
        raise ValueError("requested capacity reaches outside conservative cart window")
    tile_area = CART_START + align(len(rom) + reserve)
    off, length = struct.unpack_from(">2I", bank, 64)
    limit = CART_START + capacity
    after_tok = tile_area + align(length)
    encoder_extent = None
    if encoder is not None:
        if len(encoder) != ENCODER_BYTES or sha256(encoder).hexdigest() != ENCODER_SHA:
            raise ValueError("unexpected Falcon encoder size or SHA-256")
        encoder_extent = dict(bytes=len(encoder), aligned_bytes=align(len(encoder)),
                              cart_address=after_tok, asset_sha256=ENCODER_SHA)
        after_tok += encoder_extent["aligned_bytes"]
    slabs = inventory(directory)
    if after_tok > limit:
        raise ValueError("ROM, extra reserve and tokenizer exceed requested window")
    hot = select(slabs, limit - after_tok)
    cursor = after_tok
    placements = []
    for s in hot:
        placements.append(dict(tensor=s.tensor, slab=s.index, bank_offset=s.offset,
                               cart_address=cursor, bytes=s.size))
        cursor += align(s.size)
    if cursor > limit:
        raise ValueError("placement crossed declared cart limit")
    initial = leftover(slabs, ())
    remaining = leftover(slabs, hot)
    result = dict(evidence="STATIC_CAPACITY_ONLY", bank_sha256=BANK_SHA, raw_sd_rom_sha256=HELD_ROM_SHA,
                  raw_sd_rom_bytes=len(rom), explicit_extra_prefix_reserve_bytes=reserve,
                  window_end=limit, spare_before_window_end_bytes=limit - cursor,
                  tokenizer=dict(bank_offset=off, bytes=length, aligned_bytes=align(length),
                                 cart_address=tile_area,
                                 asset_sha256=sha256(bank[off:off + length]).hexdigest()),
                  cart_slabs=len(hot), cart_head_slabs=sum(s.tensor == 0 for s in hot),
                  cart_matrix_bytes=sum(s.size for s in hot),
                  baseline_worst_raw_sector_bytes=initial[0], baseline_raw_calls=initial[1],
                  remaining_worst_raw_sector_bytes=remaining[0], remaining_worst_raw_calls=remaining[1],
                  placement_sha256=sha256(json.dumps(placements, sort_keys=True).encode()).hexdigest())
    if encoder_extent is not None:
        result["encoder"] = encoder_extent
    if full:
        result["placement"] = placements
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("raw_sd_rom", type=Path)
    p.add_argument("--reserve-bytes", type=int, required=True)
    p.add_argument("--cart-window-mib", type=int, default=56)
    p.add_argument("--encoder", type=Path, help="price the pinned runtime encoder as a separate cart extent")
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    print(json.dumps(plan(a.bank.read_bytes(), a.raw_sd_rom.read_bytes(), a.reserve_bytes,
                          a.cart_window_mib << 20,
                          encoder=a.encoder.read_bytes() if a.encoder else None,
                          full=a.full), sort_keys=True, indent=2))
