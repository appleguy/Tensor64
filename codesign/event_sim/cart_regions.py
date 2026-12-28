"""Assign Image C cart addresses to a saved static Tick placement.

Only graph shapes and the selected placement are used. No model data, schedule
search, hardware access or change to the input trace. Addresses are offsets
from the cart SDRAM base. A compact layout is a capacity witness, not a ROM.
"""
import argparse
import json
from pathlib import Path

from .cart_schedule import InsufficientCartCapacity

KIB = 1024
MIB = 1024 * KIB
USB = 56 * MIB
RESUME = 57 * MIB
SAVE = 64 * MIB - 128 * KIB
SPLIT = USB + SAVE - RESUME
PAGE = 128 * KIB


def assign(layout, transfers, *, limit, slots):
    """Pin staging below USB and put each resident slab wholly in one pool.

    The prefix includes program, fixed parameters and any reserved state.
    A bounded build must keep USB in [56,57) MiB and the upper pool clear of
    other owners. Reserve the gather separately from the streaming ring.
    """
    if not 0 < limit <= SPLIT or limit % 512:
        raise ValueError("cart limit must fit a standard or bounded-USB map")
    fixed = layout["image_bytes"] - layout["projection_bytes"]
    bank, gather = layout["sd_bank_bytes"], layout["gather_sd_bytes"]
    if (fixed < 0 or fixed % 8 or min(bank, gather, slots) < 0 or
            bank % 512 or gather % 512 or bool(bank) != bool(slots)):
        raise ValueError("invalid prefix, sector packing or staging slots")
    low_limit = min(limit, USB)
    bank_base = low_limit - slots * bank
    low_end = bank_base - gather
    if fixed > low_end:
        raise InsufficientCartCapacity("program, state and staging exceed the low pool")
    bases = [bank_base + i * bank for i in range(slots)]
    starts = [fixed, RESUME]
    ends = [low_end, RESUME + limit - low_limit]
    cursors = starts.copy()
    addresses = {}
    cold = splits = 0
    for name, t in transfers.items():
        size = t["size"]
        if size <= 0 or size % 8:
            raise ValueError(f"invalid PI slab size for {name}")
        if "refill" in t:
            slot, off = t["sd_bank"], t["sd_bank_offset"]
            if not 0 <= slot < slots or off < 0 or off % 8 or off + size > bank:
                raise ValueError(f"staged PI slab outside its buffer for {name}")
            start = bases[slot] + off
            cold += size
        else:
            # Preserve transfer order. A smaller later slab may fill the last
            # gap below USB. Never cut a reader in two to cross the USB hole.
            pool = next((i for i in range(2) if cursors[i] + size <= ends[i]), None)
            if pool is None:
                raise InsufficientCartCapacity(f"whole-slab placement ran out at {name}")
            start = cursors[pool]
            cursors[pool] += size
        addresses[name] = start
        splits += (start + size - 1) // PAGE - start // PAGE
    free = [end - cur for end, cur in zip(ends, cursors)]
    if cold != layout["cold_bytes"] or limit - sum(free) != layout["cart_bytes"]:
        raise ValueError("placement disagrees with selected cold or resident byte count")
    return dict(fixed_end=fixed, low=[fixed, cursors[0]],
                high=[RESUME, cursors[1]] if limit > USB else None,
                gather=[low_end, bank_base] if gather else None,
                stage_bases=bases, bank_bytes=bank, low_free=free[0], high_free=free[1],
                pi_slabs=len(addresses), pi_page_crossings=splits, offsets=addresses)


def placement(layout, transfers, *, limit, slots, offsets=False):
    """Place the public graph's scalar prefix before the first 8-byte PI slab.

    Preserve the saved byte counters for timing replay. Any alignment padding
    consumes real low-pool space and receives no transfer or timing credit.
    """
    prefix = layout["image_bytes"] - layout["projection_bytes"]
    if prefix < 0:
        raise ValueError("negative cart prefix")
    pad = -prefix % 8
    aligned = dict(layout, image_bytes=layout["image_bytes"] + pad,
                   cart_bytes=layout["cart_bytes"] + pad)
    budget = dict(alignment_bytes=pad, placement_bytes=aligned["cart_bytes"])
    try:
        fit = assign(aligned, transfers, limit=limit, slots=slots)
    except InsufficientCartCapacity as exc:
        return dict(budget, bank_bytes=layout["sd_bank_bytes"], placed=False, reason=str(exc))
    if not offsets:
        del fit["offsets"]
    return dict(budget, placed=True, **fit)


def inspect(rows, *, offsets=False):
    """Map archived public_tick --early-sd output without rerunning its scheduler."""
    from .public_tick import describe, plans
    graphs, results = {}, []
    for row in rows:
        if row.get("scheduler") != "bounded_early_sd":
            raise ValueError("cart maps require public_tick --early-sd rows with bounded geometry")
        key = row["model"], row["context"], row["head_bits"]
        if key not in graphs:
            graphs[key] = [describe(*key)]
            if key[0] == "klm":
                graphs[key].append(describe(*key, state_bits=16))
        bank = row["sd_bank_bytes"]
        matches = []
        for graph in graphs[key]:
            if graph[0].graph["revision"] != row["revision"]:
                raise ValueError("graph revision differs from saved result")
            options = plans(*graph, slots=row["slots"], cart_limit=row["cart_limit_bytes"],
                            rings=(row["ring_bytes"] // KIB,), banks=(bank // KIB,),
                            skip_infeasible=True)
            matches.extend((layout, data[2]) for layout, data in options
                           if all(row[k] == v for k, v in layout.items()))
        if len(matches) != 1:
            raise ValueError("could not identify the original placement from its saved fields")
        summary = {k: row[k] for k in ("model", "revision", "context", "head_bits",
                   "cart_limit_bytes", "cart_bytes", "streamed_head", "slots", "ms")}
        fit = placement(*matches[0], limit=row["cart_limit_bytes"], slots=row["slots"], offsets=offsets)
        if "slot_plan" in row:
            for key, value in dict(fit, slots=row["slots"]).items():
                if key != "offsets" and row["slot_plan"].get(key) != value:
                    raise ValueError(f"saved cart placement differs at {key}")
        results.append(dict(summary, **fit))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, help="saved public_tick --early-sd JSON")
    parser.add_argument("--offsets", action="store_true", help="include offsets per PI transfer")
    args = parser.parse_args()
    print(json.dumps(inspect(json.loads(args.rows.read_bytes()), offsets=args.offsets),
                     separators=(",", ":")))


if __name__ == "__main__":
    main()
