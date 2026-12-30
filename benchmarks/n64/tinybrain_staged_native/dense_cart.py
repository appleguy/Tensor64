"""Choose a resident cartridge packing after the dense issue order is known."""
from dataclasses import replace

from codesign.tick_e2e.joint_precision import choose


def select(dense, memory, sector, costs, seconds, *, bank_bytes=1 << 24):
    """Rank complete covers by modeled exposed PI sectors, with baseline first.

    Costs map absolute bank bases to sensitivity units per exposed sector.
    An early issue can still wait. Zero weight for it here only excludes that
    uncertain interval from this sensitivity, and never reduces modeled wall.
    """
    if (type(sector) is not int or sector <= 0 or type(bank_bytes) is not int
            or bank_bytes < sector or bank_bytes % sector
            or not isinstance(costs, dict)):
        raise ValueError("invalid cartridge bank geometry or costs")
    prices = {}
    for key, value in costs.items():
        base = int(key, 0) if isinstance(key, str) else key
        if (type(base) is not int or base < 0 or base % bank_bytes or base in prices
                or type(value) is not int or value < 0):
            raise ValueError("invalid cartridge bank cost")
        prices[base] = value

    regions = {"attention_cart": [], "head_cart": []}
    wall = 0
    for wave in dense["waves"]:
        region = regions["head_cart" if wave["role"] == "head" else "attention_cart"]
        uses = 0
        issued = set()
        packets = wave["packets"]
        for i, op, _, _ in wave["actions"]:
            if op == "PI_ISSUE":
                if not 0 <= i < len(packets) or i in issued or i < uses:
                    raise ValueError("invalid dense PI issue")
                issued.add(i)
                region.append((packets[i], i == uses))
            uses += op == "USE"
        if len(issued) != len(packets) or uses != len(packets):
            raise ValueError("incomplete dense PI issue")
        wall += wave["end"] - wave["start"]

    audit = {}
    for name, region in regions.items():
        lo, hi = memory[name]
        baseline = tuple(p["source"] for p, _ in region)
        if any(p["bytes"] <= 0 or p["bytes"] % sector or p["source"] % sector for p, _ in region):
            raise ValueError("unaligned dense payload")
        cursor = lo
        for addr, size in sorted((p["source"], p["bytes"]) for p, _ in region):
            if addr != cursor:
                raise ValueError("dense cartridge grant has a hole or alias")
            cursor += size
        if cursor != hi:
            raise ValueError("dense cartridge grant differs from payload sum")
        layouts = {baseline: "baseline"}
        for exposed_first in (True, False):
            order = sorted(range(len(region)), key=lambda i: region[i][1] != exposed_first)
            starts = [0] * len(region)
            cursor = lo
            for i in order:
                starts[i] = cursor
                cursor += region[i][0]["bytes"]
            layouts.setdefault(tuple(starts), "exposed-first" if exposed_first else "exposed-last")

        def exposure(starts):
            total = 0
            for (packet, exposed), start in zip(region, starts, strict=True):
                if exposed:
                    end = start + packet["bytes"]
                    bank = start // bank_bytes * bank_bytes
                    while bank < end:
                        overlap = min(end, bank + bank_bytes) - max(bank, start)
                        total += overlap // sector * prices.get(bank, 0)
                        bank += bank_bytes
            return total

        rows = [dict(label=label, windows=((lo, hi),), early=False, wall=wall,
                     metrics={"exposure": exposure(addresses)})
                for addresses, label in layouts.items()]
        index, status = choose(rows, {"wall": 1, "exposure": 1}, seconds)
        starts = tuple(layouts)[index]
        for (packet, _), address in zip(region, starts, strict=True):
            packet["source"] = address
        audit[name] = dict(rows=rows, index=index, status=status, bank_bytes=bank_bytes,
                           exposure_per_sector=prices,
                           relocated=sum(a != b for a, b in zip(baseline, starts, strict=True)))
    return audit


def bind_wave(wave, packets, aperture):
    """Bind checked producer packet rows to the real resident transport wave."""
    grant = replace(wave.grants["cart"], windows=(tuple(aperture),))
    carry = []
    bindings = dict(wave.model.bindings)
    for r, resident, packet in zip(wave.requests, wave.carry, packets, strict=True):
        band = r.band
        addr = packet["cart"]
        if (resident.band != band or resident.space != "cart"
                or (packet["lba"], packet["pi_bytes"], packet["valid_bytes"], packet["row"])
                != (band.lba, band.pi_bytes, band.valid_bytes, band.row)
                or not grant.permits(addr, band.pi_bytes)):
            raise ValueError("dense cartridge row differs from admitted packet")
        carry.append(replace(resident, address=addr, guarded_range=None))
        for user in r.consumers:
            if "source" in bindings.get(user, {}):
                bindings[user] = dict(bindings[user], source=addr)
    if all(a.address == b.address for a, b in zip(carry, wave.carry, strict=True)):
        return wave
    spans = sorted((c.address, c.address+c.band.pi_bytes) for c in carry)
    if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
        raise ValueError("dense resident packets overlap")
    return replace(wave, carry=tuple(carry), grants={**wave.grants, "cart": grant},
                   model=replace(wave.model, bindings=bindings))

# Author · Codex GPT-6.2 Sol · 01a2c56d-0e0d-7340-9234-57716adac88c · trial-r79.1
