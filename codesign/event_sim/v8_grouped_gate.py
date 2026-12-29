"""Bind exact contiguous SD reads while preserving paired gate/up PI order."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

SECTOR = 512
PAGE = 64 * 1024
SCRATCH = 0x02000000
BAND_SECTORS = 56


def bind(schedule, group_size):
    if group_size not in (1, 2):
        raise ValueError("only one or two bands fit the verified half-page geometry")
    experts = defaultdict(dict)
    for r in schedule["requests"]:
        if r["stage"] not in ("gate", "up"):
            continue
        e = r["extent"]
        key = r["phase"], r["layer"], r["expert"]
        if ((e["padded_bytes"], e["valid_bytes"], e["rows"]) != (BAND_SECTORS * SECTOR, 28416, 64)
                or e["offset"] % SECTOR or e["payload_offset"] != e["offset"] or e["row_start"] % 64):
            raise ValueError("unexpected packed gate/up geometry")
        band = r["stage"], e["row_start"] // 64
        if band in experts[key]:
            raise ValueError("duplicate gate/up band")
        experts[key][band] = e["offset"] // SECTOR
    plans = []
    for (phase, layer, expert), bands in experts.items():
        if set(bands) != {(op, row) for op in ("gate", "up") for row in range(8)}:
            raise ValueError("expected eight gate and eight up bands per expert")
        descriptors, uses = [], []
        for row in range(0, 8, group_size):
            for slot, op in enumerate(("gate", "up")):
                first = bands[op, row]
                if any(bands[op, row+j] != first+j*BAND_SECTORS for j in range(group_size)):
                    raise ValueError("group crosses a file gap")
                sectors = group_size * BAND_SECTORS
                if sectors * SECTOR > PAGE - 2 * SECTOR:
                    raise ValueError("descriptor exceeds guarded half-page")
                descriptors.append(dict(stage=op, row_start=64*row, slot=slot,
                                        file_sector=first, sectors=sectors,
                                        cart_offset=SCRATCH + slot*PAGE + SECTOR))
            for j in range(group_size):
                for index in (len(descriptors)-2, len(descriptors)-1):
                    uses.append(dict(descriptor=index, cart_delta=j*BAND_SECTORS*SECTOR,
                                     padded_pi_bytes=BAND_SECTORS*SECTOR, valid_bytes=28416))
        plans.append(dict(phase=phase, layer=layer, expert=expert, descriptors=descriptors, pi_order=uses))
    return plans


def price(plan, *, rate, post_ms, shared):
    """One SD engine, one PI and one consumer landing, all clocks in ms."""
    descriptors, uses = plan["descriptors"], plan["pi_order"]
    refs = Counter(use["descriptor"] for use in uses)
    ready = set()
    slot_owners = {}
    descriptor_id = use_id = 0
    now = cpu_end = 0.0
    sd_end = pi_end = float("inf")
    sd_active = pi_active = None
    first_pi = None
    overlap_ms = pi_extra_ms = 0.0
    slow = .592 / .557 - 1 if shared else 0
    while use_id < len(uses) or pi_active is not None:
        if sd_end == now:
            ready.add(sd_active)
            sd_active, sd_end = None, float("inf")
        if pi_end == now:
            refs[pi_active] -= 1
            if not refs[pi_active]:
                del slot_owners[descriptors[pi_active]["slot"]]
            cpu_end = now + .55
            pi_active, pi_end = None, float("inf")
        next_pi_ready = use_id < len(uses) and uses[use_id]["descriptor"] in ready
        if (descriptor_id < len(descriptors) and sd_active is None and pi_active is None
                and (shared or not next_pi_ready)):
            d = descriptors[descriptor_id]
            if d["slot"] not in slot_owners:
                slot_owners[d["slot"]] = descriptor_id
                sd_active = descriptor_id
                sd_end = now + post_ms + d["sectors"] * SECTOR * 1000 / rate
                descriptor_id += 1
        if (use_id < len(uses) and pi_active is None and cpu_end <= now
                and uses[use_id]["descriptor"] in ready and (shared or sd_active is None)):
            pi_active = uses[use_id]["descriptor"]
            service = .557 * uses[use_id]["padded_pi_bytes"] / 28416
            if first_pi is None:
                first_pi = now
            if sd_active is not None:
                assert descriptors[sd_active]["slot"] != descriptors[pi_active]["slot"]
                exposed = min(service, (sd_end - now) / (1 + slow))
                overlap_ms += exposed * (1 + slow)
                pi_extra_ms += exposed * slow
                service += exposed * slow
            pi_end = now + service
            use_id += 1
        if use_id == len(uses) and pi_active is None:
            break
        next_time = min(sd_end, pi_end, cpu_end if cpu_end > now else float("inf"))
        if next_time == float("inf"):
            raise ValueError("gate descriptor dependency deadlock")
        now = next_time
    return dict(wall_ms=cpu_end, first_pi_ms=first_pi, overlap_ms=overlap_ms, pi_extra_ms=pi_extra_ms)


def replay(schedule):
    result = {}
    for size in (1, 2):
        plans = bind(schedule, size)
        phases = defaultdict(Counter)
        for p in plans:
            phases[p["phase"]].update(experts=1, sd_calls=len(p["descriptors"]),
                                      sd_bytes=sum(d["sectors"] for d in p["descriptors"])*SECTOR,
                                      pi_calls=len(p["pi_order"]),
                                      pi_bytes=len(p["pi_order"])*BAND_SECTORS*SECTOR)
        example = next(p for p in plans if (p["phase"], p["layer"], p["expert"]) == ("decode1", 1, 2))
        result[size] = dict(phases=phases, example=example, prices=[
            dict(rate=rate, post_ms=post, shared=shared, **price(example, rate=rate, post_ms=post, shared=shared))
            for rate in (18042335.187, 19935000) for post in (0, .15) for shared in (False, True)
        ])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--plans", type=int, choices=(1, 2), help="Export every verified expert plan")
    args = parser.parse_args()
    schedule = json.loads(args.schedule.read_text())
    print(json.dumps(bind(schedule, args.plans) if args.plans else replay(schedule), indent=2))


if __name__ == "__main__":
    main()
