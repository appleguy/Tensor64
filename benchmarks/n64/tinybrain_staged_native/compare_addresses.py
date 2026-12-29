"""Compare native host LIST callbacks to selected queued-expert actions."""
import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import zip_longest
import json
from pathlib import Path

from description_v8 import matrix_band
from joint_placement_v8 import load as load_placement
from joint_ring_v8 import check_cart
from plan_observation import validate
from planner_build import options
from precision_v6 import link
from ring_pi_v8 import check as check_ring


@dataclass(frozen=True)
class Edge:
    op: str
    key: int
    lba: int | None
    cart: int | None
    size: int | None
    ram: int | None


@dataclass(frozen=True)
class HostTrace:
    edges: tuple
    batches: tuple


def parse_host(lines, linked):
    """Translate actual callback pointers through their verified host grant slots."""
    edges = []
    batches = []
    pointers = {}
    for line in lines:
        row = line.strip().split(",")
        if row[0] == "MISS_RELEASE":
            _, key, slot, busy = row
            slot = int(slot)
            if not 0 <= slot < len(linked) or busy not in ("0", "1"):
                raise ValueError(f"RELEASE: invalid host grant or status for key {key}")
            edges.append(Edge("RELEASE", int(key), None, None, None, linked[slot][0]))
        if row[0] != "AUDIT":
            continue
        _, op, key, lba, cart, size, slot, pointer = row
        key, lba, size, slot = map(int, (key, lba, size, slot))
        cart, pointer = int(cart, 16), int(pointer, 16)
        if op == "SD_ISSUE":
            if slot != -1 or pointer:
                raise ValueError(f"SD descriptor unexpectedly names a RAM lease for key {key}")
            if key & 255 == 0:
                batches.append((key >> 24, (key >> 16) & 255, (key >> 8) & 255))
            ram = None
        elif op in ("PI_ISSUE", "PI_JOIN_RESTORE"):
            if not 0 <= slot < len(linked) or not pointer:
                raise ValueError(f"{op}: invalid host grant for key {key}")
            if pointers.setdefault(slot, pointer) != pointer:
                raise ValueError(f"{op}: host pointer changed within grant {slot} for key {key}")
            ram = linked[slot][0]
        else:
            raise ValueError(f"unknown callback {op}")
        edges.append(Edge(op, key, lba, cart, size, ram))
    if len(set(pointers.values())) != len(pointers):
        raise ValueError("host grant pointers alias")
    return HostTrace(tuple(edges), tuple(batches))


def compare_edges(planned, observed):
    """Check address, length, action, identity, and order for every observed edge."""
    for i, (want, got) in enumerate(zip_longest(planned, observed)):
        if want != got:
            raise ValueError(f"callback {i}: expected {want}, observed {got}")


def physical_batches(phases, experts):
    """Recover batch membership and aggregate PI receipts from archived observations."""
    demand = set()
    counters = {}
    for p in phases:
        masks = p["resident_expert"]
        for layer, (used, hit, fill) in enumerate(zip(
                masks["used"], masks["hit"], masks["fill"], strict=True)):
            if (used >> experts) or (hit | fill) & ~used or hit & fill:
                raise ValueError(f"phase {p['i']}, layer {layer}: invalid expert masks")
            missed = used & ~(hit | fill)
            demand.update((p["i"], layer, e) for e in range(experts) if missed & (1 << e))
        if "ring" in p:
            ring = p["ring"]
            if any(ring[k] != ring["pi"] for k in ("posted", "ready", "use", "release")):
                raise ValueError(f"phase {p['i']}: incomplete physical ring")
            counters[p["i"]] = ring["pi"], ring["bytes"], p["rpi"]["early"]
    return demand, counters


def planned_edges(whole, desc, pages, linked, batches):
    """Bind live keys to producer LBA and selected guarded CART/RDRAM slots."""
    if whole["image"] != desc["image"] or len(whole["layout"]) != len(linked):
        raise ValueError("incompatible image or linked layout")
    layout = whole["layout"]
    for (lo, hi), (base, end) in zip(layout, linked, strict=True):
        if lo != base or not lo < hi <= end:
            raise ValueError("planned grants differ from linked symbol spans")

    groups = {g["layer"]: g for g in whole["groups"]
              if g["kind"] == "expert" and g["role"] == "bypass"}
    early = {layer: check_ring(g["actions"], len(g["requests"]), g["id"], len(linked),
                              next(i for i, r in enumerate(g["requests"]) if r["role"] == "down"))
             for layer, g in groups.items()}
    edges = []
    totals = {}
    for phase, layer, expert in batches:
        if any(not 0 <= value < 256 for value in (phase, layer, expert)):
            raise ValueError("batch does not fit emitted key")
        keybase = (phase << 24) | (layer << 16) | (expert << 8)
        group = groups[layer]
        bands = []
        for i, request in enumerate(group["requests"]):
            matrix = desc["expert_layers"][layer]["roles"][request["role"]]
            band = matrix_band(desc, matrix, layer, request["role"], expert,
                               request["row"] // matrix["rows"], request["id"])
            if (i >= 256 or request["lba"] is not None or
                    (request["row"], request["sectors"], request["pi_bytes"]) !=
                    (band.row, band.sd_sectors, band.pi_bytes)):
                raise ValueError(f"{group['id']}: wrong model band at request {i}")
            bands.append(band)
        count = totals.setdefault(phase, Counter())
        count.update(batches=1, packets=len(bands), bytes=sum(b.pi_bytes for b in bands),
                     early=early[layer])
        for i, op, page, slot in group["actions"]:
            request, band = group["requests"][i], bands[i]
            cart, ram = request["cart"], request["ram"]
            if (cart != pages[page][0] + 4 or cart + band.pi_bytes > pages[page][1] - 4 or
                    ram != layout[slot][0] or ram + band.pi_bytes > layout[slot][1]):
                raise ValueError(f"{group['id']}: action exceeds its CART or RDRAM lease")
            if op == "SD_ISSUE":
                edges.append(Edge(op, keybase | i, band.lba, cart,
                                  band.sd_sectors * desc["sector_bytes"], None))
            elif op in ("PI_ISSUE", "PI_JOIN_RESTORE"):
                edges.append(Edge(op, keybase | i, band.lba, cart, band.pi_bytes, ram))
            elif op == "RELEASE":
                edges.append(Edge(op, keybase | i, None, None, None, ram))
    return edges, totals


def reconcile(whole, desc, pages, linked, host_lines, phases):
    host = parse_host(host_lines, linked)
    demand, physical = physical_batches(phases, desc["experts"])
    if len(host.batches) != len(set(host.batches)) or set(host.batches) != demand:
        raise ValueError("callback batch membership differs from physical miss demand")
    edges, totals = planned_edges(whole, desc, pages, linked, host.batches)
    compare_edges(edges, host.edges)
    if {p: (v["packets"], v["bytes"], v["early"]) for p, v in totals.items()} != physical:
        raise ValueError("scheduled packet, byte or early counts differ from physical receipts")
    return {"edges": len(edges), "phases": totals}


def read_inputs(bundle, nm):
    _, flags = options(bundle)

    def path(flag):
        return Path(flags[flags.index(flag) + 1])

    def read(flag):
        return json.loads(path(flag).read_text())

    whole, desc = read("--whole-schedule"), read("--model-description")
    policy = load_placement(path("--placement"), description=desc)
    pages, _ = check_cart(path("--roll-controller").read_text(), policy)
    symbols = link(nm)
    return whole, desc, pages, [symbols[name] for name in ("buffer", "hp_second")]


def audit(bundle, nm, capture, log):
    receipt = json.loads(capture.read_text())
    rom = receipt["result"]["rom_zhash"]
    if rom != receipt["rom_zhash"] or not receipt["result"]["physical"]:
        raise ValueError("expected matching physical capture identity")
    result = validate(capture.with_name("usb.log").read_text(), rom_zhash=rom)
    if result["phases"] != receipt["result"]["phases"]:
        raise ValueError("archived phase receipts disagree with decoded USB")
    with log.open() as rows:
        return reconcile(*read_inputs(bundle, nm), rows, result["phases"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("bundle", "nm", "capture", "log"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.bundle, args.nm, args.capture, args.log), sort_keys=True))

# tensor64-vr4300 · Codex GPT-6 · 01a2c2f6-fd3d-7ce1-b81b-e84724eef835 · trial-r79.1
