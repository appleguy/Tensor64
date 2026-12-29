"""Bind two consecutive dense W8 bands to the same selector as N1 and v6.

The HVW probe ran band 0 from a preload and fetched bands 1 and 2. Here
we fetch AND consume 1 and 2, with the steady W1 and F1 prices. The probe's
cart cuts and relative ring addresses are inputs, not live grants. This
is a service sensitivity, not a reconstruction of the probe wall clock.
"""
from dataclasses import asdict
from math import ceil
import json
from pathlib import Path

from . import haidass_vocab_calendar as hvw
from .haidass_tick import LAYERS, REVISION, VOCAB, WIDTH
from .projection_tick import PI_MB_S
from ..tick_e2e import joint_homes, model_description as md
from ..tick_e2e.event_ir import Event, Graph
from ..tick_e2e.inventory import Quantity
from ..tick_e2e.joint_assembly import Assembly
from ..tick_e2e.joint_guest import Wave
from ..tick_e2e.joint_precision import Access, Geometry, Precision
from ..tick_e2e.joint_residency import CatalogSpan, Grant, Policy, Resident


def bind(receipt, *, mb_s=PI_MB_S):
    _, clocks, control = hvw.controls(receipt)
    if mb_s <= 0 or hvw.N * hvw.BAND != VOCAB * (WIDTH + 4):
        raise ValueError("invalid W8 geometry or PI service")
    image = "HVW." + hvw.PIN
    model = dict(schema="tick-model-v1", architecture="Haidass-" + REVISION,
                 routing="dense", layers=LAYERS, experts=0, top_k=0, image=image)
    cuts = [c for c in receipt["cuts"] if c["mode"] == "old"]
    if not cuts or sum(c["bytes"] for c in cuts) != 2 * hvw.BAND:
        raise ValueError("expected two complete W8 bands")
    start = hvw.BASE + hvw.BAND
    events = [Event("entry", "entry", (), (), image),
              Event("weights", "dense_ready", ("entry",), (), image)]
    packets, carry, loads = [], [], []
    services, prices = {}, {}
    previous = "weights"
    cursor = 0
    for i, cut in enumerate(cuts):
        offset = cursor % hvw.BAND
        size, src = cut["bytes"], cut["cart"]
        if (cut["piece"] != i or cut["dest"] != start + cursor or
                src != cuts[0]["cart"] + cursor or (src | size) & 7 or
                size <= 0 or offset + size > hvw.BAND):
            raise ValueError("cut is not a contiguous fragment of one W8 band")
        if offset == 0:
            loads.append([])
            use = "band" + str(len(loads))
            events.append(Event(use, "ordered_w8_and_fold", (previous,), ("rsp", "cpu"),
                                image, use))
            prices[use] = Quantity(clocks["w1"] + clocks["f1"], "cp0_tick",
                                   "model", "HVW steady W and F medians")
            previous = use
        key = "cut" + str(i)
        span = CatalogSpan(key, image, "tied_w8", size, src)
        packets.append(md.Packet(key, span, offset, (use,), "weights"))
        loads[-1].append(key)
        carry.append(Resident("cart", span, src, "ready." + key, image))
        services[key] = (None, Quantity(ceil(size*hvw.HZ/(mb_s*1e6)), "cp0_tick",
                                        "model", "PI service sensitivity"),
                         Quantity(control, "cp0_tick", "model", "HVW per-cut control estimate"))
        cursor += size
    events.append(Event("done", "handback", (previous,), (), image))
    for group in loads:
        md.layout(model, [p for p in packets if p.key in group], hvw.BAND)
    workload, requests = md.bind(model, image, Graph(tuple(events), complete=True),
                                 packets, prices=prices, services=services)
    cart = tuple((r.address, r.address + r.band.pi_bytes) for r in carry)
    ram = tuple((p, p+hvw.BAND) for p in (start, start+hvw.BAND))
    grants = {k: Grant(v, align=8, guard_before=0, guard_after=0)
              for k, v in (("cart", cart), ("rdram", ram))}
    policy = Policy(mode="fixed", keep=tuple(("cart", r.band.id) for r in carry))
    wave = Wave(workload, requests, grants, tuple(carry), policy,
                frozenset(group[0] for group in loads[1:]), {}, known=("weights",),
                assembly=Assembly(tuple(map(tuple, loads))))
    return wave, clocks["w1"]


def solve(receipt, config, *, mb_s=PI_MB_S):
    wave, w8 = bind(receipt, mb_s=mb_s)
    ram = wave.grants["rdram"].windows
    def trace(w, plan, detail):
        # Count each assembled W8 use once, even across cart cuts. Linear
        # progress across that bracket is a sensitivity. Exclude the CPU fold.
        by_key = {r.id: r for r in plan.reservations}
        spans = {}
        for transfer in plan.transfers:
            loc = by_key[transfer.ram]
            pi = plan.witness[transfer.events["pi_issue"]]
            yield Access(pi.start, pi.end, "PI", loc.address, loc.size)
            user, = transfer.consumers
            lo, hi = spans.get(user, (loc.address, loc.address))
            if loc.address != hi:
                raise ValueError("noncontiguous band assembly")
            spans[user] = lo, hi + loc.size
        for user, (lo, hi) in spans.items():
            use = plan.witness[user]
            yield Access(use.start, use.start + w8, "SP", lo, hi-lo)

    region = ram[0][0], ram[-1][1]
    spec = Precision(Geometry(**config["geometry"]), (region,)*2,
                     (("forward", ram), ("reverse", ram[::-1])), trace,
                     config["prices"], config["seconds"], ((0, 0),)*2)
    program = joint_homes.Program("resident_w8", (), (), ((),)*len(wave.requests))
    result, plan = joint_homes.select(wave, (), (program,), precision=spec)
    by_key = {r.id: r for r in plan.reservations}
    return dict(precision=result["precision"], actions=result["actions"],
                transfers=[(t.band.source, by_key[t.ram].address, t.band.pi_bytes)
                           for t in plan.transfers], traffic=asdict(plan.traffic),
                pi_MB_s=mb_s, revision=REVISION, probe=hvw.PIN)


if __name__ == "__main__":
    import sys
    print(json.dumps(solve(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])), indent=2))


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
