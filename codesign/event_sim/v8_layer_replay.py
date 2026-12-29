"""Replay deployed V8 expert bands with a verified ordinary incumbent."""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from codesign.tick_e2e import horizon_residency as hz, joint_residency as jr
from codesign.tick_e2e.cpsat import ScheduleResult
from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.workload import run



def admit_layer(physical, routes, layer):
    """Build one observed layer using aggregate first-decode service prices."""
    phase = physical["phases"][2]
    routed, = [r for r in routes["positions"] if
               (r["phase"], r["layer"], r["position"]) == (2, layer, 23)]
    ranks = {expert: rank for rank, expert in enumerate(routed["ids"])}
    rows = [b for b in phase["expert_demand_unordered"] if b["id"].startswith(f"v8.l{layer}.")]
    if len(ranks) != 4 or len(rows) != 28 * len(ranks):
        raise ValueError(f"incomplete deployed demand for layer {layer}")
    model = "TBRF first decode aggregate operator clocks prorated within role"
    image = "bd8fae0b29570d3965a3b109dc3b1d9486c29f6ce03eecea3555b8edb510b32b"
    rail = phase["rail_count"]
    operators = phase["operators"]
    uncached = defaultdict(int)
    for row in phase["expert_demand_unordered"]:
        if not row["resident"]:
            uncached["down" if row["role"] == "down" else "gate"] += row["padded"]

    def cost(value):
        return Quantity(max(1, round(value)), "cp0_tick", "aggregate_proration", model)

    def ev(id, operation, deps=(), resource=None):
        return Event(id, operation, tuple(deps), (resource,) if resource else (), model,
                     id if resource else None)

    events = [ev("entry", "entry"), ev("route", "route.observed", ("entry",))]
    prices, reqs, info = {}, [], {}
    previous = "route"
    groups = []
    for expert in sorted(ranks):  # ordinary v8x binder constructs ascending expert batches
        own = []
        by_key = {(r["role"], int(r["id"].split(".r")[-1])): r
                  for r in rows if f".e{expert}." in r["id"]}
        for i, (role, row) in enumerate(
            [(r, x) for x in range(0, 512, 64) for r in ("gate", "up")]
            + [("down", x) for x in range(0, 768, 64)]
        ):
            if i == 16:
                drain, activate = (f"e{expert}.{x}" for x in ("drain", "activate"))
                events.extend((ev(drain, "gate.drain", (previous,)),
                               ev(activate, "activation", (drain,), "cpu")))
                prices[activate] = cost(Fraction(operators["activation"]["count"]["outside"], 48))
                previous = activate
            r = by_key[role, row]
            b = jr.Band(r["id"], image, layer, expert, role, row, r["offset"],
                        r["lba"], r["padded"] // 512, r["padded"], r["valid"])
            assert b.lba == 16136448 + b.file_offset // 512
            op = operators["down" if role == "down" else "gate"]
            sd = cost(Fraction(op["count"]["sd"] * b.sd_bytes, uncached["down" if role == "down" else "gate"]))
            pi = cost(Fraction(op["count"]["pi"] * b.pi_bytes, op["pi_bytes"]))
            join = cost(Fraction(rail["join"], phase["pi_calls"]))
            use = b.id + ".use"
            events.append(ev(use, "expert.project_and_fold_proxy", (previous,), "rsp"))
            prices[use] = cost(Fraction(op["count"]["outside"], op["reads"]))
            reqs.append(jr.Request(b.id, b, "route", (use,), sd, pi, join))
            info[use] = {"position": 23, "rank": ranks[expert], "expert": expert}
            previous = use
            own.append(b.id)
        groups.append(tuple(own))
    events.append(ev("done", "layer.done", (previous,)))
    counts = defaultdict(int)
    for r in routes["positions"]:
        if r["phase"] == 1 and r["layer"] == layer:
            for expert in r["ids"]:
                counts[expert] += 1
    return Graph(tuple(events), complete=True), prices, reqs, tuple(groups), counts, info


def admit(physical, routes):
    graph, prices, reqs, groups, counts, info = admit_layer(physical, routes, 10)
    old = reqs[0].band
    assert old.id == "v8.l10.e6.gate.r0"
    # TBLC candidate layer-10 slot and one diagnostic free continuation arena
    # inside Console's conditional TBRF windows. Other layers are outside scope.
    addr = 0x100800 + 10 * 0x7400
    carry = (jr.Resident("cart", old, addr, "prefill.e6.gate.r0", "prefill.e6.ack",
                         (addr - 4, addr + old.sd_bytes + 4)),)
    grants = {"cart": jr.Grant(((addr-4, addr+old.sd_bytes+4), (0x01B40000, 0x01D40000)),
                              align=512),
              "rdram": jr.Grant(((0x802E7140, 0x802F7140),), align=64,
                                guard_before=0, guard_after=0)}
    common = dict(entry="entry", boundary="done", decision="L10", known=("route",), carry=carry)
    observed = tuple((r.band.id, counts[r.band.expert]) for r in reqs)
    control = jr.Policy(mode="fixed", keep=(("cart", old.id),))
    online = jr.Policy(groups=groups[1:], observed=observed, max_resident_units=2)
    return graph, prices, reqs, grants, common, control, online, info


def evaluate(plan, grants, carry, info, *, identity="b18.first_decode.L10"):
    hz.verify_plan(plan, grants, carry=carry)
    workload = run(plan.graph, plan.event_prices, identity=identity,
                   bindings={**plan.bindings, **info}, witness=plan.witness)
    rail = defaultdict(lambda: {"ticks": 0, "calls": 0})
    for row in workload["timeline"]:
        for resource in row["resources"]:
            rail[resource]["ticks"] += row["end"] - row["start"]
            rail[resource]["calls"] += 1
    for t in plan.transfers:
        e = t.events
        assert plan.witness[e["pi_issue"]].end == plan.witness[e["pi_join"]].start
    reused = defaultdict(int)
    for i, a in enumerate(plan.reservations):
        for b in plan.reservations[:i]:
            if a.space == b.space and jr._overlap(a.range, b.range):
                before, after = sorted((a, b), key=lambda r: plan.witness[r.acquire].start)
                assert plan.witness[before.release].end < plan.witness[after.acquire].start
                reused[a.space] += 1
    return {"address_alias_pairs_with_disjoint_time": dict(reused),
            "status": plan.result.status, "makespan": plan.result.makespan,
            "conditional_placement_optimal": plan.result.optimal,
            "traffic": plan.to_dict()["traffic"], "retained_bands": len(plan.next_carry),
            "retained_bytes": sum(r.band.sd_bytes for r in plan.next_carry),
            "retained_experts": sorted({r.band.expert for r in plan.next_carry}),
            "search_attempts": plan.candidates_tried, "search_unknown": plan.candidates_unknown,
            "rail": dict(rail), "operations": workload["attribution"]}


def replay_layers(physical, routes, layers, grants, *, carry=(), retain_current=False):
    """Carry checked residency across admitted waves without inspecting later routes.

    The retention control keeps one whole expert from the current wave, chosen
    by prefill fanout and then expert ID. Passing a new keep set explicitly
    evicts the prior wave's resident data.
    """
    reports = []
    recorded = {row["id"]: row for row in physical["phases"][2]["expert_demand_unordered"]}
    for layer in layers:
        base, prices, requests, groups, counts, info = admit_layer(physical, routes, layer)
        expert_by_band = {r.band.id: r.band.expert for r in requests}
        keep = ()
        if retain_current:
            selected = min(groups, key=lambda group: (
                -counts[expert_by_band[group[0]]], expert_by_band[group[0]]))
            keep = tuple(("cart", band) for band in selected)
        policy = jr.Policy(mode="fixed", keep=keep, groups=groups)
        plan = hz.plan_serial_decision(
            base, prices, requests, grants, entry="entry", boundary="done",
            decision=f"L{layer}", known=("route",), carry=carry, policy=policy, refine=False,
        )
        report = evaluate(plan, grants, carry, info, identity=f"b18.first_decode.L{layer}")
        payload = plan.to_dict()
        recorded_hits = [r.band for r in requests if recorded[r.band.id]["resident"]]
        reports.append({
            "layer": layer, "incoming_bands": len(carry),
            "evictions": payload["evictions"], "next_carry": payload["next_carry"], **report,
            "tbrf_accounting": {
                "cart_hits": len(recorded_hits),
                "sd_calls": len(requests) - len(recorded_hits),
                "sd_bytes": sum(r.band.sd_bytes for r in requests)
                - sum(b.sd_bytes for b in recorded_hits),
                "pi_calls": len(requests),
                "pi_bytes": sum(r.band.pi_bytes for r in requests),
            },
        })
        carry = plan.next_carry
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demand", type=Path)
    parser.add_argument("routes", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=float, default=0.20)
    parser.add_argument("--all-layers", action="store_true",
                        help="replay just the first decode expert waves over layers 0–11")
    args = parser.parse_args()
    physical, routes = (json.loads(p.read_text()) for p in (args.demand, args.routes))
    if args.all_layers:
        grants = {
            "cart": jr.Grant(((0x01B40000, 0x01D40000),), align=512),
            "rdram": jr.Grant(((0x802E7140, 0x802F7140),), align=64,
                              guard_before=0, guard_after=0),
        }
        result = {
            "scope": "first decode expert waves, empty entry, conditional addresses",
            "scratch": replay_layers(physical, routes, range(12), grants),
            "retain_current": replay_layers(physical, routes, range(12), grants,
                                            retain_current=True),
        }
        data = json.dumps(result, separators=(",", ":")) + "\n"
        if args.out:
            args.out.write_text(data)
        else:
            print(data, end="")
        return
    base, prices, reqs, grants, common, control, online, info = admit(physical, routes)
    budget = jr.Budget(max_candidates=3, seconds_per_candidate=args.seconds)
    report, plans = {}, {}
    for name, policy, refine in (("control", control, False), ("horizon", online, True)):
        audit = []
        start = monotonic()
        p = hz.plan_serial_decision(base, prices, reqs, grants, **common, policy=policy,
                            budget=budget, refine=refine, audit=audit)
        elapsed = monotonic() - start
        report[name] = {**evaluate(p, grants, common["carry"], info),
                        "host_seconds": elapsed, "candidates": audit}
        payload = p.to_dict()
        plans[name] = {k: payload[k] for k in
                       ("reservations", "transfers", "witness", "event_prices", "next_carry",
                        "prerequisites", "service_resources")}
    assert report["horizon"]["traffic"] == report["control"]["traffic"]
    assert report["horizon"]["retained_bands"] >= report["control"]["retained_bands"]
    with patch.object(hz, "_solve", return_value=ScheduleResult("UNKNOWN", None, None, None, False)):
        timed = hz.plan_serial_decision(base, prices, reqs, grants, **common,
                                        policy=control, budget=budget)
    assert timed.result.status == "SERIAL_VERIFIED" and timed.candidates_unknown == 1
    hz.verify_plan(timed, grants, carry=common["carry"])
    report["injected_timeout"] = {"status": timed.result.status, "unknown": timed.candidates_unknown}
    if args.out:
        args.out.write_text(json.dumps({"summary": report, "plans": plans}, separators=(",", ":"))+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

# Author · packed-executor · Codex GPT-6.2 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
