"""Generate a one-landing TBLF schedule and guest policy from measured demand."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from codesign.event_sim.v8_layer_replay import admit_layer
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.joint_residency import Grant
from multi_resident_build import geometry
from codesign.tick_e2e.ahead_tick import schedule


def ticks(n):
    return Quantity(round(n), "cp0_tick", "aggregate_proration", "TBLF phase 2")


def transitions():
    return [(role, row) for row in range(0, 512, 64) for role in ("gate", "up")]


def render(allowed):
    table = [i+1 if i in allowed else 16 for i in range(16)]
    return """/* Use only after PI restore on the current admitted scratch miss.
 * Require the next validated scratch miss in the same batch. */
static inline unsigned ahead_next(unsigned ordinal)
{
    static const unsigned char successor[16] = {%s};
    return ordinal < 16u ? successor[ordinal] : 16u;
}
/* Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
""" % ", ".join(map(str, table))


def check_layout(layout, cart=0x12000200):
    scratch = Grant(((0x12000000, 0x12020000),), align=512)
    if not scratch.permits(cart, 65536):
        raise ValueError("ordinary landing outside candidate range")
    regions = [scratch.bounds(cart, 65536), scratch.bounds(0x12010800, 28672)]
    for obj in layout["objects"]:
        addr = layout["assignments"][obj["id"]]
        regions.append((addr-4, addr+obj["size"]+4))
    regions += [layout["exclusions"][i] for i in (0, 2)]
    regions.sort()
    if any(b > c for (_, b), (c, _) in zip(regions, regions[1:])):
        raise ValueError("guard overlap")
    return regions


def load_inputs(timed):
    def read(name):
        return json.loads((timed/name).read_text())
    physical = read("planned-resident/SIM-PHYSICAL-DEMAND.json")
    routes = read("staged-route/SIM-ROUTES.json")
    result = read("fixed-slots/score.json")["captures"]["fixed-slots"]["result"]
    return physical, routes, result


def build(inputs, *, submit=0, poll=0, fallback=0):
    physical, routes, result = inputs
    base, prices, requests, _, counts, bindings = admit_layer(physical, routes, 10)
    phase = result["phases"][2]
    rail = phase["rail"]
    ops = phase["operators"]
    wave, = [w for w in result["waves"] if w["layer"] == 10 and w["phase"] == 2]
    pins = sorted(counts, key=lambda e: (-counts[e], e))[:wave["quota"]]
    assert pins == wave["prior"][:len(pins)] == wave["next"][:len(pins)]
    assert {r.band.expert for r in requests} == {e for e,n in enumerate(wave["fanout"]) if n}
    layout = geometry()
    regions = check_layout(layout)
    hits, early, costs, ordered = set(), set(), {}, []
    hits_total = phase["resident_expert"]["hits"] // 28
    # Use measured SD commands across the phase (includes non-expert work).
    selects = phase["sd_calls"]
    for i, req in enumerate(requests):
        band = req.band
        expert, j = band.expert, i % 28
        gate = j < 16
        if gate:
            assert (band.role, band.row) == transitions()[j] and band.sd_bytes == 28672
        else:
            assert band.role == "down" and band.row == (j-16)*64 and band.sd_bytes == 27136
        assert 0 < band.valid_bytes <= band.pi_bytes == band.sd_bytes <= 65536
        source = 0x12000200
        if expert in pins:
            hits.add(req.id)
            offset = j*28672 if gate else 458752+(j-16)*band.sd_bytes
            source = layout["assignments"][f"l10s{pins.index(expert)}"] + offset
        elif gate and j:
            early.add(req.id)
        bindings[req.id] = dict(band=asdict(band), cart=source, landing=0x802e8780,
                                ordinal=j, hit=req.id in hits)
        op = ops["gate" if gate else "down"]
        n = op["reads"]
        misses = n - hits_total*(16 if gate else 12)
        sd = round(op["sd"]/misses) - submit - poll
        if min(sd, submit, poll, fallback) < 0:
            raise ValueError("invalid command split")
        # Preserve measured role totals. Only the phase-level control split
        # is known, so allocate the role residual proportionally.
        select = round(rail["select"]/selects)
        residual = (op["rail"]-op["sd"]-op["pi"]-select*misses)/n
        keys = ("cache", "arm", "join", "restore")
        total = sum(rail[k] for k in keys)
        controls = {k: ticks(residual*rail[k]/total) for k in keys}
        ordered.append(replace(req, sd=ticks(sd), pi=ticks(op["pi"]/n),
                               join=controls.pop("join")))
        prices[req.consumers[0]] = ticks((op["wall"]-op["reader"])/n)
        costs[req.id] = dict(select=ticks(select), submit=ticks(submit),
                             poll=ticks(poll), tail=ticks((op["reader"]-op["rail"])/n+fallback),
                             **controls)
    for event in base.events:
        if event.id.endswith(".activate"):
            prices[event.id] = ticks(ops["activation"]["wall"]/phase["mix"]["batches"])
    return base, prices, ordered, bindings, hits, early, costs, regions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("timed", type=Path)
    parser.add_argument("--out", type=Path, required=True,
                        help="Existing output directory for the policy and schedule witness")
    args = parser.parse_args()
    inputs = load_inputs(args.timed)
    base, prices, reqs, bindings, hits, early, costs, regions = build(inputs)
    results = {}
    for mode, eligible in (("serial", set()), ("ahead", early)):
        results[mode] = schedule(base, prices, reqs, bindings, hits=hits, early=eligible,
                                 costs=costs, identity="TBLF.L10." + mode)
    timeline = {r["event_id"]: r for r in results["ahead"]["timeline"]}
    allowed = set()
    waits = {}
    for i, req in enumerate(reqs):
        if req.id not in early:
            continue
        previous = reqs[i-1]
        use = timeline[previous.consumers[0]]
        issue = timeline[req.id+".issue"]
        service = timeline[req.id+".service"]
        assert timeline[previous.id+".restore"]["end"] <= issue["start"]
        assert issue["end"] <= use["start"] < service["end"]
        assert max(use["end"], service["end"]) <= timeline[req.id+".landing_acquire"]["start"]
        waits[req.id] = max(0, service["end"]-use["end"])
        allowed.add(bindings[req.id]["ordinal"]-1)
    assert allowed == set(range(15))
    delta = results["serial"]["makespan_ticks"]-results["ahead"]["makespan_ticks"]
    ceiling = sum(min(req.sd.value, prices[reqs[i-1].consumers[0]].value)
                  for i, req in enumerate(reqs) if req.id in early)
    assert delta == ceiling, (delta, ceiling)
    assert all(v["critical"] == v["makespan_ticks"] for v in results.values())
    report = dict(plans=results, guarded_ranges=regions, ceiling=ceiling, credited=0,
                  exposed_command_wait=waits,
                  conditional=True, eligible=sorted(early))
    (args.out/"ahead_policy.inc").write_text(render(allowed))
    (args.out/"ahead_witness.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")
    print({k: (v["status"], v["makespan_ticks"]) for k,v in results.items()}, delta)


if __name__ == "__main__":
    main()

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
