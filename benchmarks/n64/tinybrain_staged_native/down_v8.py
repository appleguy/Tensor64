"""Matched down read-ahead scheduling and physical TBAH phase sensitivity."""
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

from ahead_v8 import check_layout
from codesign.tick_e2e.ahead_tick import schedule
from codesign.tick_e2e.inventory import Quantity
from down_template import batches, describe, descriptors
from multi_resident_build import geometry


def ticks(value):
    return Quantity(round(value), "cp0_tick", "aggregate_proration", "TBAH physical phase")


def calibration(result, phase, shapes):
    waves = [w for w in result["waves"] if w["phase"] == phase["i"]]
    down = phase["operators"]["down"]
    ahead = phase["ahead"]
    misses = jobs = reads = 0
    work = []
    for wave in waves:
        _, table, sectors, _ = shapes[wave["layer"]]
        for expert, fan in enumerate(wave["fanout"]):
            if not fan:
                continue
            reads += len(table)
            jobs += fan*len(table)
            if not wave["hit"] & (1 << expert):
                misses += sectors*len(table)
            if wave["bypass"] & (1 << expert):
                work.extend((sectors, fan) for j in table if j < len(table))
    assert jobs == phase["projection"]["djobs"] and reads == down["reads"]
    assert misses*512 == phase["projection"]["down_bytes"] - sum(
        w["hit"].bit_count()*len(shapes[w["layer"]][1])*shapes[w["layer"]][2]*512
        for w in waves)
    return dict(sd_sector=down["sd"]/misses, pi_sector=down["pi"]/down["sectors"],
                use_job=(down["wall"]-down["reader"])/jobs,
                issue=ahead["issue"]/ahead["submit"], sample=ahead["sample"]/ahead["submit"],
                select=phase["rail"]["select"]/(phase["sd_calls"]-ahead["submit"])), work


def forecast(result, shapes):
    rows = []
    for phase in result["phases"][1:]:
        c, work = calibration(result, phase, shapes)
        hidden = sum(min(c["sd_sector"]*n, c["use_job"]*f) for n,f in work)
        cost = len(work)*(c["issue"]+c["sample"]-c["select"])
        rows.append(dict(phase=phase["i"], posts=Counter(n for n,f in work), prices=c,
                         bytes=sum(n*512 for n,f in work), hidden=hidden, moved_delta=cost,
                         original=phase["ticks"], projected=phase["ticks"]-hidden+cost))
    delta = sum(r["original"]-r["projected"] for r in rows)
    return dict(rows=rows, whole_seconds=(result["ids"]["total"]-delta)/result["hz"],
                mean_seconds=sum(r["projected"] for r in rows[1:])/3/result["hz"])


def layer_plan(admission, result, shapes, layer, active):
    base, original, reqs, _, _, info = admission
    prices, bindings = dict(original), dict(info)
    phase = result["phases"][2]
    wave, = [w for w in result["waves"] if w["phase"] == 2 and w["layer"] == layer]
    pins = wave["prior"][:wave["quota"]]
    assert pins == wave["next"][:wave["quota"]]
    assert {r.band.expert for r in reqs} == {e for e,f in enumerate(wave["fanout"]) if f}
    layout = geometry()
    check_layout(layout)
    c, _ = calibration(result, phase, shapes)
    ahead = phase["ahead"]
    rail = phase["rail"]
    costs, hits, early, ordered = {}, set(), set(), []
    for expert, batch in batches(reqs):
        split, table, sectors, valid = describe(batch)
        offset = 0
        for j, req in enumerate(batch):
            band = req.band
            down = j >= split
            op = phase["operators"]["down" if down else "gate"]
            post = False
            source = 0x12000200
            if expert in pins:
                source = layout["assignments"][f"l{layer}s{pins.index(expert)}"] + offset
                hits.add(req.id)
            elif down:
                k = j-split
                post = active and k > 0 and table[k-1] == k
            else:
                post = j > 0
            if post:
                early.add(req.id)
            assert band.sd_bytes == band.pi_bytes <= 65536
            bindings[req.id] = dict(band=asdict(band), cart=source, landing=0x802e9ec0,
                                    ordinal=j, hit=req.id in hits)
            offset += band.sd_bytes
            if down:
                sd = sectors*c["sd_sector"]
                pi = sectors*c["pi_sector"]
                use = c["use_job"]*wave["fanout"][expert]
            else:
                # Reconstruct posted service from busy windows plus exposed wait.
                assert ahead["busy"] == ahead["submit"]
                sd = ((ahead["wait"]+ahead["busy_window"])/ahead["submit"] if post
                      else (op["sd"]-ahead["wait"])/(ahead["submit"]/(split-1)))
                pi = op["pi"]/op["reads"]
                use = ahead["window"]/ahead["submit"]
            prices[req.consumers[0]] = ticks(use)
            ordered.append(replace(req, sd=ticks(sd), pi=ticks(pi),
                                   join=ticks(rail["join"]/phase["calls"])))
            costs[req.id] = dict(select=ticks(0 if post else c["select"]),
                                 submit=ticks(c["issue"] if post else 0),
                                 poll=ticks(c["sample"] if post else 0),
                                 tail=ticks((op["reader"]-op["rail"])/op["reads"]),
                                 **{k: ticks(rail[k]/phase["calls"]) for k in ("cache","arm","restore")})
        assert offset == next(o["size"] for o in layout["objects"] if o["id"] == f"l{layer}s0")
    for event in base.events:
        if event.id.endswith(".activate"):
            prices[event.id] = ticks(phase["operators"]["activation"]["wall"]/phase["mix"]["batches"])
    return schedule(base, prices, ordered, bindings, hits=hits, early=early,
                    costs=costs, identity=f"L{layer}.down.{active}")


def check(plan, admission):
    spans = {r["event_id"]: r for r in plan["timeline"]}
    assert plan["makespan_ticks"] == plan["critical"]
    progress = []
    previous = None
    for req in admission[2]:
        def at(name):
            return spans[req.id+"."+name]
        transfer = at("transfer")
        if previous:
            assert previous["release"]["end"] <= at("landing_acquire")["start"]
            if not transfer["binding"]["hit"]:
                assert previous["restore"]["end"] <= at("select")["start"]
                if at("issue")["end"] < previous["release"]["end"]:
                    assert req.band.expert == previous["band"].expert
                    if req.band.role == "down":
                        assert previous["band"].role == "down"
                        progress.append(req.id)
        if not transfer["binding"]["hit"]:
            assert at("service")["end"] <= at("ready")["end"] <= transfer["start"]
        assert transfer["end"] == at("join")["start"]
        assert at("restore")["end"] <= at("use")["start"]
        assert at("use")["end"] <= at("release")["start"]
        previous = dict(release=at("release"), restore=at("restore"), band=req.band)
    return progress


def main(timed, out):
    result = json.loads((timed/"fixed-slots/AHEAD-ACTIVE-SCORE.json").read_text())[
        "captures"]["ahead-active"]["result"]
    layers = descriptors(timed)
    shapes = [describe(next(batches(a[2]))[1]) for a in layers]
    report = forecast(result, shapes)
    print(json.dumps(report, indent=2))
    report["layers"] = {}
    for layer in (1,10):
        plans = {}
        for active in (False, True):
            plan = layer_plan(layers[layer], result, shapes, layer, active)
            posted = check(plan, layers[layer])
            assert len(posted) == (len(shapes[layer][1])-1)*sum(
                w["bypass"].bit_count() for w in result["waves"]
                if w["layer"] == layer and w["phase"] == 2)*active
            print(layer, active, plan["status"], plan["critical"], len(posted))
            plans["down" if active else "gate"] = plan
        assert [x["binding"] for x in plans["down"]["timeline"] if x["event_id"].endswith(".transfer")] == [
            x["binding"] for x in plans["gate"]["timeline"] if x["event_id"].endswith(".transfer")]
        report["layers"][layer] = plans
    out.write_text(json.dumps(report, separators=(",",":"))+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
