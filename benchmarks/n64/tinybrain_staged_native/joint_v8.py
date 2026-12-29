"""Bind the measured V8 controls to the common ordered wave interface."""
from dataclasses import replace
import json
from pathlib import Path
import sys

from codesign.tick_e2e import joint_residency as jr
from codesign.tick_e2e.workload import ModelWorkload
from codesign.tick_e2e.event_ir import Graph, Event
from codesign.tick_e2e.inventory import Quantity
from head_pi_template import admitted, PACKED_LBA
from head_pi_v8 import calibrate
from planned_resident_build import PACKED_HASH
from down_template import descriptors, batches, describe
from codesign.tick_e2e.joint_guest import Wave, plan, emit, array

# TBJG linked geometry supplied by lowering. Conditional on live admission.
RAM = ((0x802fe080,0x8030e080),(0x8007f940,0x8008f940))


def grant(windows):
    return jr.Grant(tuple(windows), align=64, guard_before=0, guard_after=0)


def ticks(n):
    return Quantity(round(n),"cp0_tick","aggregate_proration","b18 observed brackets")


def workload(name,requests,prices,bindings):
    events = [Event("entry","entry",(),(),name), Event("route","admitted",("entry",),(),name)]
    last = "route"
    for request in requests:
        for use in request.consumers:
            events.append(Event(use,"project_and_fold",(last,),("rsp",),name,use))
            last = use
    events.append(Event("done","done",(last,),(),name))
    return ModelWorkload(Graph(tuple(events),complete=True),prices,name,bindings)


def head(phase, destinations):
    packets = admitted()
    requests, carry, setup, prices, bindings = [], [], {}, {}, {}
    for i,(p,cost) in enumerate(zip(packets,calibrate(phase,packets))):
        key = f"head{i}"
        b = jr.Band(key,PACKED_HASH,0,0,"head",p.row,p.sector*512,PACKED_LBA+p.sector,
                    p.padded//512,p.padded,p.valid)
        carry.append(jr.Resident("cart",b,p.cart,"prefill."+key,"prefill.complete"))
        use = key+".use"
        requests.append(jr.Request(key,b,"route",(use,),ticks(1),cost["transfer"],
                                   ticks(sum(cost[k].value for k in ("join","restore","publish")))))
        setup[key] = ticks(cost["cache"].value+cost["arm"].value)
        prices[use] = cost["consume"]
        bindings[use] = {"first":p.row,"rows":p.rows,"ordered_reduce":(i+1)%8==0 or i+1==len(packets)}
    grants = {"cart":grant([(packets[0].cart,packets[-1].cart+packets[-1].padded)]),
              "rdram":grant(RAM[:destinations])}
    policy = jr.Policy(mode="fixed",keep=tuple(("cart",r.band.id) for r in requests))
    return Wave(workload("head",requests,prices,bindings),tuple(requests),grants,tuple(carry),
                policy,frozenset(r.id for r in requests[1:]),setup)


def bypass(layer,down,name,pin):
    graph, prices, reqs, _, _, info = layer
    batch = next(batch for expert,batch in batches(reqs) if not (pin >> expert & 1))
    split, _, _, _ = describe(batch)
    selected = batch[split:] if down else batch[:split]
    selected = tuple(replace(r,join=ticks(r.join.value+1000)) for r in selected)
    keys = [r.consumers[0] for r in selected]
    # Project only the already-admitted batch. Its predecessor (including
    # activation for down) is acknowledged before the wave opens.
    by_id = {e.id:e for e in graph.events}
    events = [by_id["entry"],by_id["route"],replace(by_id[keys[0]],prerequisites=("route",)),
              *(by_id[k] for k in keys[1:]),replace(by_id["done"],prerequisites=(keys[-1],))]
    model = ModelWorkload(Graph(tuple(events),complete=True),{k:prices[k] for k in keys},
                          name,{k:info[k] for k in keys})
    grants = {"cart":grant([(0x12000200,0x12010200)]),"rdram":grant(RAM[:1])}
    return Wave(model,selected,grants,(),jr.Policy(mode="fixed"),
                frozenset(r.id for r in selected[1:]),{r.id:ticks(6000) for r in selected})


def compile_wave(name,wave):
    selected, incumbent, audit = plan(wave,jr.Budget(seconds_per_candidate=0.08),refine=len(wave.requests)<64)
    rows = emit(wave,selected)
    print(name,len(rows),incumbent.result.makespan,selected.result.makespan,
          "PI slots",audit["landing_solver"],"retiming",audit["solver"],rows[:9],flush=True)
    replay = ModelWorkload(selected.graph,selected.event_prices,selected.decision,
                           {**selected.bindings,**wave.model.bindings}).replay(witness=selected.witness)
    assert replay["makespan_ticks"]==selected.result.makespan
    return array(name,rows)


def main(timed,out):
    result, = json.loads((timed/"fixed-slots/DOWN-ACTIVE-SCORE.json").read_text())["captures"].values()
    phase = result["result"]["phases"][2]
    layers = descriptors(timed)
    pins = phase["resident_expert"]["pin"]
    arms = {"jg_head_one":head(phase,1),"jg_head_two":head(phase,2),
            "jg_gate":bypass(layers[1],False,"gate",pins[1]),
            "jg_down_q4":bypass(layers[1],True,"q4",pins[1]),
            "jg_down_half":bypass(layers[10],True,"half",pins[10])}
    source = "\n".join(compile_wave(name,wave) for name,wave in arms.items())
    if out.exists():
        if out.read_text()!=source:
            raise ValueError("emitted stream differs from supplied artifact")
    else:
        out.write_text(source)


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
