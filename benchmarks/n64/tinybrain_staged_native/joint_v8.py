"""Bind the measured V8 controls to the common ordered wave interface."""
from dataclasses import replace
import json
from pathlib import Path
import sys

from codesign.tick_e2e import joint_residency as jr
from codesign.tick_e2e.workload import ModelWorkload
from codesign.tick_e2e.event_ir import Graph, Event
from codesign.tick_e2e.inventory import Quantity
import description_v8 as desc
from codesign.tick_e2e import model_description as md
from head_pi_template import PACKED_LBA
from head_pi_v8 import calibrate
from planned_resident_build import PACKED_HASH
from down_template import descriptors, batches
from codesign.tick_e2e.joint_guest import Wave, plan, emit, array

# TBJG linked geometry supplied by lowering. Conditional on live admission.
RAM = ((0x802fe080,0x8030e080),(0x8007f940,0x8008f940))


def grant(windows):
    return jr.Grant(tuple(windows), align=64, guard_before=0, guard_after=0)


def ticks(n):
    return Quantity(round(n),"cp0_tick","aggregate_proration","b18 observed brackets")


def ordered_graph(name,requests):
    events = [Event("entry","entry",(),(),name), Event("route","admitted",("entry",),(),name)]
    last = "route"
    for request in requests:
        for use in request.consumers:
            events.append(Event(use,"project_and_fold",(last,),("rsp",),name,use))
            last = use
    events.append(Event("done","done",(last,),(),name))
    return Graph(tuple(events),complete=True)


def workload(name,requests,prices,bindings):
    return ModelWorkload(ordered_graph(name,requests),prices,name,bindings)


def bind_model(doc, name, graph, packets, source, prices, bindings):
    services = {r.id:(r.sd,r.pi,r.join) for r in source}
    return md.bind(doc,name,graph,packets,prices=prices,services=services,bindings=bindings)


def bind_resident(doc, name, requests, prices, bindings):
    graph = ordered_graph(name,requests)
    offset = 0
    packets = []
    for r in requests:
        packets.append(md.Packet(r.id,r.band,offset,r.consumers,r.known_after))
        offset += r.band.pi_bytes
    return bind_model(doc,name,graph,packets,requests,prices,bindings)


def head(phase, destinations, *, description=None, aperture=None):
    doc = desc.default() if description is None else description
    packets = desc.head_packets(doc)
    start = packets[0].cart if aperture is None else aperture[0]
    cursor = start
    requests, carry, setup, prices, bindings = [], [], {}, {}, {}
    for i,(p,cost) in enumerate(zip(packets,calibrate(phase,packets))):
        key = f"head{i}"
        b = jr.Band(key,doc["image"],0,0,"head",p.row,p.sector*doc["sector_bytes"],
                    doc["image_lba"]+p.sector,p.padded//doc["sector_bytes"],p.padded,p.valid)
        home = p.cart if aperture is None else cursor
        carry.append(jr.Resident("cart",b,home,"prefill."+key,"prefill.complete"))
        cursor = home + p.padded
        use = key+".use"
        requests.append(jr.Request(key,b,"route",(use,),ticks(1),cost["transfer"],
                                   ticks(sum(cost[k].value for k in ("join","restore","publish")))))
        setup[key] = ticks(cost["cache"].value+cost["arm"].value)
        prices[use] = cost["consume"]
        bindings[use] = {"first":p.row,"rows":p.rows,"ordered_reduce":(i+1)%8==0 or i+1==len(packets)}
    if aperture is not None and cursor != aperture[1]:
        raise ValueError("head extent differs from admitted backing")
    grants = {"cart":grant([(start,cursor)]),
              "rdram":grant(RAM[:destinations])}
    policy = jr.Policy(mode="fixed",keep=tuple(("cart",r.band.id) for r in requests))
    model,requests = bind_resident(doc,"head",requests,prices,bindings)
    return Wave(model,requests,grants,tuple(carry),
                policy,frozenset(r.id for r in requests[1:]),setup)


def bypass(layer,down,name,pin,*,description=None):
    doc = desc.default() if description is None else description
    batch = next(batch for expert,batch in batches(layer[2]) if not (pin >> expert & 1))
    return _expert_wave(doc,layer,batch,down,name,grant([(0x12000200,0x12010200)]),grant(RAM[:1]))


def retained(layer,expert,down,name,*,description,slot,cart,ram,carry=()):
    """One admitted subwave. Caller checks layer ownership and both halves before publication."""
    batch = next((b for e,b in batches(layer[2]) if e==expert),None)
    if not batch:
        raise ValueError("expert outside observed batch")
    base,size = slot
    if description["expert_layers"][batch[0].band.layer]["payload_bytes"]!=size:
        raise ValueError("slot size differs from admitted layout")
    wave = _expert_wave(description,layer,batch,down,name,cart,ram)
    return md.retained_payload(replace(wave,eligible=frozenset(),carry=carry),base,size)


def _expert_wave(doc,layer,batch,down,name,cart,ram):
    graph,prices,_,_,_,info = layer
    packets = desc.expert_packets(doc,batch)
    split = next(i for i,p in enumerate(packets) if p.band.role=="down")
    packets = packets[split:] if down else packets[:split]
    selected = batch[split:] if down else batch[:split]
    selected = tuple(replace(r,join=ticks(r.join.value+1000)) for r in selected)
    keys = [r.consumers[0] for r in selected]
    # Project only the already-admitted batch. Its predecessor (including
    # activation for down) is acknowledged before the wave opens.
    by_id = {e.id:e for e in graph.events}
    events = [by_id["entry"],by_id["route"],replace(by_id[keys[0]],prerequisites=("route",)),
              *(by_id[k] for k in keys[1:]),replace(by_id["done"],prerequisites=(keys[-1],))]
    model,selected = bind_model(doc,name,Graph(tuple(events),complete=True),packets,selected,
                                {k:prices[k] for k in keys},{k:info[k] for k in keys})
    grants = {"cart":cart,"rdram":ram}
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


def main(timed,out,description=None):
    doc = desc.default() if description is None else desc.load_description(description)
    result, = json.loads((timed/"fixed-slots/DOWN-ACTIVE-SCORE.json").read_text())["captures"].values()
    phase = result["result"]["phases"][2]
    layers = descriptors(timed)
    pins = phase["resident_expert"]["pin"]
    arms = {"jg_head_one":head(phase,1,description=doc),"jg_head_two":head(phase,2,description=doc),
            "jg_gate":bypass(layers[1],False,"gate",pins[1],description=doc),
            "jg_down_q4":bypass(layers[1],True,"q4",pins[1],description=doc),
            "jg_down_half":bypass(layers[10],True,"half",pins[10],description=doc)}
    source = "\n".join(compile_wave(name,wave) for name,wave in arms.items())
    if out.exists():
        if out.read_text()!=source:
            raise ValueError("emitted stream differs from supplied artifact")
    else:
        out.write_text(source)


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
