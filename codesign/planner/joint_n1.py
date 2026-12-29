"""Compile an observed visit (--layer DIR [DESCRIPTION]) or run the legacy fragment diagnostic."""
import json
from pathlib import Path
import sys
import flow
import shape
import n1_tick_workload
from codesign.tick_e2e import joint_residency as jr
from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.workload import ModelWorkload
from codesign.tick_e2e.joint_guest import Wave, emit, plan


def probe(out):
    source = n1_tick_workload.adapt(flow.Flow(shape.Shape(),[shape.routes()[0][0]["visits"]],set(),68),
                                    identity="N1 one observed route")
    baseline = source.replay()
    print(len(source.graph.events),baseline["makespan_ticks"],baseline["attribution"]["pi_transfer"])
    identity = "fragment_diagnostic"
    events = [Event("entry","entry",(),(),identity),Event("route","admitted",("entry",),(),identity)]
    requests, carry, setup, prices, bindings = [], [], {}, {}, {}
    last = "route"
    ack = Quantity(1,"cp0_tick","model","diagnostic join")
    by_id = {e.id:e for e in source.graph.events}
    for i in range(5):
        key = f"b{i}"
        meta = source.bindings[key]
        offset, = meta["backing_fragments"]
        length = by_id[key].size.value
        start, skip = divmod(offset,512)
        # Sector envelope in a diagnostic catalog. Preserve the actual sub-sector offset.
        b = jr.Band(key,source.identity,0,0,meta["object"],i,start*512,start,
                    (skip+length+511)//512,length,length,skip)
        carry.append(jr.Resident("cart",b,0x100000+i*65536,"lease."+key,"diagnostic.ready"))
        use = key+".sink"
        events.append(Event(use,"consume_fragment",(last,),("cpu",),identity,use))
        last = use
        bindings[use] = meta
        prices[use] = Quantity(1024,"cp0_tick","model","diagnostic sink only")
        setup[key] = source.event_prices[f"g{i}"]
        requests.append(jr.Request(key,b,"route",(use,),ack,source.event_prices[key],ack))
    events.append(Event("done","done",(last,),(),identity))
    model = ModelWorkload(Graph(tuple(events),complete=True),prices,identity,bindings)
    grants = {"cart":jr.Grant(((0x100000,0x150000),),guard_before=0,guard_after=0),
              "rdram":jr.Grant(((0x80000000,0x80010000),(0x80010000,0x80020000)),
                               guard_before=0,guard_after=0)}
    w = Wave(model,tuple(requests),grants,tuple(carry),
             jr.Policy(mode="fixed",keep=tuple(("cart",r.band.id) for r in requests)),
             frozenset(setup),setup)
    p,s,audit = plan(w,jr.Budget(seconds_per_candidate=0.04))
    rows = emit(w,p)
    assert p.traffic==s.traffic and p.traffic.pi_bytes==sum(by_id[k].size.value for k in setup)
    assert rows[2][:2]==(1,"PI_ISSUE") and p.result.makespan<s.result.makespan
    replay = ModelWorkload(p.graph,p.event_prices,identity,{**p.bindings,**bindings}).replay(
        witness=p.witness,resource_attribution=True)
    if out.is_symlink():
        raise ValueError("choose a fresh output file")
    out.write_text(json.dumps(dict(replay=replay,plan=p.to_dict(),actions=rows)))
    print(audit,p.traffic)


if __name__=="__main__":
    if sys.argv[1:2]==["--layer"]:
        if len(sys.argv) not in (3,4):
            raise SystemExit("--layer DIR [DESCRIPTION]")
        from model_n1 import generate
        generate(Path(sys.argv[2]),*sys.argv[3:])
    else:
        probe(Path(sys.argv[1]))

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
