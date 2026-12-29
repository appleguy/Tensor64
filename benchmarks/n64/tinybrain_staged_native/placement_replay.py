"""Evaluate frozen address choices on observed demand through physical STOP."""
from collections import Counter
from pathlib import Path
import json
import sys

from codesign.tick_e2e.event_ir import Graph, Event
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.workload import ModelWorkload
from codesign.tick_e2e.joint_placement import objects, verify_lifetimes, bind_prefix
from placement_v8 import PACKED_HASH, catalog, compile_layouts, capture, calibrate, values


def rank(fan, quota):
    return sorted((e for e in fan if fan[e]),key=lambda e:(-fan[e],e))[:quota]


def mask(experts):
    return sum(1<<e for e in experts)


def fanouts(result, host):
    pre = result["phases"][1]["resident_expert"]
    layers = range(len(pre["used"]))
    if host is None:
        fan = [Counter(dict(enumerate(w["fanout"]))) for w in result["waves"] if w["phase"]==1]
    else:
        fan = [Counter(e for r in host if r["layer"]==l for e in r["experts"]) for l in layers]
    for l in layers:
        assert mask(rank(fan[l],len(fan[l])))==pre["used"][l]
        assert mask(rank(fan[l],pre["pin"][l].bit_count()))==pre["pin"][l]
    return fan


def replay(case, result, fan, bands, prices, solution):
    pools,q,addr,_ = solution
    # The only initial decisions use the current layer's fanout and immutable
    # quota. Later waves read the acknowledged map without updating it.
    published = {}
    holds, bindings, events, costs = {}, {}, [], {}
    rows = []
    def event(key,op,bind,elapsed=0):
        deps = (events[-1].id,) if events else ()
        events.append(Event(key,op,deps,("cpu",) if elapsed else (),case,key if elapsed else None))
        if elapsed:
            costs[key] = Quantity(elapsed,"cp0_tick","aggregate_proration","measured wall + exposed SD delta")
        bindings[key] = bind

    ids = result["ids"]
    assert result["physical"] and ids["stop"] and ids["t"+str(ids["steps"])]==7
    phase = result["phases"]
    assert len(phase)==ids["steps"]+2
    assert ids["total"]==ids["setup"]+ids["finish"]+sum(p["ticks"] for p in phase)
    event("entry","setup_and_init",{},ids["setup"]+phase[0]["ticks"])
    for i,p in enumerate(phase[1:],1):
        x = p["resident_expert"]
        hits = misses = fills = pi = valid = bytes_hit = exposure = actual = 0
        wave = []
        for l,(pool,n,used,pin) in enumerate(zip(pools,q,x["used"],x["pin"],strict=True)):
            if i==1:
                winners = rank(fan[l],n)
                if len(winners)!=n:
                    raise ValueError("missing prefill identity")
                groups = {f"{pool.name}s{j}":tuple(r.band for r in bands[l,e])
                          for j,e in enumerate(winners)}
                policy,subleases = bind_prefix((pool,),(n,),addr,groups)
                assert len(policy.keep)==len(subleases)==28*n
                published[l] = winners
                for j,e in enumerate(winners):
                    key = f"{pool.name}s{j}"
                    assert sum(r.band.sd_bytes for r in bands[l,e])==pool.size
                    holds[key] = (f"w1.l{l}","handback")
            keep = mask(published[l])
            count = used.bit_count()
            if i>1:
                assert count==4
            hit = (used & keep) if i>1 else 0
            hits += hit.bit_count()
            misses += count-hit.bit_count()
            fills += n if i==1 else 0
            pi += count*pool.size
            bytes_hit += hit.bit_count()*pool.size
            for e in range(used.bit_length()):
                if used>>e&1:
                    valid += sum(r.band.valid_bytes for r in bands[l,e])
            exposure += hit.bit_count()*values(pool.size,prices)
            if i>1:
                actual += (used & pin).bit_count()*values(pool.size,prices)
            b = dict(layer=l,used=used,retained=keep,hits=hit)
            event(f"w{i}.l{l}","admitted.fill_use_ack" if i==1 else "admitted.use",b)
            wave.append(b)
        assert pi==x["fill_bytes"]+x["bypass_bytes"]+x["hit_bytes"]
        sd = pi-bytes_hit
        delta = actual-exposure
        row = dict(phase=i,hits=hits,misses=misses,fills=fills,expert_sd=sd,expert_pi=pi,
                   expert_valid=valid,sd_calls=misses*28,pi_calls=(hits+misses)*28,
                   all_sd=p["sd_bytes"]+x["hit_bytes"]-bytes_hit,all_pi=p["pi_bytes"],
                   estimated_ticks=p["ticks"]+delta,sd_exposure_delta=delta,waves=wave)
        rows.append(row)
        event(f"w{i}.paid","charged_phase",{"phase":i},p["ticks"]+delta)
    event("handback","release_after_stop",{},ids["finish"])
    model = ModelWorkload(Graph(tuple(events),complete=True),costs,case,bindings)
    end = verify_lifetimes(model,objects(pools,q),addr,holds)
    assert model.replay()["makespan_ticks"]==end
    totals = {k:sum(r[k] for r in rows) for k in rows[0] if k not in ("phase","waves")}
    totals["all_sd"] += phase[0]["sd_bytes"]
    totals["all_pi"] += phase[0]["pi_bytes"]
    totals["estimated_ticks"] = end
    assert end==ids["total"]+totals["sd_exposure_delta"]
    return dict(phases=rows,prefill_order=published,totals=totals,
                measured_anchor=ids,decode_expert_sd=sum(r["expert_sd"] for r in rows[1:]))


def main(timed,host,out):
    b18 = capture(timed/"fixed-slots/JOINT-GUEST-SCORE.json")
    prices = calibrate(b18)
    bands,sizes = catalog()
    plans = compile_layouts(sizes,prices,out)
    report = dict(calibration=prices,search={name:v[3] for name,v in plans.items()
                                             if name!="placement"})
    b10 = capture(timed/"staged-resident-b10/b10-frequency/SIM-SCORE.json")
    archive = json.loads(host.read_text())
    assert archive["packed_zhash"]==PACKED_HASH
    pre = archive["cases"]["b10"]["phases"][1]["routes"]
    for name,receipt,prior in (("b18",b18,None),("b10",b10,pre)):
        fan = fanouts(receipt,prior)
        report[name] = {}
        for variant,solution in plans.items():
            r = replay(name,receipt,fan,bands,prices,solution)
            report[name][variant] = r
            print(name,variant,r["decode_expert_sd"],r["totals"])
    target = out/"placement_replay.json"
    if target.is_symlink():
        raise ValueError("choose fresh output")
    target.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main(*(Path(s) for s in sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
