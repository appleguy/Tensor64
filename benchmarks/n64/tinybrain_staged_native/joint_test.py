"""Small host tests for the shared admission and guest action boundary."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from codesign.event_sim import v8_resident_wave as v8
from codesign.tick_e2e import joint_residency as jr
from codesign.tick_e2e.workload import ModelWorkload
from codesign.tick_e2e.joint_guest import Wave, emit, array, plan
from joint_v8 import grant, ticks, workload

GRANTS = {"cart":grant([(0x1000,0x1200)]),"rdram":grant([(0x80001000,0x80001200)])}


def tail(out):
    records = v8.bind_expert_bands({
        5<<20:(1,448,512,128,32,1), (5<<20)|32:(2,224,512,128,16,1)},
        image="diagnostic", sector_lba=lambda sector,count:4096+sector,
        geometry=(v8.ProjectionGeometry(5,"gate",48,128,32),))[0,0]
    waves = []

    def solve(graph,prices,requests,grants,**kw):
        w = Wave(ModelWorkload(graph,prices,kw["decision"],{}),tuple(requests),grants,(),
                 kw["policy"],frozenset([requests[1].id]),{r.id:ticks(1) for r in requests},
                 kw["entry"],kw["boundary"],kw["known"])
        waves.append(w)
        selected,serial,audit = plan(w,jr.Budget(seconds_per_candidate=0.000001))
        print(audit)
        assert selected.result.makespan < serial.result.makespan
        return selected

    p,b = v8.solve_wave(records,{3:(0,)},decision="tail_rows",layer=0,grants=GRANTS,
                        policy=jr.Policy(mode="fixed"),price=lambda *_:ticks(5),planner=solve)
    replay = ModelWorkload(p.graph,p.event_prices,p.decision,b).replay(
        witness=p.witness,resource_attribution=True)
    rows = emit(waves[0],p)
    assert (p.traffic.valid_bytes,p.traffic.pi_bytes)==(672,1024)
    assert [r["binding"]["rows"] for r in replay["timeline"] if r["event_id"].endswith(".use")]==[32,16]
    (out/"joint_tail.json").write_text(json.dumps(dict(replay=replay,plan=p.to_dict(),actions=rows)))
    desc = "static const unsigned jg_tail_desc[2][4] = {\n"
    for rec in records:
        band = rec.band
        desc += f"    {{{band.lba},{band.pi_bytes},{band.valid_bytes},{rec.rows}}},\n"
    return desc+"};\n"+array("jg_tail",rows)


def wave(i,expert,carry):
    key = f"e{expert}"
    band = jr.Band(key,"fixture",0,expert,"gate",0,512*expert,100+expert,1,512,448)
    req = jr.Request(key,band,"route",("use",),ticks(5),ticks(4),ticks(1))
    policy = jr.Policy(observed=((key,2),),max_resident_units=1)
    return Wave(workload(f"w{i}",[req],{"use":ticks(7)},{}),(req,),GRANTS,
                carry,policy,frozenset(),{key:ticks(1)})


def check(out):
    def solve(w):
        p,_,audit = plan(w)
        rows = emit(w,p)
        print(p.decision,rows,audit["solver"])
        return p.next_carry,rows

    c,keep = solve(wave(0,1,()))
    hit_c,hit = solve(wave(1,1,c))
    new_c,repl = solve(wave(1,2,c))
    # Same acknowledged band at a new ordinal, after an unrelated miss.
    other = wave(1,2,c)
    pair = (other.requests[0],replace(wave(1,1,c).requests[0],consumers=("later",)))
    moved = replace(other, requests=pair,setup={r.id:ticks(1) for r in pair},
                    model=workload("move",pair,{"use":ticks(7),"later":ticks(7)},{}),
                    grants={**GRANTS,"cart":grant([(0x1000,0x1200),(0x1400,0x1600)])},
                    policy=jr.Policy(mode="fixed",keep=(("cart","e1"),)))
    actual,moves = solve(moved)
    assert actual[0].band==c[0].band and [r for r in moves if r[1]=="SD_ISSUE"]==[(0,"SD_ISSUE",1,0)]
    (out/"joint_move.inc").write_text(array("jg_move",moves))
    assert hit_c[0].band==c[0].band and new_c[0].band.expert==2
    assert solve(wave(0,1,()))==(c,keep)
    assert hit[0][1]=="PI_ISSUE" and repl[0][1]=="EVICT"
    for invalid in (wave(1,1,(replace(c[0],ready_event=None),)),
                    wave(1,1,(replace(c[0],band=replace(c[0].band,lba=99)),)),
                    replace(wave(0,1,()),grants={**GRANTS,"rdram":grant([(64,256)])})):
        try:
            plan(invalid)
        except (ValueError,jr.SearchIncomplete):
            continue
        raise AssertionError("invalid admission")
    return array("jg_keep",keep)+array("jg_hit",hit)+array("jg_replace",repl)


def controls(timed):
    reference = None
    for arm in ("SERIAL","ACTIVE"):
        doc = json.loads((timed/"fixed-slots"/f"HEAD-PI-{arm}-SCORE.json").read_text())
        receipt, = doc["captures"].values()
        result = receipt["result"]
        ids, phases = result["ids"], result["phases"]
        assert result["physical"] and result["hz"]==46875000
        assert [ids[k] for k in ("prefill","t1","t2","t3","stop","steps")]==[31928,21661,25,7,1,3]
        keys = ("sd_calls","sd_bytes","calls","pi_bytes")
        demand = [([p[k] for k in keys],p.get("resident_expert",{}).get("used"),
                   p.get("resident_expert",{}).get("pin")) for p in phases]
        if reference is not None:
            assert reference==demand
        reference = demand
        assert ids["total"]==ids["setup"]+ids["finish"]+sum(p["ticks"] for p in phases)
        print(arm, "prefill/decodes", [p["ticks"] for p in phases[1:]],"charged",ids["total"],
              ids["total"]/result["hz"])


if __name__=="__main__":
    if len(sys.argv)>2:
        controls(Path(sys.argv[2]))
    out = Path(sys.argv[1])
    if any((out/name).is_symlink() for name in ("joint_cases.inc","joint_tail.json","joint_move.inc")):
        raise ValueError("use a fresh output directory")
    (out/"joint_cases.inc").write_text(tail(out)+check(out))

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
