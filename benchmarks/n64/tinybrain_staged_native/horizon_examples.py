"""Known warm Q then K, plus current resident expert templates. No subsequent routes."""
from dataclasses import asdict, replace
import json,sys
from pathlib import Path
import horizon_v6 as hv
import precision_v6 as pv
from codesign.tick_e2e import joint_precision as jp, joint_homes as h
from codesign.tick_e2e.joint_horizon import Stage,Hold,select_horizon
from codesign.tick_e2e.joint_guest import array


def record(result):
    s=result.state
    return dict(audit=result.audit,pending=[asdict(v) for v in s.pending],
                cache_lines=len(s.tags),rows=dict(s.rows),
                waves=[dict(name=w.model.identity,ticks=p.result.makespan,
                            traffic=asdict(p.traffic),actions=d["actions"],
                            service=[(r.pi.value,r.join.value,sum(w.model.event_prices[c].value
                                                                  for c in r.consumers)) for r in w.requests])
                       for w,p,d in result.waves])


def attention(timed,lane,nm,*,offsets=(0,704,1792),dirty=0):
    stages=hv.attention_stages(timed,lane,nm,offsets=offsets,dirty=dirty)
    result=select_horizon(stages)
    local=select_horizon(stages[:1])
    later=select_horizon(stages[1:],prefix=local.state)
    assert later.state.layout==local.state.layout
    index=result.audit["index"]
    print("Q-K",result.audit["status"],index,result.audit["rows"][index])
    print("local",local.state.layout,"then K",dict(later.state.metrics))
    for row in result.audit["rows"]:
        print(row["label"],row["issues"],row["delta"])
    return result,dict(local=record(local),continued=record(later),joint=record(result))


expert_trace=hv.expert_trace


def expert(timed,lane,nm,result):
    cfg=json.loads((lane/"precision_config.json").read_text())
    ram=hv.v.grant(result.state.layout)
    doc={}
    for i,e,gu,down in hv.samples(timed,lane,ram):
        stages=[]
        for w in (gu,down):
            pr=h.Program("linked",(),(),((),)*len(w.requests))
            spec=jp.Precision(jp.Geometry(**cfg["geometry"]),ram.windows,(("linked",ram.windows),),
                              expert_trace,cfg["prices"],cfg["seconds"],((0,0),(0,0)))
            stages.append(Stage(w,(),(pr,),spec))
        # The activation fence separates these closures. No action crosses it.
        selected=select_horizon(stages)
        rows=selected.audit["rows"]
        for stage,(w,p,d) in zip(stages,selected.waves):
            op="gate" if stage.wave is gu else ("down_q4" if i==4 else "down_half")
            name=f"jg_{op}_resident_early"
            assert array(name,d["actions"]) in (lane/"horizon_expert.inc").read_text()
            assert all(r.band.sd_bytes==r.band.pi_bytes for r in w.requests)
            print(i,e,name,sum(min(r.pi.value,w.model.event_prices[prev.consumers[0]].value)
                          for prev,r in zip(w.requests,w.requests[1:])),p.traffic.pi_bytes)
        print("resident",i,e,[r["wall"] for r in rows])
        doc[f"{i}.{e}"]=record(selected)
    return doc


def main(timed,link,lane,out,mode=Path("default")):
    nm=pv.link(link)
    if str(mode)=="dirty":
        result,evidence=attention(timed,lane,nm,dirty=20)
        local=evidence["continued"]
        assert local["audit"]["rows"][local["audit"]["index"]]["label"]=="hp+0x2c0"
        def charge(r):
            s=r["audit"]
            row=s["rows"][s["index"]]
            return sum(price*(row["wall"] if k=="wall" else row["metrics"].get(k,0))
                       for k,price in s["prices"].items())
        gain=charge(local)-charge(evidence["joint"])
        assert gain==68
        print("dirty-end weighted horizon improvement",gain)
        hv.put(out/"horizon_dirty.json",json.dumps(evidence,indent=2))
        return
    fixed=str(mode) in ("linked","final")
    result,evidence=attention(timed,lane,nm,offsets=(0,) if fixed else (0,704,1792))
    doc=dict(attention=evidence,experts=expert(timed,lane,nm,result))
    if fixed:
        plan=json.loads((out/"horizon_early.json").read_text())
        assert plan["homes"]["hp_second"]==list(result.state.layout[1])
        assert plan["q_actions"]==[list(a) for a in result.waves[0][2]["actions"]]
    if str(mode)=="final":
        doc["link"]={k:nm[k] for k in ("buffer","hp_second","jp_landing_arena","raw","projection_input",
                                      "tile","tb_pk_project","reduce","landed_mark")}
        hv.put(out/"horizon_final.json",json.dumps(doc,indent=2))
    else:
        hv.put(out/"horizon_mixed.json",json.dumps(doc,indent=2))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
