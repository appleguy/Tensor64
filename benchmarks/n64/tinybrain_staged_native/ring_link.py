"""Bind the identical active warm Q and head through existing horizon and guest."""
import json, sys
from dataclasses import replace
from pathlib import Path
import horizon_v6 as hv
from ring_v6 import put,j,v


def compile_link(timed,lane,serial,rolling):
    nm=hv.pv.link(serial)
    peer=hv.pv.link(rolling)
    if nm!=peer:
        raise ValueError("unmatched links")
    print("aa_read lengths",*[d["aa_read"][1]-d["aa_read"][0] for d in (nm,peer)])
    if nm["jp_landing_arena"][0]!=nm["hp_second"][0]:
        raise ValueError("expected linked zero offset")
    stages=hv.attention_stages(timed,lane,nm,offsets=(0,))
    result=hv.select_horizon(stages)
    w,p,d=result.waves[0]
    assert result.audit["rows"][result.audit["index"]]["issues"][0]
    head=v.head(hv.observed(timed),2)
    head=replace(head,grants={**head.grants,"rdram":w.grants["rdram"]})
    hp=j.plan(head,refine=False)[0]
    data=dict(schema="tick-precision-v1",model="V6",revision=hv.pv.REVISION,image=v.PACKED_HASH,
              q4=hv.pv.Q4,q8=hv.pv.BLOB,status="link_candidate",candidate="hp+0x0",
              homes=dict(jp_landing_arena=nm["jp_landing_arena"],hp_second=nm["hp_second"]),
              actions=j.emit(head,hp),q_actions=j.emit(w,p))
    assert d["actions"]==data["q_actions"]
    put(lane/"ring_linked.json",json.dumps(data))
    print(result.audit["status"],len(data["actions"]),len(data["q_actions"]),data["homes"],w.grants["rdram"].windows)

if __name__=="__main__":
    compile_link(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
