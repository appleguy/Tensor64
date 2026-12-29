"""Linked V8 state alternatives and phase-live stack views for joint_homes."""
from dataclasses import asdict,dataclass,replace
from pathlib import Path
from itertools import permutations
import sys
import homes_v8 as h
from codesign.tick_e2e import joint_homes as j
from joint_prompt_v8 import B10

@dataclass(frozen=True)
class Dispatch:
    phases:int
    stacks:tuple
    hot:tuple
    saved:tuple
    shift:int=40
    stride:int=40
    spills:tuple=()

B10_LINK=Dispatch(1+B10.cap,(0x807ff968,0x807ff988,0x807ff6f0),(148,42),(80,40),
                  spills=((36,40),(120,4),(128,4)))
FILL=Dispatch(4,(0x807ff9b0,0x807ff9d0,0x807ff738),(148,42),(80,40))
CARRY=Dispatch(4,(0x807ff9d8,0x807ff9d8,0x807ff740),(60,42),(72,40))
NAMES=("jv_counts","jv")

def geometry(syms,d,orders):
    lo=min(syms[k][0] for k in NAMES)
    end=max(sum(syms[k]) for k in NAMES)
    if (syms["jv_counts"][1]!=(1+d.phases)*d.stride or
            sum(syms[k][1] for k in NAMES)!=end-lo):
        raise ValueError("unexpected linked state bank")
    layouts=[]
    for order in orders:
        if sorted(order)!=sorted(NAMES):
            raise ValueError("incomplete state layout")
        cursor=lo
        row={}
        for key in order:
            if cursor%8:
                raise ValueError("state alignment")
            row[key]=cursor
            cursor+=syms[key][1]
        layouts.append(row)
    if not layouts:
        raise ValueError("no state alternatives")
    return (lo,end),layouts

def active(d):
    base=min(d.stacks)-d.shift
    end=max(d.stacks)+max(sum(span) for span in (d.saved,*d.spills))
    stack=h.fixed("dispatch_stack",base,end-base)
    views=[j.View("hot","jv",*d.hot)]
    pairs=[]
    secondary=[]
    for phase in range(1,d.phases+1):
        record=f"counter{phase}"
        views.append(j.View(record,"jv_counts",phase*d.stride,d.stride))
        for path,sp in zip(("gate_read","gate_release","down"),d.stacks,strict=True):
            start=sp-base-(d.shift if phase>1 else 0)
            for i,(offset,size) in enumerate((d.saved,*d.spills)):
                name=f"{path}.{phase}.{i}"
                views.append(j.View(name,stack.name,start+offset,size))
                for field in ("hot",record):
                    (secondary if i else pairs).append(("d",field,name,False))
    return stack,views,pairs,secondary

def risks(homes,addresses,views,pairs):
    return [(e["left"],e["right"],e["lines"]) for e in
            j.conflicts(homes,addresses,pairs,16,512,views) if e["lines"]]

def solve(timed,text,d=B10_LINK,orders=None):
    if orders is None:
        orders=tuple(permutations(NAMES))
    old=h.CODE,h.DATA,h.select,h.OLD
    try:
        h.CODE=tuple(k for k in h.CODE if k!="jg_run.constprop.0")+("jc_transition","jc_ack")
        h.DATA+=("jv_counts",)+(("jp_order","prompt") if d==B10_LINK else ())
        syms=h.linked(text)
        h.OLD=syms["__boot_consoletype"][0]
        bank,layouts=geometry(syms,d,orders)
        stack,views,edges,secondary=active(d)
        def bind(wave,homes,programs,*,pairs,**kw):
            homes=[replace(x,choices=tuple(row[x.name] for row in layouts),align=8)
                   if x.name in NAMES else x for x in homes]+[stack]
            retained=[p for p in pairs if p[1] in syms and p[2] in syms]
            result,plan=j.select(wave,homes,programs,pairs=retained+edges,
                                 views=views,layouts=layouts,**kw)
            fixed={x["id"]:x["address"] for x in result["homes"]}
            # Only the register-save sites are common across paths.
            # Preserve conditional spill intersections as a separate diagnostic.
            result["dispatch"]=asdict(d)
            result["views"]=[asdict(v) for v in views]
            result["analysis"]=[dict(layout=row,
                saved=risks(homes,{**fixed,**row},views,edges),
                spills=risks(homes,{**fixed,**row},views,secondary)) for row in layouts]
            return result,plan
        h.select=bind
        doc,w=h.compile_plan(timed,syms)
        doc.update(bank=[syms[k][0] for k in ("jh_timeout_bank","jh_timeout_end")],
                   state_bank=bank,state=[r for r in w["homes"] if r["id"] in NAMES])
        assert not w["bounded"] and doc["homes"][0]["address"]==doc["bank"][0]
        return doc,w
    finally:
        h.CODE,h.DATA,h.select,h.OLD=old

if __name__=="__main__":
    timed,out=map(Path,sys.argv[1:])
    doc,w=solve(timed,sys.stdin.read())
    print(doc["state"],w["analysis"])
    h.save(out,"state_homes",doc)
    h.save(out,"state_witness",w)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
