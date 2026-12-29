"""Prompt-independent equal-layout selectors from the shared carry solver."""
import json
from pathlib import Path
import re
import sys
import carry_v8 as cv
from dataclasses import replace
from fill_v8 import ranked, partition, verify
from codesign.tick_e2e import joint_guest as jg


def prompt_workload(name, *, input_ids=None, cap=None):
    """No expected outputs, replay masks or decision count in the workload."""
    if name=="b10":
        from joint_prompt_v8 import B10, TAGS
        tokens,limit,tags=B10.prompt,B10.cap,tuple(TAGS[a][0] for a in ("fixed","early"))
    elif name=="b18":
        match=re.search(r"static const int prompt\[\]=\{([^}]+)\};",(cv.HERE/"native.c").read_text())
        tokens=tuple(map(int,match[1].strip().rstrip(",").split(",")))
        limit,tags=3,("TBJE","TBJF")
    else:
        raise ValueError("unknown reader workload")
    ids=tuple(tokens if input_ids is None else input_ids)
    n=limit if cap is None else cap
    if not 0<len(ids)<=32 or any(type(i)!=int or i<0 for i in ids) or type(n)!=int or not 1<=n<=limit:
        raise ValueError("prompt or cap outside reader capacity")
    return dict(name=name,input_ids=list(ids),cap=n,phases=1+n,clock_entries=2+n,
                marks=3+n,tags=list(tags),stop_ids=[1,7])


def selector(order):
    source=cv.policy(order)
    m=re.search(r"    static const uint16_t order\[\]=(\{[0-9,]+\});\n",source)
    if not m:
        raise ValueError("unexpected carry selector")
    common=source.replace(m[0],"").replace("order[","jp_order[").replace("sizeof order","sizeof jp_order").replace("*order","*jp_order")
    declaration=('#ifdef __APPLE__\n#define JP_SECTION "__DATA,__jp_order"\n#else\n'
                 '#define JP_SECTION ".data.jp_order"\n#endif\n'
                 'static const volatile uint16_t jp_order['+str(len(order))+'] '
                 '__attribute__((used,section(JP_SECTION)))='+m[1]+';\n#undef JP_SECTION\n')
    return common.replace("static inline void jc_choose(",declaration+"static inline void jc_choose(")


def compile_pair(timed,out):
    cv.save(out/"prompt_workload.json",json.dumps(prompt_workload("b10"),indent=2)+"\n")
    bands,sizes=cv.catalog()
    slots,starts=cv.load(cv.HERE/"placement.json")
    service=dict(cv.services(timed))
    witness=json.loads((out/"prompt_homes_witness.json").read_text())
    packet=tuple(witness["landings"][0])
    assert witness["stream"]=="jg_head_two"
    fixed,primary=[],[]
    for l,size in sizes.items():
        w,x=cv.template(l,bands,slots[starts[l]:starts[l+1]],service[size])
        w=replace(w,grants={**w.grants,"rdram":cv.grant([packet])})
        control=replace(x,protected=frozenset(range(len(x.owners))),fill_eligible=w.eligible)
        kept,_,inc=jg.plan(w,exchange=control,refine=False)
        fixed.append(ranked(inc))
        assert inc["chosen"]==-1 and not fixed[-1]
        assert not any(op in ("KEEP","EVICT") for _,op,_,_ in jg.emit(inc["selected_wave"],kept))
        chosen,_,audit=jg.plan(w,exchange=x,refine=False)
        rows=jg.emit(audit["selected_wave"],chosen)
        primary.append(ranked(audit))
        assert bool(primary[-1])==any(op=="KEEP" for _,op,_,_ in rows)
        for rank in primary[-1]:
            locked=replace(x,locked_slot=rank,fill_eligible=w.eligible)
            plan,serial,receipt=jg.plan(w,exchange=locked,refine=False)
            bound=receipt["selected_wave"]
            assert receipt["chosen"]==rank and plan.next_carry==serial.next_carry
            assert all(r.address==packet[0] and r.address+r.size<=packet[1]
                       for r in plan.reservations if r.space=="rdram")
            verify(bound,plan,w.eligible)
            for name,part in partition(bound,plan,*slots[starts[l]+rank]).items():
                assert jg.array(name,part) in (cv.HERE/"fill_early.inc").read_text()
    for arm,order in (("fixed",fixed),("primary",primary)):
        prior="fixed" if arm=="fixed" else "policy"
        assert cv.policy(order)==(cv.HERE/f"carry_{prior}.inc").read_text()
        cv.save(out/f"prompt_{arm}.inc",selector(order))
        print(arm,order,flush=True)


if __name__=="__main__":
    compile_pair(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
