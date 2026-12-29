"""Linked G3 window geometry on a four-command diagnostic guest wave."""
from pathlib import Path
from dataclasses import replace
import json
import sys

from codesign.tick_e2e.imem_paging import Window
from codesign.tick_e2e import joint_residency as jr
from codesign.tick_e2e.joint_guest import Wave, array
from codesign.tick_e2e.joint_homes import Program, Page, select
from codesign.tick_e2e.joint_programs import choose_program
from joint_v8 import ticks, grant, workload
from homes_v8 import save


def fixture():
    # Synthetic packet traffic. Only the page geometry is the native G3 ABI.
    requests,carry,setup,prices = [],[],{},{}
    for i in range(4):
        key = f"cmd{i}"
        b = jr.Band(key,"diagnostic",0,0,"weights",i,i*512,10+i,1,512,512)
        carry.append(jr.Resident("cart",b,0x10000+i*512,"ack."+key,"resident"))
        prices[key+".use"] = ticks(1024)
        setup[key] = ticks(5)
        requests.append(jr.Request(key,b,"route",(key+".use",),ticks(1),ticks(80),ticks(4)))
    model = workload("g3_probe",requests,prices,{})
    grants = {"cart":grant([(0x10000,0x10800)]),"rdram":grant([(0x80002000,0x80002200)])}
    return Wave(model,tuple(requests),grants,tuple(carry),
                jr.Policy(mode="fixed",keep=tuple(("cart",r.band.id) for r in requests)),
                frozenset(),setup)


def programs(layout):
    resident = layout["resident"]["reserved_bytes"]
    offset = layout["window"]["offset"]
    windows = (Window("resident",0,resident,True),Window("slot",offset,layout["window"]["size"]))
    pages = tuple(Page(name,"paging_blob_"+name,size,"slot",offset)
                  for name,size in (("generic",2392),("cached",2328),("wide",2320)))
    return (Program("generic",windows,pages,(("generic",),)*4),
            Program("specialized",windows,pages,(("cached",),("cached",),("wide",),("cached",))))


def main(layout,out):
    wave = fixture()
    generic,specialized = programs(json.loads(layout.read_text()))
    choice = choose_program("per-call", generic.windows, generic.pages,
                            (((s, None), (g, None)) for s, g in zip(specialized.uses, generic.uses)))
    for stem,options in (("homes_g3",(specialized,)),("homes_g3_generic",(specialized,choice))):
        r,p = select(wave,(),options)
        trace = [x["id"] for x in r["visits"]]
        loads = [x["load"] for x in r["visits"]]
        doc = dict(schema="tick-homes-v1",homes=[],actions=stem,pages=r["pages"],
                   trace=trace,loads=loads)
        assert loads==([True,False,True,True] if len(options)==1 else [True,False,False,False])
        save(out,stem,doc)
        save(out,stem+"_witness",r)
        print(stem,trace,loads,p.result.makespan)
        target = out/(stem+".inc")
        if target.is_symlink():
            raise ValueError("use fresh output")
        target.write_text(array(stem,r["actions"]))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
