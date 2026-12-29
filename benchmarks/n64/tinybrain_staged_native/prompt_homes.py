"""Bind a single linked image to the standard Tick home solver on stdin."""
from pathlib import Path
import runpy,sys
import homes_v8 as h
from prompt_v8 import prompt_workload

from codesign.tick_e2e.joint_homes import conflicts

h.DATA+=("jp_order","prompt","jv_counts")
out=Path(sys.argv[2])
if any((out/f"carry_homes{s}.json").exists() for s in ("","_witness")):
    raise ValueError("use fresh output")
solved=runpy.run_path(str(Path(h.__file__).with_name("carry_homes.py")))
symbols=solved["syms"]
assert symbols["jp_order"][1]==24
assert symbols["prompt"][1]==4*len(prompt_workload("b10")["input_ids"])
# Fixed linked homes only. FPGA reconstructed jv_step saves and hot accesses.
# Split views only for the same solver's indexed-line test, never as grants.
base,size=symbols["jv_counts"]
assert size==40*prompt_workload("b10")["clock_entries"]
jv,length=symbols["jv"]
assert length==192
risks=[]
for phase in range(1,size//40):
    for path,sp in (("gate_read",0x807ff968),("gate_release",0x807ff988),("down",0x807ff6f0)):
        if phase>1:
            sp-=40
        saves=[h.fixed(str(i),sp+i,8) for i in range(80,113,8)]
        fields=[h.fixed("jv",jv+148,42)]
        for index,name in enumerate("sd early ready pi overlap join use release slot0 slot1".split()):
            fields.append(h.fixed(name,base+40*phase+4*index,4))
        views=saves+fields
        edges=[("d",x.name,y.name,False) for x in fields for y in saves]
        matches=conflicts(views,{v.name:v.existing for v in views},edges,16,512)
        aliases=sorted({e["left"] for e in matches if e["lines"]})
        if aliases:
            risks.append(dict(phase=phase,path=path,sp=hex(sp),possible=aliases))
print(risks)
h.save(out,"prompt_conflicts",dict(jv=hex(jv),counts=hex(base),risks=risks))
for suffix in (".json","_witness.json"):
    source=out/("carry_homes"+suffix)
    target=out/("prompt_homes"+suffix)
    if target.is_symlink():
        raise ValueError("use a fresh directory")
    source.rename(target)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
