"""V8 adapter for linked execution homes. No implicit address grants."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from codesign.tick_e2e.imem_paging import Window
from codesign.tick_e2e.joint_guest import array
import joint_v8
from joint_v8 import head,grant
from codesign.tick_e2e.joint_homes import Home,Page,select,catalog
from codesign.tick_e2e.joint_programs import choose_program

OLD = 0x8007e24c
PAGES = (("q4",512,0),("q6",672,32),("strip",928,0),("q8",352,0),("head",536,2048))
CODE = ("tb_pk_project","tb_pk_project_q6_strip","tb_pk_head_band","jv_step",
        "jg_run.constprop.0","v8x_execute","expert")
DATA = ("__boot_consoletype","scratch","strip_raw","projection_input","head_scores",
        "raw","jv","mr_wave","packed_sp","final_norm","strip_h")


def program(count):
    windows = (Window("low",0,2048),Window("upper",2048,2048))
    pages = tuple(Page(name,"tb_pk_"+name+"_start",size,
                       "upper" if name=="head" else "low",pc,
                       "head_begin" if name=="head" else "mismatch") for name,size,pc in PAGES)
    # Issue selector in head_begin. The first projection loads the strip if cold.
    # Repeated selector visits are calls into the surviving upper lease.
    visits = []
    for i in range(count):
        calls = (("head",) if not i else ())+("strip",)
        if (i+1)%8==0 or i+1==count:
            calls += ("head",)
        visits.append(calls)
    # This link offers exactly one implementation per call. The wave price
    # includes compute. Never substitute a numerically different projection.
    return choose_program("v8", windows, pages, (((v, None),) for v in visits))


def linked(text):
    syms = {}
    needed = {*CODE,*DATA,"buffer","hp_second","jh_timeout_bank","jh_timeout_end",
              *("tb_pk_"+name+"_"+suffix for name,_,_ in PAGES for suffix in ("start","end"))}
    for line in text.splitlines():
        cols = line.split()
        if len(cols) in (3,4) and cols[-1] in needed:
            syms[cols[-1]] = (int(cols[0],16),int(cols[1],16) if len(cols)==4 else 0)
    return syms


def fixed(name,addr,size):
    return Home(name,addr,size,(addr,),kind="code" if name in CODE else "data")


def compile_plan(timed,syms,*,destinations=2,exclude=()):
    receipt, = json.loads((timed/"fixed-slots/DOWN-ACTIVE-SCORE.json").read_text())["captures"].values()
    wave = head(receipt["result"]["phases"][2],destinations)
    ram = []
    for name in ("buffer","hp_second")[:destinations]:
        addr,size = syms[name]
        if size<65536 or addr%64:
            raise ValueError("no linked landing")
        ram.append((addr,addr+65536))
    wave = replace(wave,grants={**wave.grants,"rdram":grant(ram)})
    homes = [fixed(name,*syms[name]) for name in (*CODE,*DATA)]
    for name,size,_ in PAGES:
        key = "tb_pk_"+name
        a = syms[key+"_start"][0]
        if a%8 or syms[key+"_end"][0]-a!=size:
            raise ValueError("unlinked page "+name)
        homes.append(fixed(key+"_start",a,size))
    edges = [("i",a,b,False) for a,b in (
        ("tb_pk_project","jv_step"),("jg_run.constprop.0","v8x_execute"),
        ("jv_step","expert"),("tb_pk_project_q6_strip","tb_pk_head_band"))]
    if "jh_timeout_bank" in syms:
        start = syms["jh_timeout_bank"][0]
        end = syms["jh_timeout_end"][0]
        if any(h.existing<end and h.existing+h.size>start for h in homes):
            raise ValueError("reserved bank collides with live symbol")
        if start%16 or end-start!=128:
            raise ValueError("moved timeout bank")
        homes.append(Home("pk_timeout_ticks",OLD,4,tuple(range(start,end,16)),16))
        edges += [("d","pk_timeout_ticks",name,False) for name in
                  ("mr_wave","packed_sp","jv","raw","strip_raw")]
    elif syms["__boot_consoletype"][0]!=OLD:
        raise ValueError("unexpected SDK global")
    result,plan = select(wave,homes,(program(len(wave.requests)),),pairs=edges,
                         exclusions=exclude,prepaid=True)
    if "jh_timeout_bank" not in syms:
        # Sim reconstructed TBJP frame ranges from the sealed disassembly.
        # Includes the decode caller's additional 40-byte displacement.
        indices = {i&0x1ff0 for lo,hi in ((0x19c0,0x1a90),(0x1770,0x1840),(0x1b60,0x1c20))
                   for i in range(lo-40,hi+16)}
        result["tbjp_boot_stack_possible_alias"] = (OLD&0x1ff0) in indices
    key = {1:"jg_head_one",2:"jg_head_two"}[destinations]
    source = array(key,result["actions"])
    if source not in (Path(joint_v8.__file__).resolve().parent/"joint_actions.inc").read_text():
        raise ValueError("selected issue stream differs from the guest")
    result.update(landings=ram,stream=key,imem_ticks=sum(r["ticks"] for r in result["visits"]))
    doc = dict(schema="tick-homes-v1",actions=key,pages=result["pages"],
               homes=[h for h in result["homes"] if h["id"]=="pk_timeout_ticks"])
    return doc,result


def save(out,name,value):
    file = out/(name+".json")
    if file.is_symlink():
        raise ValueError("fresh output required")
    file.write_text(json.dumps(value,indent=2)+"\n")


if __name__=="__main__":
    timed,out = map(Path,sys.argv[1:3])
    syms = linked(sys.stdin.read())
    variant = sys.argv[3]
    ram_count = int(sys.argv[4]) if len(sys.argv)>4 else 2
    doc,result = compile_plan(timed,syms,destinations=ram_count)
    save(out,variant+"_witness",result)
    if doc["homes"]:
        save(out,variant,doc)
        a = doc["homes"][0]["address"]
        alt,w = compile_plan(timed,syms,destinations=ram_count,exclude=(("rdram",a,a+16),))
        assert alt["homes"]!=doc["homes"]
        save(out,variant+"_alt",alt)
        save(out,variant+"_alt_witness",w)
    print(result["score"],result["conflicts"],doc["homes"])

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
