"""Build a single RSP overlay and interpret linked words. No cartridge image."""
from pathlib import Path
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REMOTE = "/Volumes/NVM/T64-build/haidass-h6-unpack-20261228"
RESULT = ROOT.parent / "codesign/l1-20261211/cycle-12b-20261212/specialists/image-c-sd-overlap-20261226/console-cycle-20261227/search/haidass/decode/reissue-20261228/head/physical/pipeline/physical/sum/exact/unpack"
HVS = HERE.parent / "haidass_vocab_sum/generate.py"
SSH = ["fleet-ssh","-C",REMOTE,"mac.local"]
SDK = "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain"


def emit(stage):
    return subprocess.check_output([sys.executable,"-B",str(HVS),stage],text=True)


def source():
    donor = emit("w8")
    for old,new in [
        ("RSPQ_EndOverlayHeader", "    RSPQ_DefineCommand HX_Entry, 16\nRSPQ_EndOverlayHeader"),
        ("    HVS_Pair 0\n    addiu t9, 8\n.Lhvs_sum_pair:",
         "HVS_First:\n    HVS_Pair 0\n    addiu t9, 8\nHVS_Pairs:\n.Lhvs_sum_pair:"),
        ("    # Drain precisely the last pair", "HVS_Tail:\n    # Drain precisely the last pair"),
        ("    b .Lhvs_next\n    addiu a0, 8", "HVS_Done:\n    b .Lhvs_next\n    addiu a0, 8"),
    ]:
        if donor.count(old)!=1:
            raise ValueError("HVS hook: "+old)
        donor=donor.replace(old,new)
    return (HERE/"h6.S").read_text().replace('#include "hvs.S"',donor)


def build():
    subprocess.run(["fleet-ssh","-C","/Volumes/NVM/T64-build","mac.local",
                    "mkdir","-p",REMOTE+"/obj"],check=True)
    # Only the RSP rule, directly from the accepted measurement's generator.
    rules = emit("Makefile")
    rules = rules[rules.index("N64_INST :="):rules.index("N64_ROM_TITLE")] + \
            rules[rules.index("w8:\n"):rules.index("embed:\n")]
    shell = """export TMPDIR="$PWD/obj"
make -B -f <(printf "%s\\n" "$1") w8
/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf-nm -n obj/w8.elf |
    awk '$3 ~ /^(H6_|H8_|HX_|HVS_|W8_STATE|_text_end)/'
"""
    subprocess.run(SSH+["bash","-ec",shell,"h6",rules],input=source(),text=True,check=True)


def harness(samples):
    # Stream the original host engines without a checkout on the build host.
    isa=(HERE.parent/"rsp_pairing_ident_probe/isa.py").read_text()
    pipe=(ROOT/"codesign/event_sim/rsp_pipe.py").read_text()
    host=(ROOT/"codesign/rsp_superopt/verify/machine.py").read_text()
    host=host[:host.index("REPO =")]+"base=isa\n"+host[host.index("sx, GPR, Decoded"):]
    # The shared host interpreter already handles every packed instruction.
    # The native donor also uses aligned LPV and SSV at element zero.
    anchor="        elif op in {'lqv','sqv','ldv'}:"
    if host.count(anchor)!=1:
        raise ValueError("host adapter")
    host=host.replace(anchor, """        elif op in {'lpv','ssv'}:
            a=(g[rs]+imm)&4095
            if e or a%(8 if op=='lpv' else 2):
                raise ValueError('unsupported native memory lane')
            if op=='lpv':
                v[rt]=[byte<<8 for byte in d[a:a+8]]
            else:
                d[a:a+2]=v[rt][0].to_bytes(2,'big')
"""+anchor)
    return f"""import types,sys
def engine(name,source,**inputs):
    item=types.ModuleType(name)
    sys.modules[name]=item
    vars(item).update(inputs)
    exec(compile(source,name,'exec'),vars(item))
    return item
SDK={SDK!r}
isa=engine('isa',{isa!r})
isa.MEM.update(lpv=50,ssv=58)
isa.VMEM.update(lpv=(6,8),ssv=(1,2))
machine=engine('machine',{host!r},isa=isa)
pipe=engine('rsp_pipe',{pipe!r})
{(HERE/"check.py").read_text()}
print(json.dumps(run({samples})))
"""


def run(samples):
    result=subprocess.run(SSH+["python3 -B -"],input=harness(samples),text=True,
                          stdout=subprocess.PIPE,check=True)
    return json.loads(result.stdout)


def calendar():
    sys.path.insert(0,str(ROOT))
    from codesign.event_sim import haidass_exact_traffic as h
    read=lambda p:json.loads(p.read_text())
    exact=RESULT.parent
    source=read(exact/"traffic/score.json")
    masks=read(exact/"bounds/candidates.json")
    bands=read(RESULT.parents[5]/"score.json")["plans"]["held"]["bands"]
    h.require(source["pin"]==h.PIN and len(bands)==288,"HVS calibration")
    jobs={}
    for case in masks["cases"]:
        name=case["id"]+"_"+str(case["step"])
        prior,=[row for row in source["cases"] if row["case"]==name and row["bits"]==6
                and row["plan"]["policy"]=="online_band"]
        jobs[name]=dict(runs=case["split_seeded"]["6"]["online_band"]["runs"],
                        prior=prior["gains"],plan=prior["plan"])
    docs=dict(masks=jobs,bands=bands,**{k:source[k] for k in ("donors","bases","curve")})
    # Use the original schedule and PI splitter on the same host as the
    # word checks. Supply only their three projection constants.
    engine=(ROOT/"codesign/event_sim/haidass_exact_traffic.py").read_text()
    engine=engine.replace("from .pi_cuts import pi_cuts","")
    engine=engine.replace("from .projection_tick import PI_SETUP_US, PI_MB_S, TICK_HZ","")
    task=harness(11).replace("print(json.dumps(run(11)))","checked=run(11)")
    task+=f"""
cuts=engine("cuts",{(ROOT/"codesign/event_sim/pi_cuts.py").read_text()!r})
h=engine("exact",{engine!r},pi_cuts=cuts.pi_cuts,TICK_HZ={h.TICK_HZ},PI_SETUP_US={h.PI_SETUP_US},PI_MB_S={h.PI_MB_S})
{(HERE/"price.py").read_text()}
checked.update(estimate(h,checked,{docs!r}))
print(json.dumps(checked,allow_nan=False))
"""
    completed=subprocess.run(SSH+["python3 -B -"],input=task,text=True,
                             stdout=subprocess.PIPE,check=True)
    result=json.loads(completed.stdout)
    result.update(work="trial-dlq.12.45.24.295",evidence="HOST and SIM-PIPE-UNVALIDATED",
                  hz=h.TICK_HZ,baseline=h.PIN)
    RESULT.mkdir(exist_ok=True)
    (RESULT/"score.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["metrics"]))


if __name__=="__main__":
    if sys.argv[1:]==["build"]:
        build()
    elif sys.argv[1:]==["check"]:
        print(json.dumps(run(11)))
    elif sys.argv[1:]==["calendar"]:
        calendar()
    else:
        raise SystemExit("usage: probe.py build|check|calendar")

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.295
