"""Direct Q4S vs dual issue on 8 ordered gate/up pairs. Offline only.

Run from this directory with the repo root on PYTHONPATH and python -B.
Choose a new TB_QI_BUILD under /Volumes/NVM/T64-build to reproduce.
"""
import json
import os
import subprocess
import sys

import q4_issue as issue
from q4_issue import qs

base,HERE,edit=qs.base,qs.HERE,qs.edit
base.BUILD=os.environ.get("TB_QI_BUILD","/Volumes/NVM/T64-build/tinybrain-q4-issue-20261229")
qs.runner.RULES+=qs.runner.attention.RULES.replace("attention","q4i")
EMU="../ares-imagec-20261229/imagec"
ELF="../joint-decision-domain-700-20261229/build/tinybrain_joint_mixed_issue_cache_strip_imem_session_decision.elf"


def checks():
    s=qs.checks()
    # Change only the synthetic weight row identity. The normalized
    # activation stays identical across every gate and up call.
    s=edit(s,"static unsigned code(shape p,", "static unsigned qi_seed;\nstatic unsigned code(shape p,")
    s=edit(s,"pattern(r,s,j,11)","pattern(r+qi_seed,s,j,11)")
    extreme=(HERE/"check_q4_ready.inc").read_text()
    s=s[:s.index("#ifdef TB_PK_N64_CHECK\nstatic const project_fn lean_arms")]
    s+=extreme[extreme.index("static const uint8_t *qr_extreme"):extreme.index("static unsigned qr_bits")]
    s+=(HERE/"check_q4_issue.inc").read_text()
    main=base.source(HERE/"check.c").split("int main(void)")[1]
    return (s+"\nint main(void)"+main[:main.index("    unsigned errors = 0, cases")]
            +'    unsigned errors=qi_checks();\n    unsigned cases=52;\n'
            +main[main.index("#ifdef TB_PK_N64_CHECK\n    t64_status_update"):]).replace(
                "TBPK,END","QI,END").replace("tbpkq8","tbqi")


def kernel():
    s=base.source(HERE/"q4_strip.c")
    s=edit(s,"    size_t size=(uintptr_t)tb_pk_q4s_end-(uintptr_t)tb_pk_q4s_start;",
           """    extern unsigned qi_arm;
    extern const uint8_t tb_pk_q4i_start[],tb_pk_q4i_end[];
    const uint8_t *image=qi_arm?tb_pk_q4i_start:tb_pk_q4s_start;
    size_t size=(uintptr_t)(qi_arm?tb_pk_q4i_end:tb_pk_q4s_end)-(uintptr_t)image;""")
    return s.replace("(uintptr_t)tb_pk_q4s_start&7","(uintptr_t)image&7").replace(
        "0x1000,tb_pk_q4s_start,size","0x1000,image,size")


def build():
    qs.runner.make_extra("q4_strip",qs.microcode())
    qs.runner.make_extra("q4i",issue.microcode())
    k=qs.TEST+kernel()
    qs.runner.make_extra("lean",qs.LEAN+k)
    base.make("kernels","#define TB_PK_AUDIT\n"+k)
    base.make("check","#define TB_PK_N64_CHECK\n"+qs.TEST+checks())
    embed=(HERE/"embed.S").read_text()
    for tag,image in (("q4s","q4_strip"),("q4i","q4i")):
        embed+='\n#define TB_PK_'+tag.upper()+'_BIN "obj/'+image+'.bin"\n'
        embed+=(HERE/"q4_strip_embed.S").read_text().replace("q4s",tag).replace("Q4S",tag.upper())
    base.make("embed",embed)
    for target,name in (("sc64aux","sc64aux.c"),("crash_recovery","crash_recovery.c"),
                        ("status","common/t64_status.c")):
        base.make(target,subprocess.check_output(
            [sys.executable,"-B","emit.py","sdk/"+name],cwd=HERE.parent/"sol5_submit_v1",text=True))
    qs.runner.make_extra(base.ROM,"")
    base.make("audit")


def main(mode):
    if mode in ("host","build"):
        base.mac("/Volumes/NVM/T64-build","mkdir","-p",base.BUILD+"/obj")
        base.mac(base.BUILD,"test","!","-e",base.ROM)
        if mode=="host":
            return base.make("host","#define TB_PK_HOST_TEST\n#define TB_PK_AUDIT\n"
                             "#define reduce reduce_kernel\n"+qs.TEST+kernel()+"\n#undef reduce\n"+checks())
        return build()
    if mode=="ares":
        base.mac(base.BUILD,"bash","-ec",
                 'test ! -e events.csv && test ! -e ares.log || exit 1; '
                 'T64_TRACE=events.csv T64_FROM=0 T64_TO=400000000 '
                 +EMU+' '+base.ROM+' 8 </dev/null >ares.log 2>&1 || { tail -12 ares.log; exit 1; }; '
                 'tail -13 ares.log')
        return
    if mode=="audit":
        info=issue.analyze()
        program=(HERE/"q4_issue_audit.py").read_text()
        base.mac(base.BUILD,"python3","-B","-",data=program+
                 f"\nprint(json.dumps(audit({info!r},{ELF!r},{issue.CONTROL!r}),indent=2))\n")
        return
    raise ValueError(mode)


if __name__=="__main__":
    main(sys.argv[1])
