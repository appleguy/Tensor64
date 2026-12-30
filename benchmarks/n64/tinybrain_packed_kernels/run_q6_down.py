"""Offline Q6 HALF benchmark. Use host, build, ares, audit in order on one new TB_Q6D_BUILD."""
import os
from pathlib import Path
import subprocess
import sys

import q6_down
import run_q4_strip as qs
base, HERE, edit = qs.base, qs.HERE, qs.edit
sys.path.insert(0, str(HERE.parent/"tinybrain_staged_native"))
import build
import projection_build as head
import joint_imem_v8 as im
import joint_payload_v8 as payload
import joint_operator_cost as costs
import down_pages_build as pages
import linked_pages_v8 as lp

BUILD = os.getenv("TB_Q6D_BUILD", "/Volumes/NVM/T64-build/tinybrain-q6-down-20261230")
SCHEDULED = "/Volumes/NVM/T64-build/tinybrain-q4w-final-20261230/build/q6_strip.bin"
BIND = im.Binding((), None, "qw", lp.Q4S_ARTIFACTS["qw"][1], "scheduled")
base.BUILD = BUILD
# Both arms use the deployed loader. Only this fixture supplies the role-event sink.
COUNTERS = """
static unsigned qd_load,qd_reuse,qd_end,qd_page,qd_ticks;
void jip_event(unsigned page, unsigned op, unsigned ticks) {
    qd_page = page;
    qd_load += op == 1;
    qd_reuse += op == 0;
    qd_end += op == 2;
    qd_ticks += ticks;
}
unsigned jcost_phase(void) {return 1;}
"""

def unit():
    p=HERE/"packed_kernels.c"
    src=edit(head.donor("head.c"),'#include "packed_kernels.c"',build.source(p))
    src=edit(src,'#include "head.h"',head.donor("head.h").replace('#include "packed_kernels.h"',''))
    data=pages.strip_unit(p,src,"scale")
    return payload.apply(p,im.kernel(data,BIND),BIND)


def variants(data):
    """Generate only controls from the same entry. No artifact copies."""
    tail=data[data.index("bool tb_pk_project_q6_down("):].split("#undef Q6D_FOLD")[0]
    cut=tail.index("#ifndef TB_PK_HOST_TEST\n            /* Eight tiles:")
    end=tail.index("\n        }\n#ifndef TB_PK_HOST_TEST",cut)
    late=tail[:cut]+tail[end:]
    late=edit(late,"q6d_fold(input, 1, 4, 8,","q6d_fold(input, 1, 0, 8,")
    plain=late
    for i in (0,1):
        plain=edit(plain,f"q6d_fold(input, {i}, 0, 8,",f"fold_strip(input, {i}, 8,")
    return edit(data,"#undef Q6D_FOLD",late.replace("tb_pk_project_q6_down","qd_late")+
                plain.replace("tb_pk_project_q6_down","qd_plain")+"#undef Q6D_FOLD")


def candidate(src):
    data=q6_down.consumer(src,BIND)
    for text,b in [(src,im.Binding((),None)),(data,BIND)]:
        try:
            q6_down.consumer(text,b)
        except ValueError:
            continue
        raise AssertionError("accepted stock or duplicate lowering")
    return data


def check_unit():
    src=base.source(HERE/"check.c")
    # Independent signed row data and variable 16-bit scales for each band.
    src=edit(src,"static unsigned code(shape p,", "static unsigned qd_seed;\nstatic unsigned code(shape p,")
    src=edit(src,"pattern(r,s,j,11)","pattern(r+qd_seed,s,j,11)")
    src=edit(src,"pattern(r,s,g,17)","pattern(r+qd_seed,s,g,17)")
    src=edit(src,"void tb_pk_audit_tile(const uint16_t *raw, bool q4)\n{",
             "static bool qd_skip;\nvoid tb_pk_audit_tile(const uint16_t *raw, bool q4)\n{\n    if (qd_skip) return;")
    before,body=src.split("int main(void)")
    start=body[:body.index("    unsigned errors = 0, cases")]
    finish=body[body.index("#ifdef TB_PK_N64_CHECK\n    t64_status_update"):]
    return (before+(HERE/"check_q6_down.inc").read_text()+"\nint main(void)"+start+
            "    unsigned cases=0,errors=qd_test(&cases);\n"+finish).replace("TBPK,END","Q6D,END").replace("tbpkq8","tbq6d")


def diag(src):
    # Reuse the actual CPU cost observer. Record one additional disjoint tail.
    src=costs.kernel(src)
    src=edit(src,"    jcost->fold += elapsed_fold;",r"""    qd_last_fold = elapsed_fold; qd_nfold++;             \
    jcost->fold += elapsed_fold;""")
    src=edit(src,"static uint32_t jcost_start, jcost_open;",
             "static uint32_t qd_last_fold,qd_nfold;\nstatic uint32_t jcost_start, jcost_open;")
    src=edit(src,"    if (mask == DMA_MASK) {","    if (mask == SP_STATUS_SIG1) qd_sig += end - start;\n    if (mask == DMA_MASK) {")
    src=edit(src,"static uint32_t qd_last_fold,qd_nfold;", "static uint32_t qd_last_fold,qd_nfold,qd_sig;")
    return "#define TB_PK_AUDIT\n"+variants(candidate(src))+"\n#define Q6D_DIAG\n"+(HERE/"check_q6_down.inc").read_text()


def embed():
    # All original page symbols resolve. Only CODE_Q6 and CODE_STRIP run.
    src=build.source(HERE/"embed.S")
    src=edit(src,".incbin TB_PK_STRIP_BIN",f'.incbin "{SCHEDULED}"')
    for tag,file in (("HEAD",head.BIN),("Q4S","/Volumes/NVM/T64-build/"+lp.Q4S_ARTIFACTS["qw"][0])):
        src+="\n#define TB_PK_"+tag+'_BIN "'+file+'"\n'+(HERE/(tag.lower().replace("q4s","q4_strip")+"_embed.S")).read_text()
    return src


def main(mode):
    if mode=="audit":
        return base.mac(BUILD,"python3","-B","-",data=(HERE/"audit_q6_down.py").read_text())
    if mode=="ares":
        return base.mac(BUILD,"bash","-ec",r"""
test ! -e events.csv
test ! -e ares.log
T64_TRACE=events.csv T64_FROM=0 T64_TO=800000000 ../ares-imagec-20261229/imagec tinybrain_packed_kernels.z64 8 </dev/null >ares.log 2>&1 || { tail -12 ares.log; exit 1; }
tail -6 ares.log
python3 -B -c 'from pathlib import Path; x=Path("ares.log").read_text().splitlines(); assert x[-2].startswith("Q6D,END,") and x[-2].endswith(",bad=0") and "done=1,failed=0" in x[-1]'
""")
    if mode not in ("host","build"):
        raise ValueError(mode)
    src=unit()
    base.mac("/Volumes/NVM/T64-build","mkdir","-p",BUILD+"/obj")
    base.mac(BUILD,"test","!","-e",base.ROM)
    if mode=="host":
        return base.make("host","#define TB_PK_HOST_TEST\n#define TB_PK_AUDIT\n#define reduce reduce_kernel\n"+
                         candidate(src)+"\n#undef reduce\n"+check_unit())
    base.mac(BUILD,"bash","-ec",'test "$(zhash "$1" | cut -c1-64)" = "$2"', "down", SCHEDULED,q6_down.STRIP)
    rewrite=qs.LEAN+"".join("#define tb_pk_"+k+" lean_"+k+"\n" for k in
                              ("head_begin","head_band","head_finish","project_q6_down"))
    rewrite+="#define qd_plain lean_plain\n#define qd_late lean_late\n"
    # The lean object is untouched by the Count and raw callbacks.
    qs.runner.make_extra("lean",rewrite+variants(candidate(src))+"\n#define Q6D_GUARD\n"+(HERE/"check_q6_down.inc").read_text())
    base.make("kernels",diag(src))
    base.make("check","#define TB_PK_N64_CHECK\n"+COUNTERS+check_unit())
    base.make("embed",embed())
    for target,name in (("sc64aux","sc64aux.c"),("crash_recovery","crash_recovery.c"),
                        ("status","common/t64_status.c")):
        base.make(target,subprocess.check_output([sys.executable,"-B","emit.py","sdk/"+name],
                    cwd=HERE.parent/"sol5_submit_v1",text=True))
    qs.runner.make_extra(base.ROM,"")
    base.make("audit")
    # The generic audit prints the Makefile's stock strip as inventory.
    # embed() substitutes the actual scheduled bytes. audit checks both ELFs.
    base.mac(BUILD,"zhash",SCHEDULED)


if __name__=="__main__":
    main(sys.argv[1])
