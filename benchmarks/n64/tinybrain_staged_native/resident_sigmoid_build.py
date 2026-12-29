"""TBRS. TBRF control plus the packed RSP sigmoid in exec_down."""
import subprocess
import sys
import build
from resident_frequency_build import configure, check_lookup, edit, frequency

REF = "e5f408e7213614af682e9c58e8fe4f7c54822188"
BIN = "/Volumes/NVM/T64-build/tinybrain-packed-gate-sigmoid-20261228/obj/gate_sigmoid.bin"
DIGEST = "16be6ae0d0de2cb48dba1c0529382213c42ba0c8d35c525fee89052907a4f59d"


def donor(name):
    return subprocess.check_output(["git", "show", REF+":benchmarks/n64/tinybrain_packed_kernels/"+name],
                                   cwd=build.N64, text=True)


def sigmoid(unit, data):
    data = frequency(unit, data)
    if unit.name == "embed.S":
        return data+'\n#define TB_PK_GS_BIN "'+BIN+'"\n'+donor("gate_sigmoid_embed.S")
    if unit.name in ("packed_kernels.c", "tinybrain.c"):
        sw = edit(donor("swiglu.h"), '#include "packed_kernels.h"', '')
        header = edit(donor("gate_sigmoid.h"), '#include "swiglu.h"', sw)
        if unit.name == "packed_kernels.c":
            # TBRF already assembled its pinned head and strip implementation.
            code = edit(donor("gate_sigmoid.c"), '#include "head.c"', data)
            return '#define TB_PK_GS_HEAD\n'+edit(code, '#include "gate_sigmoid.h"', header)
        data = edit(data, "static bool exec_down(", header+"""
unsigned tbrs_rsp, tbrs_cpu, tbrs_fallback;
static unsigned gs_now(void) {
#ifdef __mips__
    unsigned ticks;
    __asm__ volatile ("mfc0 %0,$9" : "=r"(ticks) :: "memory");
    return ticks;
#else
    return 0;
#endif
}
static bool exec_down(""")
        start = data.index("        for (int i = 0; i < HIDDEN; ++i) {\n            float a = gate[i], t")
        end = data.index("        jobs[j] = (struct matvec){.in=up, .out=tile[c->tile]",start)
        fallback = "".join("    "+line for line in data[start:end].splitlines(True))
        return data[:start]+"""        unsigned start_gs = gs_now();
        enum tb_pk_sw_result gs = tb_pk_gate_sigmoid(&packed_sp, gate, up);
        if (gs == TB_PK_SW_ERROR) {
            tb_pk_drain(&packed_sp);
            return false;
        }
        if (gs == TB_PK_SW_OK) ++tbrs_rsp;
        else {
            ++tbrs_cpu;
"""+fallback+"""            tbrs_fallback += gs_now() - start_gs;
        }
"""+data[end:]
    if unit.name != "native.c":
        return data
    data = edit(data, "static counter mark[6];", """extern unsigned tbrs_rsp, tbrs_cpu, tbrs_fallback;
static unsigned gs_rsp[6], gs_cpu[6], gs_ticks[6];
static counter mark[6];""")
    data = edit(data, "snap[i]=current;", "snap[i]=current; gs_rsp[i]=tbrs_rsp; gs_cpu[i]=tbrs_cpu; gs_ticks[i]=tbrs_fallback;")
    data = edit(data, "projected(i);", r'''projected(i);
    debugf(TAG ",SIG,i=%u,rsp=%u,cpu=%u,fallback=%u\n",i,gs_rsp[i+1]-gs_rsp[i],gs_cpu[i+1]-gs_cpu[i],gs_ticks[i+1]-gs_ticks[i]);''')
    data = edit(data,"current.batches!=current.drains", """current.batches!=current.drains ||
                 (tbrs_rsp+tbrs_cpu)*16!=current.projects""")
    return (data.replace("TBRF,", "TBRS,").replace('"TBRF"', '"TBRS"')
            .replace('"tbrf28"', '"tbrs28"')
            .replace('"tinybrain_staged_resident_frequency"', '"tinybrain_staged_resident_sigmoid"'))


if __name__ == "__main__":
    configure("all")
    check_lookup()
    if build.remote("zhash", BIN, directory="/Volumes/NVM", capture=True).split()[0] != DIGEST:
        raise ValueError("unexpected gate sigmoid image")
    build.MAC = "/Volumes/NVM/T64-build/tinybrain-staged-resident-sigmoid-20261228"
    build.NAME = "tinybrain_staged_resident_sigmoid"
    build.build(mixed=True, adapt=sigmoid)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
