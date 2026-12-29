"""TBQT. Isolated paid CPU/RSP preparation and exact Q4/Q6 tile comparison."""
from pathlib import Path
import subprocess
import sys

import run_value_fold as vf

base, timed, edit, HERE = vf.base, vf.timed, vf.edit, vf.HERE
BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-tiles-20261229"
NAME = "tinybrain_packed_tiles"
END = "TBQT,END,cases=24,runs=5,bad=0,drain=1"
SCHED = Path("/Volumes/sNVM/Research/tensor64-planner-loss-20261228/results/rsp-sched-20261229")
PINS = {"q4": "fd5f70d25594dea43b077c652f99a89aa0b2b4ec815e90a9e471d7aaf4917731",
        "q6": "aaaf13f3ed61d10c9b36df2666aa74f953c54325743b3f74b277864dd457f8ac"}


def tile(name):
    p = SCHED / (name + "_new.S")
    if subprocess.check_output(["zhash", str(p)], text=True).split()[0] != PINS[name]:
        raise ValueError("changed scheduler source " + name)
    return p.read_text()


def activation():
    # Q8 uses t8 != 0 and still consumes contiguous inputs. Both affine
    # formats now gather alternate elements, retaining Q6 SPV and sums.
    src = (HERE/"activation.S").read_text()
    for target in (".Lpair", ".Linput"):
        src = edit(src, "bnez s4, "+target, "beqz t8, "+target)
    return src


def lower(src):
    """Lower the packed projection + activation TU. No change to donors."""
    marker = "static uint16_t read_be("
    src = edit(src, marker, (HERE/"scheduled_tiles.inc").read_text()+"\n"+marker)
    src = edit(src, "memcpy(prepared->act.q6[slab].code, codes, 256);",
               """if (tbqt_new) tbqt_permute(prepared->act.q6[slab].code, codes);
            else memcpy(prepared->act.q6[slab].code, codes, 256);""")
    src = edit(src, "const bool q4 = id == CODE_Q4;", """const bool q4 = id == CODE_Q4 || id == TBQT_Q4;
    const uint16_t *params = id == TBQT_Q4 ? qt4_k : id == TBQT_Q6 ? qt6_k :
                             q4 ? q4_constants : q6_constants;""")
    src = edit(src, "transfer(0xfa0, q4 ? q4_constants : q6_constants,",
               "transfer(0xfa0, params,")
    src = edit(src, "start_tile(q4 ? 0 : 0x20);", "start_tile(q4 && !tbqt_new ? 0 : 0x20);")
    src = edit(src, """    if (!upload_code(sp, q4 ? CODE_Q4 : CODE_Q6, q4 ? tb_pk_q4_start : tb_pk_q6_start,
                     q4 ? tb_pk_q4_end : tb_pk_q6_end))""",
               """    if (tbqt_new ?
        !upload_code(sp, q4 ? TBQT_Q4 : TBQT_Q6, q4 ? qt4_start : qt6_start, q4 ? qt4_end : qt6_end) :
        !upload_code(sp, q4 ? CODE_Q4 : CODE_Q6, q4 ? tb_pk_q4_start : tb_pk_q6_start,
                     q4 ? tb_pk_q4_end : tb_pk_q6_end))""")
    src = edit(src, "            tb_pk_audit_tile(raw, q4);",
               "            if (tbqt_audit) tb_pk_audit_tile(raw, q4);")
    src = edit(src, "((uintptr_t)packet & 15) || input->cols != 768 ||",
               "tbqt_new || ((uintptr_t)packet & 15) || input->cols != 768 ||")
    src = edit(src, "    case CODE_Q4: return AP_FITS(q4);", """
    case TBQT_Q4: return (uintptr_t)qt4_end - (uintptr_t)qt4_start <= AP_PC;
    case TBQT_Q6: return (uintptr_t)qt6_end - (uintptr_t)qt6_start <= AP_PC;
    case CODE_Q4: return AP_FITS(q4);""")
    src = edit(src, """                    dst->act.q6[b].code[i] = a;
                    dst->act.q6[b].code[i+1] = y;""", """                    dst->act.q6[b].code[tbqt_new ? 16*g+j : i] = a;
                    dst->act.q6[b].code[tbqt_new ? 16*g+j+8 : i+1] = y;""")
    src = edit(src, "const size_t size = (uintptr_t)tb_pk_ap_end - (uintptr_t)tb_pk_ap_start;",
               """const uint8_t *ap_image = tbqt_new ? qt_ap_start : tb_pk_ap_start;
    const size_t size = (uintptr_t)(tbqt_new ? qt_ap_end : tb_pk_ap_end) - (uintptr_t)ap_image;""")
    src = edit(src, "((uintptr_t)tb_pk_ap_start & 7)", "((uintptr_t)ap_image & 7)")
    return edit(src, "transfer(0x1000+AP_PC, tb_pk_ap_start,",
                "transfer(0x1000+AP_PC, ap_image,")


IMAGES = ("qt4", "qt6", "tb_pk_ap", "qt_ap")


def kernels():
    # Expand only the standalone activation branch. The optional chain
    # includes other kernel owners with separate copies of the same TU.
    ap = (HERE/"activation.c").read_text().split('#include "activation.h"', 1)[1]
    src = lower(vf.source(HERE/"packed_kernels.c")+"\n"+vf.source(HERE/"activation.h")+ap)
    for name in IMAGES:
        src += r'''
#ifndef TB_PK_HOST_TEST
__asm__(".pushsection .rodata\n.balign 16\n.globl IMAGE_start,IMAGE_end\n"
        "IMAGE_start:\n.incbin \"obj/IMAGE.bin\"\nIMAGE_end:\n.popsection\n");
#endif
'''.replace("IMAGE", name)
    return "#define TB_PK_AUDIT\n"+src


def checks(src):
    src = edit(src, "static float inputs[MAX_SLABS]", "static _Alignas(16) float inputs[MAX_SLABS]")
    src = edit(src, "static unsigned run_case(",
               vf.source(HERE/"check_scheduled_tiles.inc")+"\nstatic unsigned run_case(")
    return src[:src.index("    unsigned errors = 0, cases = 0;")] + r"""
    (void)shapes;
    for (unsigned j=0; j<sizeof qt_cases/sizeof qt_cases[0]; ++j) {
        const shape p = qt_cases[j];
        for (unsigned k=0; k<4; ++k) {
            /* No cross-arm activation, constants or image residency. */
            tbqt_new = k==1 || k==2;
            const unsigned bad = run_case(p, p.q6 ? TB_PK_Q6_HALF : TB_PK_Q4, tb_pk_project);
#ifdef TB_PK_N64_CHECK
            if (bad) finish_guest(bad);
            unsigned start=tbpt_count();
            bool ok=tb_pk_drain(&sp);
            extra[used-1].drain=tbpt_count()-start;
            if (!ok || sp.failed || sp.loaded) finish_guest(1);
#else
            if (bad || !tb_pk_drain(&sp) || sp.failed || sp.loaded) return 1;
#endif
        }
    }
#ifdef TB_PK_N64_CHECK
    finish_guest(0);
#else
    printf("TBQT,HOST,cases=24,raw=%u,bad=0\n",host_dots);
    return 0;
#endif
}
"""


def host():
    base.BUILD = BUILD
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", BUILD+"/obj")
    src = checks(vf.source(HERE/"check.c"))
    src = edit(src, "        !project(&sp, &prepared, packet, bytes, rows, result.output);",
               "        !qt_preflight(packet,bytes,rows);\n    (void)project;")
    src = edit(src, "    model_tile(current, i);", """
    if (!q4 && tbqt_new) {
        for (unsigned k=0; k<256; ++k)
            acts6[slab].code[k]=input->act.q6[slab].code[(k&~15u)+(k&15)/2+(k&1)*8];
    }
    model_tile(current, i);""")
    base.make("host", "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"+kernels()+
              "\n#undef reduce\n"+src)


def guest(module):
    src = checks(vf.original_guest(module))
    src = src.replace("TBWS,", "TBQT,").replace("tbws28", "tbqt29")
    src = src.replace("tinybrain_packed_waits", NAME).replace("Packed waits", "Packed tiles")
    src = src.replace("TIMED_CASES=18", "TIMED_CASES=24").replace("END,cases=18", "END,cases=24")
    src = edit(src, "records[18][2]", "records[24][2]")
    src = edit(src, '"mfc0 %0,$9"', r'".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"')
    src = edit(src, "        !timed_project(project, packet, bytes, rows);",
               "        !timed_project(project, packet, bytes, rows) || !qt_preflight(packet,bytes,rows);")
    # The extra records must exist before finish_guest() on a short capture.
    decl = "static struct {\n    unsigned arm, asp, raw, drain;\n} extra[24];"
    src = edit(src, decl, "")
    src = edit(src, "static unsigned used, prep_time, boot_tuple;",
               "static unsigned used, prep_time, boot_tuple;\n"+decl)
    return edit(src, "    for (unsigned j=0;j<used;++j) report_waits(j);", r"""
    for (unsigned j=0;j<used;++j)
        debugf("TBQT,EXTRA,id=%u,arm=%c,asp=%u,raw=%u,drain=%u\n",
               j,extra[j].arm?'n':'c',extra[j].asp,extra[j].raw,extra[j].drain);
    for (unsigned j=0;j<used;++j) report_waits(j);""")


def expanded(path):
    return kernels() if path == HERE/"packed_kernels.c" else vf.source(path)


def build():
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", BUILD+"/obj")
    base.mac(BUILD, "test", "!", "-e", NAME+".z64")
    rules = timed.swiglu_rules(base)
    for image, src in zip(IMAGES, (tile("q4"), tile("q6"), (HERE/"activation.S").read_text(), activation())):
        base.mac(BUILD, "bash", "-ec",
                 'export TMPDIR="$PWD/obj" PATH="$2/bin:$PATH"; '
                 'make -f <(printf "%s\\n" "$1") "N64_INST=$2" "$3"; '
                 'n=$(wc -c <"obj/$3.bin"); test "$n" -le 2048 && test "$((n%8))" = 0',
                 "tile", (HERE/"Makefile").read_text()+rules.replace("swiglu", image), base.SDK,
                 image, data=src)
    timed.WAITS, timed.waits, timed.guest = True, vf.waits, guest
    base.source = expanded
    timed.build(base)


if __name__ == "__main__":
    timed.BUILD, timed.NAME, timed.END = BUILD, NAME, END
    {"host":host, "build":build, "ares":lambda: timed.ares(base)}[sys.argv[1]]()
