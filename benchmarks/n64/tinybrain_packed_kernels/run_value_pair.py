"""TBVP. Hold the ordered fold fixed and vary only the linked V RSP image."""
import sys

import run_value_fold as vf

base, timed, edit, HERE = vf.base, vf.timed, vf.edit, vf.HERE
BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-value-pair-aligned-20261229"
NAME = "tinybrain_packed_value_pair"
RULES = timed.swiglu_rules(base).replace("swiglu", "value_pair")


def expanded(path):
    src = vf.source(path)
    if path != HERE/"packed_kernels.c":
        return src
    # Use the observer's original function name in *both* arms.
    src = vf.kernel_source(src).replace("tb_pk_value_fold(", "fold_q8(")
    src = edit(src, "extern const uint8_t tb_pk_q8_start[], tb_pk_q8_end[];", r"""
extern const uint8_t tb_pk_q8_start[], tb_pk_q8_end[], vp_start[], vp_end[];
__asm__(".pushsection .rodata\n.balign 16\n.globl vp_start,vp_end\n"
        "vp_start:\n.incbin \"obj/value_pair.bin\"\nvp_end:\n.popsection\n");
unsigned tbvf_fast, vp_check;
extern void tb_pk_audit_q8(const uint16_t *, unsigned);
""")
    src = edit(src, "upload_code(sp, CODE_Q8, tb_pk_q8_start, tb_pk_q8_end)",
               "upload_code(sp, CODE_Q8, tbvf_fast ? vp_start : tb_pk_q8_start,"
               " tbvf_fast ? vp_end : tb_pk_q8_end)")
    return edit(src, "#ifdef TB_PK_AUDIT\n        tb_pk_audit_q8(raw, i);\n#endif",
                "        if (vp_check) tb_pk_audit_q8(raw, i);")


def guest(module):
    src = vf.guest(module).replace("TBVF,", "TBVP,").replace("tbvf29", "tbvp29")
    src = src.replace(vf.NAME, NAME).replace("V fold", "V pair")
    src = edit(src, "extern unsigned tbvf_fast;", "extern unsigned tbvf_fast, vp_check;")
    src = edit(src, 'plan[] = "cffcfccf"', 'plan[] = "cppcpccp"')
    src = edit(src, "tbvf_fast=plan[i]=='f';", """if (sp.loaded || sp.failed) finish_guest(1);
        tbvf_fast=plan[i]=='p';""")
    # Raw slices checked outside every measured two-band series. Force the
    # same cold IMEM re-entry in both arms, after a confirmed ownership drain.
    call = "        if (!timed_project(tb_pk_project, base, PAYLOAD, ROWS))"
    return edit(src, call, """
        if (!b) {
            vp_check=1;
            if (!tb_pk_project(&sp,&prepared,base,PAYLOAD,ROWS,result.output) ||
                !tb_pk_drain(&sp) || sp.failed || raw_errors || audit_tiles!=24)
                finish_guest(1);
            vp_check=0;
            for (unsigned j=0; j<TB_PK_MAX_ROWS; ++j)
                if (bits(result.output[j])!=(j<ROWS ? bits(expected[j]) : poison_word))
                    finish_guest(1);
        }
""" + call)


def main(mode):
    timed.BUILD, timed.NAME, timed.END = BUILD, NAME, vf.END.replace("TBVF", "TBVP")
    if mode == "build":
        base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", BUILD+"/obj")
        base.mac(BUILD, "test", "!", "-e", NAME+".z64")
        base.mac(BUILD, "bash", "-ec",
                 'export TMPDIR="$PWD/obj" PATH="$2/bin:$PATH"; '
                 'make -f <(printf "%s\\n" "$1") "N64_INST=$2" value_pair',
                 "pair", (HERE / "Makefile").read_text() + RULES, base.SDK,
                 data=(HERE / "value_pair.S").read_text())
        base.mac(BUILD, 'test "$(wc -c <obj/value_pair.bin)" -eq 352')
        timed.WAITS, timed.waits, timed.guest = True, vf.waits, guest
        base.source = expanded
        timed.build(base)
    elif mode == "ares":
        timed.ares(base)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main(sys.argv[1])
