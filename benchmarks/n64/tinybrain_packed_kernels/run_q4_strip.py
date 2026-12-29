"""Build a standalone Q4 strip vs stock discriminator using the packed test harness."""
import subprocess
import sys

import run_router as runner

base = runner.base
HERE = base.HERE
base.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-q4-strip-20261229"
AFFINE = (HERE.parents[3]/"codesign/l1-20261211/cycle-12b-20261212/specialists"
          /"v6-weight-c128-20261227/layout/affine/rsp_affine.S")
DIGEST = "eb3fe4a39be7edbf6bca548b9b0e54108cf3b40c8e8f57694f44b0a77b2ed5eb"
runner.RULES = runner.attention.RULES.replace("attention", "q4_strip") + """
obj/tinybrain_packed_kernels.elf: obj/lean.o
lean production:
\t$(N64_CC) $(N64_CFLAGS) $(FEATURES) -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/$@.o
\t$(N64_GCCPREFIX_TRIPLET)nm -S obj/$@.o | awk '/ T .*project_q4| b q4s_raw/{print}'
"""
TEST = "#define TB_PK_Q4S_TEST\n"
LEAN = "".join("#define tb_pk_"+name+" lean_"+name+"\n" for name in (
    "prepare", "project", "drain", "band_bytes", "project_q6_strip", "project_q4_strip",
    "project_q4_delayed", "q4s_guards", "q4s_poison"))


def edit(s, old, new):
    if s.count(old) != 1:
        raise ValueError(old)
    return s.replace(old, new)


def microcode():
    if subprocess.check_output(["zhash", str(AFFINE)], text=True).split()[0] != DIGEST:
        raise ValueError("changed affine source")
    donor = AFFINE.read_text()
    tile = edit(donor[donor.index(".globl affine_entry"):],
                "    break\n    nop", "    jr ra\n    nop")
    return (HERE/"q4_strip.S").read_text()+"\n"+tile


def diagnostic(kernel):
    """Only this translation unit has inner Count or integer-audit hooks."""
    k = TEST+"#define TB_PK_AUDIT\n"+kernel
    point = "static bool wait_sp(unsigned mask, unsigned target)"
    k = edit(k, point, (HERE/"q4_strip_trace.inc").read_text()+"\n"+point)
    k = edit(k, "    while ((*SP_STATUS & mask) != target) {",
             "    unsigned first=1;\n    while ((*SP_STATUS & mask) != target) {\n        first=0;")
    k = edit(k, "    return true;\n}\n\nstatic bool transfer(",
             """    if (qs_on && target!=SP_STATUS_HALTED)
        qs_observed(target,start,pk_count(),first);
    return true;
}

static bool transfer(""")
    k = edit(k, "    *SP_DMA_SPADDR = address;",
             """    if (qs_on) {
        qs_kind=receive?'o':'i'; qs_addr=address; qs_size=bytes; qs_issue=pk_count();
    }
    *SP_DMA_SPADDR = address;""")
    k = edit(k, "    *SP_PC = pc;", "    *SP_PC = pc;\n    if (qs_on) qs_launch=pk_count();")
    for expr, idx in (
        ("reduce(input, previous_slab, previous, raw, previous_out);", "qs_fold++"),
        ("reduce(input,slab,source+1152,words,out+(i%Q4S_TILES)*TB_PK_LANES);", "i"),
    ):
        # Two stock sites including terminal, one internal strip loop.
        if k.count(expr) != (1 if idx == "i" else 2):
            raise ValueError(expr)
        k = k.replace(expr, "{ unsigned qs_lo=qs_on ? pk_count() : 0; "+expr+
                      " if (qs_on) qs_event('f',"+idx+",0,qs_lo,qs_lo,pk_count(),0); }")
    return k


def checks():
    s = base.source(HERE/"check.c")
    # A complete group may be produced before its first CPU audit.
    s = edit(s, "    const unsigned i = audit_tiles;\n    const bool q4 = input->format == TB_PK_Q4;",
             """    const bool q4 = input->format == TB_PK_Q4;
    const unsigned i = q4 ? ((uintptr_t)data-(uintptr_t)&packed)/1184 : audit_tiles;
    if (i>=tile_count(current)) { ++raw_errors; return; }""")
    s = edit(s, "void tb_pk_audit_tile(const uint16_t *raw, bool q4)\n{",
             """static bool qs_skip_audit;
void tb_pk_audit_tile(const uint16_t *raw, bool q4)
{
    if (qs_skip_audit) return;""")
    s = edit(s, "int main(void)", base.source(HERE/"check_q4_strip.inc")+"\nint main(void)")
    marker = "    errors += !tb_pk_drain(&sp);"
    return edit(s, marker, "    errors += qs_checks();\n"+marker)


def linked():
    base.mac(base.BUILD, "python3", "-B", "-", data=(HERE/"audit_q4_strip.py").read_text())


def build(mode):
    if mode == "ares":
        return base.ares()
    if mode == "linked":
        return linked()
    if mode not in ("host", "production", "build", "rsp"):
        raise ValueError(mode)
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD+"/obj")
    k = base.source(HERE/"q4_strip.c")
    if mode == "production":
        return runner.make_extra("production", k)
    if mode == "host":
        return base.make("host", "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"
                         +TEST+"#define TB_PK_AUDIT\n"+k+"\n#undef reduce\n"+checks())
    runner.make_extra("q4_strip", microcode())
    if mode == "rsp":
        return
    runner.make_extra("lean", LEAN+TEST+k)
    base.make("kernels", diagnostic(k))
    base.make("check", "#define TB_PK_N64_CHECK\n"+TEST+checks())
    base.make("embed", (HERE/"embed.S").read_text()+
              '\n#define TB_PK_Q4S_BIN "obj/q4_strip.bin"\n'+(HERE/"q4_strip_embed.S").read_text())
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        base.make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/"+name],
            cwd=HERE.parent/"sol5_submit_v1", text=True))
    runner.make_extra(base.ROM, "")
    base.make("audit")


if __name__ == "__main__":
    build(sys.argv[1])
