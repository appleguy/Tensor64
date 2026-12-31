"""Build and check the Q4 band that is summed on the RSP. Modes: host, rsp, build, ares."""
import subprocess
import sys

import q4_words
import run_q4_strip as strip

base, runner, HERE, edit = strip.base, strip.runner, strip.HERE, strip.edit
base.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-q4-fold-20261230"
runner.RULES = runner.attention.RULES.replace("attention", "q4_fold") + (
    runner.attention.RULES.replace("attention", "q4_strip"))


def microcode():
    return q4_words.microcode(fold=True)


def checks():
    # Take the tile number from its address: no audit runs here to count tiles.
    code = edit(base.source(HERE/"check.c"),
                "    const unsigned i = audit_tiles;\n    const bool q4 = input->format == TB_PK_Q4;",
                "    const bool q4 = input->format == TB_PK_Q4;\n"
                "    const unsigned i = (data-packed.q4[0].bytes)/1184;")
    return code[:code.index("int main(void)")] + base.source(HERE/"check_q4_fold.inc")


def ares():
    script = strip.base.donor("v6_k3_stripe/ares.sh")
    for old, new in (("/Volumes/NVM/T64-build/v6-k3-stripe-20261228", base.BUILD),
                     ("v6_k3_stripe", "tinybrain_packed_kernels"),
                     ("V6KV,END,mode=fallback,cases=12,errors=0,restored=1", "TBPK,END,cases=6,bad=0"),
                     ("V6KV,END,", "TBPK,END,"), ("V6KV,FAIL,", "TBPK,FAIL,")):
        script = script.replace(old, new)
    subprocess.run(["bash", "-ec", script], check=True)


def build(mode):
    if mode == "ares":
        return ares()
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD+"/obj")
    kernel = base.source(HERE/"q4_fold.c")
    if mode == "host":
        return base.make("host", "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"
                         + kernel + "\n#undef reduce\n" + checks())
    runner.make_extra("q4_fold", microcode())
    if mode == "rsp":
        return
    if mode != "build":
        raise ValueError(mode)
    runner.make_extra("q4_strip", strip.microcode())
    base.make("kernels", kernel)
    base.make("check", "#define TB_PK_N64_CHECK\n"+checks())
    base.make("embed", (HERE/"embed.S").read_text()
              + '\n#define TB_PK_Q4S_BIN "obj/q4_strip.bin"\n'+(HERE/"q4_strip_embed.S").read_text()
              + '\n#define TB_PK_Q4F_BIN "obj/q4_fold.bin"\n'+(HERE/"q4_fold_embed.S").read_text())
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        base.make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/"+name], cwd=HERE.parent/"sol5_submit_v1", text=True))
    base.make(base.ROM)
    base.make("audit")


if __name__ == "__main__":
    build(sys.argv[1])
