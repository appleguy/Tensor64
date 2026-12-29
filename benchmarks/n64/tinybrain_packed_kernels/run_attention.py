"""In-memory packed fixture extension. The .388 build and its pins stay intact."""
import subprocess
import sys

import run as base

HERE = base.HERE
base.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-attention-20261228"
RULES = r"""
.PHONY: attention
attention:
	$(N64_CC) $(N64_RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,-Map=obj/attention.map -o obj/attention.elf -x assembler-with-cpp -
	$(N64_OBJCOPY) -O binary -j .text obj/attention.elf obj/attention.bin
	$(N64_OBJDUMP) -dz obj/attention.elf >attention.lst
	test $$(wc -c < obj/attention.bin) -le 4096
	wc -c obj/attention.bin
	zhash obj/attention.bin
"""


def reader_oracle():
    reader = base.donor("tinybrain/tinybrain.c")
    conversions = reader[reader.index("static uint32_t bits_of("):reader.index("/* Bind the selected file.")]
    start = reader.index("static void softmax(")
    softmax = reader[start:reader.index("#if defined(TB_V8) && !defined(TB_SCALAR_ATTENTION)", start)]
    return conversions + softmax + base.donor("tinybrain/v6_fp16_attention.h")


def checks():
    # Run between the Q8 and Q4 projections to exercise both IMEM handoffs.
    code = base.source(HERE / "check.c")
    test = reader_oracle() + base.source(HERE / "check_attention.inc")
    call = "            errors += check_q8(i == 0 ? TB_PK_Q8_A12 : TB_PK_Q8_A8);"
    assert code.count(call) == 1 and code.count("int main(void)") == 1
    return code.replace("int main(void)", test + "\nint main(void)").replace(
        call, call + "\n            if (i == 0) errors += check_attention();")


def build(mode):
    if mode == "ares":
        base.ares()
        return
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD + "/obj")
    kernel = "#define TB_PK_AUDIT\n#define TB_PK_ATT_AUDIT\n" + base.source(HERE / "attention.c")
    if mode == "host":
        base.make("host", "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"
                  + kernel + "\n#undef reduce\n" + checks())
        return
    if mode != "build":
        raise ValueError(mode)
    base.mac(base.BUILD, "bash", "-ec",
             'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
             'make -f <(printf "%s\\n" "$1") "N64_INST=$2" attention',
             "attention", (HERE / "Makefile").read_text() + RULES, base.SDK,
             data=(HERE / "attention.S").read_text())
    base.make("kernels", kernel)
    base.make("check", "#define TB_PK_N64_CHECK\n" + checks())
    base.make("embed", (HERE / "embed.S").read_text() +
              '\n#define TB_PK_ATT_BIN "obj/attention.bin"\n' +
              (HERE / "attention_embed.S").read_text())
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        base.make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/" + name],
            cwd=HERE.parent / "sol5_submit_v1", text=True))
    base.make(base.ROM)
    base.make("audit")


if __name__ == "__main__":
    build(sys.argv[1])
