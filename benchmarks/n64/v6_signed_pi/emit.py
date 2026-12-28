"""Compose the pinned V6Q arithmetic and V6B timing in memory."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
Q = "2953325041a116e5c6c738cdfc412540225fc879"
B = "c6718b86a5721a2634084c1a16d39c738e448d79"
COUNT = "8e8f8e8de95de2f7108ef13ee84cef6477397c1e"


def blob(pin, path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{pin}:benchmarks/n64/{path}"],
        cwd=HERE, text=True,
    )


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Ambiguous pinned fragment: {old}")
    return source.replace(old, new)


def original(pin, directory, files, command):
    for file in files:
        path = f"{directory}/{file}"
        if (BENCH / path).read_text() != blob(pin, path):
            raise ValueError(f"{path} differs from its pin")
    return subprocess.check_output(
        [sys.executable, "-B", "emit.py", command], cwd=BENCH / directory, text=True,
    )


def bank(command):
    return original(B, "v6_bank_pi", ("emit.py",), command).replace("V6B,", "V6X,")


def signed(command):
    if (BENCH / "common/t64_q6_scale.h").read_text() != blob(Q, "common/t64_q6_scale.h"):
        raise ValueError("Q6 scale helper differs from its pin")
    if command == "header-test":
        assert (BENCH / "common/test_t64_q6_scale.c").read_text() == blob(
            Q, "common/test_t64_q6_scale.c"
        )
    return original(
        Q, "v6_scale_real",
        ("emit.py", "driver.inc", "layout.inc", "fixture.inc", "host.inc", "reducer.inc"),
        command,
    )


def core():
    source = signed("guest")
    source = once(source, "static uint32_t pattern(unsigned row",
                  "static uint32_t fixture_salt;\n\nstatic uint32_t pattern(unsigned row")
    return once(source, "(j + 7)*0x9e3779b9u ^ salt;",
                "(j + 7)*0x9e3779b9u ^ salt ^ fixture_salt;")


def timing():
    source = blob(B, "v6_bank_pi/guest.inc").split("int main(void)", 1)[0]
    source = source.replace("V6B,", "V6X,")
    source = once(source, "unsigned packed_size, uint32_t before)",
                  "unsigned packed_size, uint32_t before, const char *scale)")
    source = once(source, "unsigned bytes = arm == 'a' ? lengths[k] : 0;",
                  "unsigned bytes = arm == 'a' ? layouts[k].bytes : 0;\n    unsigned setup_start = count();")
    source = once(source, """submit(CONST_AT,p.q6 ? q6_const : q4_const,p.q6 ? sizeof q6_const : sizeof q4_const,false);
    wait_sp(DMA_FLAGS,0);
    open_profile();""", """submit(CONST_AT,q6_const,sizeof q6_const,false);
    wait_sp(DMA_FLAGS,0);
    unsigned setup = count()-setup_start;
    open_profile();""")
    source = once(source, "shape=%s,bank=%c,arm=", "shape=%s,scale=%s,bank=%c,arm=")
    source = once(source, "bytes=%u,issue=%u", "bytes=%u,setup=%u,issue=%u")
    source = once(source, "completed,p.name,m->banks", "completed,p.name,scale,m->banks")
    source = once(source, "j != 0,tiles,bytes,", "j != 0,tiles,bytes,setup,")
    source = once(source, "tail_start=%u,work_end=", "tail_start=%u,sp_end=%u,work_end=")
    source = once(source, "c.sp.tail_start,r.tail_start", "c.sp.tail_start,c.sp.end,r.tail_start")
    source = once(source, "id=%u,len=%u,len_end=", "id=%u,wr_len=%u,len=%u,len_end=")
    return once(source, "completed,c.len,c.len_end", "completed,bytes ? bytes-1 : 0,c.len,c.len_end")


def guest():
    source = core()
    start = source.index("static __attribute__((noreturn)) void finish(")
    stop = source.index("static __attribute__((noinline)) void wait_slow", start)
    source = (source[:start] + "static void fail(const char *) __attribute__((noreturn));\n" +
              source[stop:source.index("static void log_dmem(")])
    sdk = "\n".join(bank("sdk/" + f) for f in ("crash_recovery.h", "common/t64_status.h", "sc64aux.h"))
    profile = bank("sdk/rsp_weight_format_bench/q8_pi_pipe_mode6.inc")
    stamps = blob(COUNT, "v6_consumer_count/count.h").split(
        "typedef struct { unsigned raw, early", 1
    )[0]
    return "\n".join((sdk, source, "#define count_read count\n#define REPORT debugf",
                      profile, stamps, local("plan.h"), timing(), local("guest.inc"), "#endif"))


def local(name):
    return (HERE / name).read_text()


def host():
    return "\n".join(("#define main core_main", core().split("\n#else\n", 1)[0],
                      "#endif\n#undef main", local("plan.h"), local("host.inc")))


def rules():
    source = bank("rules").replace("v6_bank_pi", "v6_signed_pi").replace("T64 V6 Bank PI", "T64 V6 Signed PI")
    source = once(source, "q4 q6:\n", "q6:\n")
    return source + """
header-test:
	cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
	    -fno-sanitize-recover=all -fno-fast-math -ffp-contract=off -x c - -o obj/scale_header
	obj/scale_header
"""


if __name__ == "__main__":
    name = sys.argv[1]
    if name in ("guest", "host", "rules"):
        output = {"guest": guest, "host": host, "rules": rules}[name]()
    elif name in ("header-test", "embed.S"):
        output = signed(name)
    else:
        output = bank(name)
    print(output)
