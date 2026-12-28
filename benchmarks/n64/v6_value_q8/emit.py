"""Extract immutable V8 value arithmetic and V6B transport for the CPU test."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
TINY = "47c2b0cf2fec640a37727143a5a9f2f576feb8d3"
BANK = "c6718b86a5721a2634084c1a16d39c738e448d79"
BODY = "c5fa94d16ba2284f2d204f8fd992634b5f4ec1bf"
COUNT = "8e8f8e8de95de2f7108ef13ee84cef6477397c1e"
STREAM = "3b199b971ffd6a2e25cef732400bac8a380ecebc"


def blob(pin, path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{pin}:benchmarks/n64/{path}"],
        cwd=HERE, text=True,
    )


def body(command):
    name = "v6_body_scale/emit.py"
    if (BENCH/name).read_text() != blob(BODY,name):
        raise ValueError(f"{name} differs from its pin")
    return subprocess.check_output([sys.executable, "-B", "emit.py", command],
                                   cwd=BENCH/"v6_body_scale", text=True).replace("V6D,", "V6V,")


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"expected one accepted source fragment: {old!r}")
    return s.replace(old, new)


def section(s, begin, end):
    start = s.index(begin)
    return s[start:s.index(end,start)]


def local(name):
    return (HERE/name).read_text()


def common():
    tiny = blob(TINY,"tinybrain/tinybrain.c")
    bits = section(tiny,"static float from_bits(","/* Round to nearest")
    half = section(tiny,"static inline float scale_of(","#ifdef TB_V8")
    dot = section(tiny,"static float dot(","struct matvec")
    common = local("core.inc")
    begin = common.index("static inline float dot_table(")
    table = "\n".join(
        "    " + ", ".join(f"{i - (256 if i >= 128 else 0)}.0f" for i in range(k,k+16)) + ","
        for k in range(0,256,16)
    )
    include = (
        "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
        "#include <math.h>\n#include <stdio.h>\n#include <string.h>\n"
    )
    return (include + bits + half + common[:begin] + dot +
            "\nstatic _Alignas(64) const float byte_float[256] = {\n" + table +
            "\n};\n" + common[begin:] + local("band.inc"))


def guest():
    sdk = "\n".join(body("sdk/" + h) for h in ("crash_recovery.h", "common/t64_status.h", "sc64aux.h"))
    stamp = blob(COUNT,"v6_consumer_count/count.h").split("typedef struct { unsigned raw, early",1)[0]
    count = section(blob(STREAM,"v6_consumer_stream/guest.inc"),
                    "static inline unsigned count(","static __attribute__((noreturn)) void finish")
    tr = blob(BANK,"v6_bank_pi/guest.inc").split("static bool one_case",1)[0].replace("V6B,", "V6V,")
    tr = once(tr,"    endpoints sp;\n","")
    tr = once(tr,"static uint8_t expected_packet[CAPACITY];","static void fail(const char *) __attribute__((noreturn));")
    tr = once(tr,"    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;\n","")
    tr = once(tr,"expected_packet[i]","payload_byte((unsigned)i,true)")
    tr = once(tr,"observation measure(shape p, const placement *m,\n                                                             unsigned k, unsigned bytes)",
              "observation measure(void (*project)(void), unsigned bytes)")
    tr = once(tr,"(bytes && !valid_geometry(k,bytes))","(bytes && bytes != PAYLOAD)")
    tr = once(tr,"CART+source_addr(k)","CART+ASSET")
    tr = once(tr,"c.sp = sweep(p,m);","project();")
    return ("\n#include <libdragon.h>\n" + sdk + "\n" + common() + count +
            "\n#define count_read count\n#define REPORT debugf\n" +
            body("sdk/rsp_weight_format_bench/q8_pi_pipe_mode6.inc") + stamp + tr + local("main.inc"))


def rules():
    s = body("rules").replace("v6_body_scale", "v6_value_q8").replace("T64 V6 Body Scale", "T64 V6 Q8 Value")
    return once(s,"obj/guest.o obj/embed.o obj/sc64aux.o","obj/guest.o obj/sc64aux.o")


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "guest":
        output = guest()
    elif name == "host":
        output = common() + local("host.inc")
    elif name == "rules":
        output = rules()
    elif name == "driver":
        output = body("driver").replace("v6-body-scale-20261227","v6-value-q8-20261227")
        output = output.replace("body_scale_host","value_q8_host").replace("v6_body_scale","v6_value_q8")
        output = once(output,'build q4 <"$layout/affine/rsp_affine.S"\n',"")
        output = once(output,"python3 -B emit.py embed | build embed\n","")
    else:
        output = body(name)
    print(output)
