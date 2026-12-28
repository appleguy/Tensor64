"""Stream the pinned V6C core and accepted PI support without source copies."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PI = HERE.parent / "v6_consumer_pi"
PI_PIN = "c75fc05de2c858acd420861f878965d1772845d2"
CORE_PIN = "9c5c6bfc56e4152b3b6effd525565f8f086c9d67"


def blob(pin, name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{pin}:benchmarks/n64/{name}"],
        cwd=HERE, text=True,
    )


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one pinned fragment: {old}")
    return text.replace(old,new)


def support(name):
    if (PI / "emit.py").read_text() != blob(PI_PIN,"v6_consumer_pi/emit.py"):
        raise ValueError("V6PI support emitter differs from pin")
    return subprocess.check_output(
        [sys.executable,"-B","emit.py",name],cwd=PI,text=True,
    ).replace("V6P,IMAGE,","V6H,IMAGE,")


def local(name):
    source = (HERE / name).read_text()
    return f'#line 1 "{name}"\n' + re.sub(
        '^#include "plan.h"$',lambda _: local("plan.h") + f'\n#line 2 "{name}"',
        source,flags=re.M,
    )


def core():
    source = blob(CORE_PIN,"v6_consumer_v1/consumer.c")
    source = once(source,"static void make_fixture(shape p)","static unsigned fixture_base;\n\nstatic void make_fixture(shape p)")
    for first,last in (("static void make_fixture(","static void repack("),
                       ("static void reference(","static int32_t value(")):
        i,j = source.index(first),source.index(last)
        updated = re.sub(r"(outer\(|minimum\(|wm\(|code\(p,|ws\(p,)r,",
                         r"\1r+fixture_base,",source[i:j])
        source = source[:i] + updated + source[j:]
    return source


def emit(name):
    if name == "host":
        return "#define main core_main\n" + core() + "\n#undef main\n" + local("carrier.c")
    if name == "guest":
        source = re.sub(r'^#include "sdk/.*\n',"",core(),flags=re.M)
        source = once(source,"static unsigned completed;\n","")
        source = once(source,"static trace detail[MAX_TILES];\n","")
        source = once(source,"static _Alignas(16) slot returned[MAX_TILES];\n","")
        source = once(source,"static float actual[MAX_ROWS], expected[MAX_ROWS];","static float expected[MAX_ROWS];")
        first = source.index("static void reduce(shape p,")
        last = source.index("#ifndef N64",first)
        source = source[:first] + source[last:]
        source = once(source,'__asm__ volatile ("mfc0 %0,$9"',
                      '__asm__ volatile (".set push\\n.set noreorder\\nmfc0 %0,$9\\nnop\\nnop\\nnop\\nnop\\n.set pop"')
        first = source.index("static __attribute__((noreturn)) void finish(")
        last = source.index("static void sp_dma_wait(",first)
        source = source[:first] + "static void fail(const char *) __attribute__((noreturn));\n" + source[last:]
        # The stream's Q6 loop uses the pinned DMA and FP reducer directly.
        source = source[:source.index("static __attribute__((noinline)) spans run(")]
        front = "\n".join(support("sdk/"+h) for h in
                          ("crash_recovery.h","common/t64_status.h","sc64aux.h"))
        profile = support("sdk/rsp_weight_format_bench/q8_pi_pipe_mode6.inc")
        return (front + '\n#line 1 "pinned_consumer.c"\n' + source +
                "\n#define count_read count\n#define REPORT debugf\n" + profile +
                "\n" + local("guest.c") + "\n#endif\n")
    if name == "rules":
        rules = support("rules").replace("v6_consumer_pi","v6_head_stream")
        rules = rules.replace("T64 V6 Consumer PI","T64 V6 Head Stream")
        return rules
    return support(name)


if __name__ == "__main__":
    sys.stdout.write(emit(sys.argv[1]))
