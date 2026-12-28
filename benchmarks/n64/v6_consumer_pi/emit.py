"""Compile the pinned V6C pipeline as a lean one-matrix consumer."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CONSUMER = "9c5c6bfc56e4152b3b6effd525565f8f086c9d67"
CROSS = "1c510356b581c15e9ce79201d26780b0c6a3cd3e"
CROSS_DIR = HERE.parent / "sc64_joint_service/placement/crossing"


def pinned(ref, name):
    return subprocess.check_output(["git", "cat-file", "blob", f"{ref}:benchmarks/n64/{name}"],
                                   cwd=HERE, text=True)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"ambiguous pin fragment {old}")
    return text.replace(old, new)


def cross(name):
    if (CROSS_DIR / "emit.py").read_text() != pinned(
            CROSS, "sc64_joint_service/placement/crossing/emit.py"):
        raise ValueError("cross27 emitter differs from pin")
    return subprocess.check_output([sys.executable, "-B", "emit.py", name],
                                   cwd=CROSS_DIR, text=True)


def source():
    return replace_once(pinned(CONSUMER, "v6_consumer_v1/consumer.c"),
                        '{"gup4",64,3,2,false}', '{"gate4",64,3,1,false}')


def emit(name):
    if name == "consumer_host":
        return replace_once(source(), "raw=1536,logits=384", "raw=1152,logits=320")
    if name == "rules":
        text = pinned(CONSUMER, "v6_consumer_v1/Makefile").replace("v6_consumer_v1", "v6_consumer_pi")
        text = text.replace("T64 V6 Consumer", "T64 V6 Consumer PI")
        text = replace_once(text, "--align 8 $<.sym", "--align 8 $<.sym --align 524288 obj/carrier.bin")
        return (text.replace("obj/consumer_host", "obj/$(HOST_TEST)")
                .replace("host.log", "$(HOST_TEST).log")
                .replace("host:", "HOST_TEST ?= host_consumer\nhost:"))
    if name == "embed":
        return pinned(CONSUMER, "v6_consumer_v1/embed.S")
    if name.startswith("sdk/"):
        return cross(name).replace("CROSS,IMAGE,", "V6P,IMAGE,").replace("Q8PIPE,IMAGE,", "V6P,IMAGE,")
    if name == "guest":
        core = source()
        core = re.sub(r'^#include "sdk/.*\n', '', core, flags=re.M)
        core = replace_once(core, "static unsigned completed;\n", "")
        start = core.index("static __attribute__((noreturn)) void finish(")
        end = core.index("static void sp_dma_wait(",start)
        core = core[:start] + "static void fail(const char *) __attribute__((noreturn));\n" + core[end:]
        core = core[:core.rindex("int main(void)")]
        front = "".join(emit("sdk/"+h) + "\n" for h in (
            "crash_recovery.h", "common/t64_status.h", "sc64aux.h",
        ))
        profile = emit("sdk/rsp_weight_format_bench/q8_pi_pipe_mode6.inc")
        return (front + '\n#line 1 "paired_core.c"\n' + core +
                "\n#define count_read count\n#define REPORT debugf\n" + profile +
                "\n" + emit("guest.c") + "\n#endif\n")
    raw = (HERE / name).read_text()
    return f'#line 1 "{name}"\n' + re.sub(
        r'^#include "([^"]+)"', lambda m: emit(m[1]), raw, flags=re.M,
    )


if __name__ == "__main__":
    sys.stdout.write(emit(sys.argv[1]))
