"""Build the independent signed RSP kernel with the accepted V6V transport."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
V6V = "66c998fbc74b61bd7cc716e1822b05934dc68748"
REF = "9cfa2dec9b085d2df462f38361de90f0feb2bd65"


def blob(pin, path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{pin}:benchmarks/n64/{path}"],
        cwd=HERE, text=True,
    )


def donor(command):
    for name in ("emit.py", "core.inc", "band.inc", "main.inc"):
        path = f"v6_value_q8/{name}"
        if (BENCH / path).read_text() != blob(V6V, path):
            raise ValueError(f"V6V donor changed: {path}")
    return subprocess.check_output(
        [sys.executable, "-B", "emit.py", command], cwd=BENCH / "v6_value_q8", text=True,
    )


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"Expected one V6V fragment: {old!r}")
    return src.replace(old, new)


def local(name):
    return (HERE / name).read_text()


def core():
    donor_source = donor("guest")
    sdk, body = donor_source.split("#include <stdbool.h>\n#include <stddef.h>", 1)
    body = "#include <stdbool.h>\n#include <stddef.h>" + body
    kept = body[:body.index("static float from_half(")]
    fixture = body[body.index("enum { GROUP = 32"):body.index("static void prepare(void)")]
    ref = blob(REF, "tinybrain/q8_head_dot.h")
    # Keep donor data, signed-zero inputs and V6V's sample generator.
    return sdk, "\n".join((kept, ref, fixture, local("pack.inc"))), body


def guest():
    sdk, src, body = core()
    timing = body[body.index("static inline unsigned count(void)"):body.index("int main(void)")]
    timing = timing.replace("V6V,", "V6R,")
    timing = once(timing, "payload_byte((unsigned)i,true)", "((const uint8_t *)next_packet)[i]")
    timing = once(timing, 'static void fail(const char *why)\n{',
                  'static void fail(const char *why)\n{\n    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;')
    return "\n".join((sdk, "#include <rsp.h>", src, local("next.inc"), timing, local("guest.inc")))


def host():
    _, src, _ = core()
    return "\n".join((src, local("next.inc"), local("host.inc")))


def rules():
    source = donor("rules").replace("v6_value_q8", "v6_value_rsp").replace("T64 V6 Q8 Value", "T64 V6 Value RSP")
    source = source.replace("q4 q6", "value_ucode")
    return once(source, "obj/guest.o obj/sc64aux.o", "obj/guest.o obj/embed.o obj/sc64aux.o")


if __name__ == "__main__":
    command = sys.argv[1]
    if command in ("guest", "host", "rules"):
        output = {"guest": guest, "host": host, "rules": rules}[command]()
    elif command == "embed":
        output = '''
.section .rodata
.balign 16
.global code_start,code_end
code_start: .incbin "obj/value_ucode.bin"
code_end:
'''
    else:
        output = donor(command)
    print(output)
