"""Compose the accepted Q4 bank guest with the .141 checkpoint contract."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BANK = "v6_bank_pi"
BANK_PIN = "c6718b86a5721a2634084c1a16d39c738e448d79"
SPLIT = "v6_split_checkpoint"
SPLIT_PIN = "2ae9edec88fec8178ea6cf47e01f886cf1f57769"


def original(directory, pin, file):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{pin}:benchmarks/n64/{directory}/{file}"],
        cwd=HERE, text=True,
    )


def bank(kind):
    path = HERE.parent / BANK
    for file in ("emit.py", "guest.inc", "geometry.h", "carrier.inc"):
        if (path / file).read_text() != original(BANK, BANK_PIN, file):
            raise ValueError(f"{BANK}/{file} differs from its pin")
    return subprocess.check_output([sys.executable, "-B", "emit.py", kind], cwd=path, text=True)


def local(name):
    return f'\n#line 1 "{name}"\n' + (HERE / name).read_text() + "\n"


def section(source, first, last):
    start = source.index(first)
    return source[start:source.index(last, start)]


def guest():
    source = bank("guest")
    core = source[:source.index("typedef struct { unsigned start, work_start")]
    profile = section(source, "static pipe_profile profile;", "static bool reserve_destination(")
    profile = profile.replace("static uint8_t expected_packet[CAPACITY];\n","")
    profile += section(source, "static void emit_profile(", "static bool one_case(")
    # KSEG0 physical owner for the current band. Stock SP DMAs and both
    # scale reducers read that owner. Every other packed use remains a fixture.
    core = core.replace("static _Alignas(16) slot returned[MAX_TILES];",
                        "static _Alignas(16) slot returned[MAX_TILES];\n"
                        "static const tile4 *gate_packet;")
    core = core.replace("static float actual[MAX_ROWS], expected[MAX_ROWS];",
                        "static _Alignas(64) struct { uint8_t before[64]; "
                        "float words[MAX_ROWS]; uint8_t after[64]; } guarded_result;\n"
                        "#define actual guarded_result.words\n"
                        "static float expected[MAX_ROWS];")
    for field in ("packed.q4[ix].halves", "packed.q4[tile].bytes", "packed.q4[next].bytes"):
        if core.count(field) != 1:
            raise ValueError(f"unexpected Q4 owner site {field}")
        core = core.replace(field, field.replace("packed.q4", "gate_packet"))
    checkpoint = original(SPLIT,SPLIT_PIN,"guest.inc")
    terminal_wait = section(checkpoint, "static unsigned wait_pi(", "static inline void retire(")
    return (core + local("plan.h") + profile + terminal_wait + local("guest.inc") + "\n#endif\n").replace(
        "V6B,", "V6G48,"
    )


def host():
    src = bank("host")
    return src[:src.index("enum {\n    PI_PAGE =")] + local("plan.h") + local("host.inc")


def emit(name):
    if name == "guest":
        return guest()
    if name == "host":
        return host()
    if name == "rules":
        return bank("rules").replace("v6_bank_pi", "v6_gate48").replace(
            "T64 V6 Bank PI", "T64 V6 Gate48").replace(
            "-Wall -Wextra -Werror", "-Wall -Wextra -Werror -Wno-unused-function")
    if name == "embed":
        return '.section .rodata\n.balign 16\n.global q4_start,q4_end\nq4_start: .incbin "obj/q4.bin"\nq4_end:\n'
    return bank(name)


if __name__ == "__main__":
    print(emit(sys.argv[1]), end="")
