"""Compose the pinned native dual reader and whole-band core in memory."""
import argparse
from pathlib import Path
import runpy
import subprocess
import sys

from .plan import BYTES, CART, GRANT, build, model_layout

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
WHOLE = N64 / "tinybrain_q4_pair/spacing/bands/native"
DUAL = N64 / "tinybrain_answer_dual"


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one donor anchor: {old!r}")
    return text.replace(old, new, 1)


def manifest():
    rows = "\n".join(
        f"    {{{p.file_sector}u, {p.sectors}u, 0x{CART+p.offset:08x}u}},"
        for p in build()
    )
    return (f"enum {{ RESIDENT_GRANT_START = {GRANT[0]}, RESIDENT_GRANT_END = {GRANT[1]}, "
            f"RESIDENT_FILE_BYTES = {BYTES} }};\n"
            f"static const struct resident_span resident_map[] = {{\n{rows}\n}};\n")


def transform_transport(text):
    """Take output of the .350 transport/source transform."""
    definitions = once((HERE / "resident.inc").read_text(),
                       '#include "resident_map.inc"', manifest())
    text = once(text, "static void invalidate_dual(void)\n{",
                definitions + "\nstatic void invalidate_dual(void)\n{\n"
                "    resident_clear();\n    resident_bound = false;")
    for name in ("stage_begin(uint32_t lba", "stage_pi(void *dst"):
        old = name + ", uint32_t count, unsigned page)"
        text = once(text, old, name + ", uint32_t count, uint32_t target)")
    text = once(text, "sc_issue('s', CART + page * STAGE_SPAN, count);",
                "sc_issue('s', target, count);")
    text = once(text, "fast_transfer(dst, bytes, &fast, &clocks, CART + page * STAGE_SPAN)",
                "fast_transfer(dst, bytes, &fast, &clocks, target)")
    start = text.index("static int dual_read(")
    end = text.index("static void dual_discard(", start)
    return text[:start] + (HERE / "read.inc").read_text() + "\n" + text[end:]


def test_source():
    verifier = WHOLE / "verify.py"
    sys.path.insert(0, str(WHOLE))
    whole = runpy.run_path(str(verifier))
    core = whole["source"]("dual", True, witness=False)
    dual = runpy.run_path(str(DUAL / "run.py"))
    env = dual["donor"](True)
    raw = env["variant_source"](env["UNITS"]["answer.o"])
    impl = dual["part"](raw, "static int stage_begin", "/* This entry is called only")
    ahead = dual["fast"].blob(dual["AHEAD"], "tinybrain_answer_ahead/ahead.h")
    sectors = whole["blob"](whole["CORE"], "tinybrain/sectors.h")
    maps = ahead + dual["fast"].include("policy.h") + sectors
    _, head, layers = model_layout()
    _, layer = layers[0]
    dims = f'enum {{ H_AT={head}, ' + ", ".join(
        f"{k.upper()}_AT={layer[k]}" for k in ("q", "k", "v", "o", "attn_norm")) + " };"
    test = (HERE / "test.c").read_text()
    for marker, body in (("LAYOUT", dims), ("MAP", maps),
                         ("TRANSPORT", transform_transport(impl)), ("HOOK", dual["hook"]().replace("return tb_dual_offer(", "return trace_offer("))):
        test = once(test, f"/* {marker} */", body)
    return ("static void capture(int, float);\n#define TB_CAPTURE_LOGIT capture\n"
            + core + test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("host", "emit-transport", "emit-test"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "emit-transport":
        sys.stdout.write(transform_transport(sys.stdin.read()))
    elif args.action == "emit-test":
        sys.stdout.write(test_source())
    else:
        if not args.output:
            parser.error("host requires --output")
        subprocess.run(["clang", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                        "-Wno-unused-function", "-Wno-unknown-attributes", "-ffp-contract=off",
                        "-fno-fast-math", "-ffunction-sections", "-fdata-sections",
                        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        "-Wl,-dead_strip", "-x", "c", "-", "-lm", "-o", str(args.output)],
                       input=test_source(), text=True, check=True)
        subprocess.run([str(args.output.resolve())], check=True)


if __name__ == "__main__":
    main()
