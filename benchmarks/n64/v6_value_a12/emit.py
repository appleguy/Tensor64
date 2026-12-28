"""Compose A12 directly over the immutable V6R build and measurement."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "v6_value_rsp"
PIN = "bdf68e12ddedf630a4cf638932140ec3ffd5d1f5"
FILES = ("emit.py", "pack.inc", "next.inc", "guest.inc", "host.inc", "rsp.S", "build.sh")


def blob(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{PIN}:benchmarks/n64/v6_value_rsp/{name}"],
        cwd=HERE, text=True,
    )


def validate_donor():
    for name in FILES:
        if (BASE / name).read_text() != blob(name):
            raise ValueError(f"V6R {name} differs from its pin")


def donor(command):
    return subprocess.check_output(
        [sys.executable, "-B", "emit.py", command], cwd=BASE, text=True,
    )


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"Expected one V6R span: {old!r}")
    return src.replace(old, new)


def local(name):
    return (HERE / name).read_text()


def a12(src):
    start = src.index("/* x has 768 finite values.")
    end = src.index("#endif", start)
    # Keep the exact pinned weight-scale decoder. Replace the A8-specific
    # quantizer and native reference with independent A12 versions.
    src = src[:start] + src[end:]
    src = once(src, "static _Alignas(64) int8_t codes[COLS];",
               "static int16_t reference_codes[COLS/GROUP][GROUP];")
    start = src.index("static void prepare_activation(void)")
    end = src.index("static void reference(void)", start)
    src = src[:start] + local("a12.inc") + "\n" + src[end:]
    src = once(src, "    for (unsigned r = 0; r < ROWS; ++r) {\n        const uint8_t *row",
               "    prepare_reference();\n    for (unsigned r = 0; r < ROWS; ++r) {\n        const uint8_t *row")
    src = once(src, "expected[r] = q8_head_dot(row,codes,scales);",
               "expected[r] = reference_dot(row);")
    src = once(src, "*codes[g*GROUP+c]", "*reference_codes[g][c]")
    src = once(src, "    for (unsigned i = 0; i < COLS; ++i) {\n        c.inputs",
               "    for (unsigned g = 0; g < COLS/GROUP; ++g)\n"
               "        c.inputs += bits_of(scales[g]) != bits_of(reference_scales[g]);\n"
               "    for (unsigned i = 0; i < COLS; ++i) {\n        c.inputs")
    return once(src, "!= codes[i];", "!= reference_codes[i/GROUP][i%GROUP];")


def host_check(src):
    src = once(src, "oracle_dots[1][0] != 520192 || oracle_dots[1][1] != -516128",
               "oracle_dots[1][0] != 8384512 || oracle_dots[1][1] != -8319008")
    src = once(src, "oracle_dots[2][0] != -520192", "oracle_dots[2][0] != -8384512")
    src = once(src, "if (codes[i] != 0)", "if (activation[0][0][i] != 0)")
    src = once(src, "int main(int argc, char **argv)", local("host_check.inc") +
               "\nint main(int argc, char **argv)")
    return once(src, "    for (fixture = 0; fixture < 2; ++fixture) {",
                "    if (!host_quantizer())\n        return 6;\n"
                "    for (fixture = 0; fixture < 2; ++fixture) {")


def build():
    src = blob("build.sh").split("\n", 1)[1]
    src = once(src, "cd \"$(dirname \"$0\")\"\n", "")
    src = once(src, "build value_ucode <rsp.S", "build value_ucode <../v6_value_rsp/rsp.S")
    src = once(src, " && zhash v6_value_rsp.z64'",
               " && zhash v6_value_rsp.z64 obj/value_ucode.bin obj/carrier.bin'")
    return src.replace("v6-value-rsp-20261228", "v6-value-a12-20261228")


if __name__ == "__main__":
    name = sys.argv[1]
    validate_donor()
    if name in ("host", "guest"):
        result = a12(donor(name))
        if name == "host":
            result = host_check(result)
    elif name == "receipt-check":
        result = blob("check_receipt.py")
    elif name == "build":
        result = build()
    else:
        result = donor(name)
    result = (result.replace("V6R,", "V6A,").replace("v6vrsp28", "v6a12val")
              .replace("v6_value_rsp", "v6_value_a12").replace("value_rsp_host", "value_a12_host")
              .replace("V6 RSP value", "V6 A12 value").replace("T64 V6 Value RSP", "T64 V6 Value A12"))
    if name == "build":
        result = once(result, "build value_ucode <../v6_value_a12/rsp.S",
                      "build value_ucode <../v6_value_rsp/rsp.S")
    print(result)
