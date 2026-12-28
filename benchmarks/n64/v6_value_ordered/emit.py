"""Build exact V6Z controls, a padded multiply schedule, and signed conversion."""
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_value_decode"
PIN = "c38bf905b"
PLAN = "ti/ci/si/ni/ta/ca/sa/na/na/sa/ca/ta/ni/si/ci/ti"


def emit(kind):
    donor_file = DONOR / "emit.py"
    pinned = subprocess.check_output(
        ["git", "show", f"{PIN}:benchmarks/n64/v6_value_decode/emit.py"], cwd=HERE)
    if donor_file.read_bytes() != pinned:
        raise ValueError("changed decode donor")
    spec = importlib.util.spec_from_file_location("value_decode", donor_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    src = module.emit(kind)
    if kind not in ("guest", "host"):
        return src.replace("v6-value-decode-20261228", "v6-value-ordered-20261228").replace(
            "v6_value_decode", "v6_value_ordered").replace("value_decode_host", "value_ordered_host")

    start = src.index("static inline void decode_pair(")
    stop = src.index("static inline void hand_pair(", start)
    conversion = src[start:stop].replace("decode_pair(", "convert_pair(")
    import re
    conversion, count = re.subn(r"byte_float\[(w[01])\[([^\]]+)\]\]", r"(float)(int8_t)\1[\2]", conversion)
    if count != 8:
        raise ValueError("expected eight explicit weight conversions")
    src = src[:stop] + conversion + src[stop:]
    for reg in ("y", "z"):
        op = f"mul.s %[{reg}],%[x],%[{reg}]\\n\\t"
        if src.count(op) != 4:
            raise ValueError("unexpected handwritten multiply count")
        src = src.replace(op, op + "nop\\n\\tnop\\n\\t")

    start = src.index("static void __attribute__((noinline)) project_hand")
    stop = src.index("static void (*const projects[])(void)", start)
    src = src[:stop] + src[start:stop].replace("project_hand(", "project_convert(").replace(
        "hand_pair(", "convert_pair(") + src[stop:]
    return (src.replace("project_table, project_decode, project_hand",
                        "project_table, project_decode, project_hand, project_convert")
               .replace("impl == 'c' ? 1 : 2", "impl == 'c' ? 1 : impl == 's' ? 2 : 3")
               .replace("CASES = 12", "CASES = 16").replace("cases=12", "cases=16")
               .replace('"tchtchhcthct"', '"tcsntcsnnsctnsct"')
               .replace('"iiiaaaaaaiii"', '"iiiiaaaaaaaaiiii"')
               .replace(module.PLAN, PLAN)
               .replace("k<3", "k<4").replace("methods=3,logits=192", "methods=4,logits=256")
               .replace("V6Z,", "V6Y,").replace("v6dec28", "v6ord28")
               .replace("v6_value_decode", "v6_value_ordered"))


if __name__ == "__main__":
    print(emit(sys.argv[1]))
