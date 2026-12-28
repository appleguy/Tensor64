"""Build two exact four-code decode variants with the pinned V6U fixture."""
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_value_multi"
PIN = "88267b6e2"
PLAN = "ti/ci/hi/ta/ca/ha/ha/ca/ta/hi/ci/ti"


def donor(kind):
    for file in ("emit.py", "multi.inc"):
        source = subprocess.check_output(
            ["git", "show", f"{PIN}:benchmarks/n64/v6_value_multi/{file}"], cwd=HERE)
        if (DONOR / file).read_bytes() != source:
            raise ValueError(f"changed donor: {file}")
    spec = importlib.util.spec_from_file_location("value_multi", DONOR / "emit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.emit(kind)


def hand_step():
    """Stage two weights and one activation for each lane."""
    ops = []
    for lane in range(4):
        offset = 4 * lane
        ops.extend([
            f"lbu %[u],{lane}(%[w0])",
            f"lbu %[v],{lane}(%[w1])",
            f"lwc1 %[x],{offset}(%[in])",
            "sll %[u],%[u],2",
            "sll %[v],%[v],2",
            "addu %[u],%[u],%[lut]",
            "addu %[v],%[v],%[lut]",
            "lwc1 %[y],0(%[u])",
            "lwc1 %[z],0(%[v])",
            "mul.s %[y],%[x],%[y]",
            "mul.s %[z],%[x],%[z]",
            f"add.s %[a{lane}],%[a{lane}],%[y]",
            f"add.s %[b{lane}],%[b{lane}],%[z]",
        ])
    asm = "\n".join(f'                "{op}\\n\\t"' for op in ops)
    return """
#if defined(__mips__)
            uintptr_t u, v;
            float x, y, z;
            __asm__ volatile(
                ".set push\\n\\t.set noreorder\\n\\t"
""" + asm + """
                ".set pop\\n\\t"
                : [a0] "+&f"(a0), [a1] "+&f"(a1), [a2] "+&f"(a2), [a3] "+&f"(a3),
                  [b0] "+&f"(b0), [b1] "+&f"(b1), [b2] "+&f"(b2), [b3] "+&f"(b3),
                  [u] "=&r"(u), [v] "=&r"(v), [x] "=&f"(x), [y] "=&f"(y), [z] "=&f"(z)
                : [w0] "r"(w0+2+j), [w1] "r"(w1+2+j), [in] "r"(x0+i+j),
                  [lut] "r"(byte_float)
                : "memory");
#else
"""


def emit(kind):
    donor_module, src = donor(kind)
    if kind not in ("guest", "host"):
        return src.replace("v6-value-multi-cache-20261228", "v6-value-decode-20261228").replace(
            "v6_value_multi", "v6_value_decode").replace("value_multi_host", "value_decode_host")
    start = src.index("static inline void decode_pair")
    end = src.index("static inline void prefill_pair", start)
    pair = src[start:end]
    first = pair.index("            const float v4")
    last = pair.index("        }", first)
    pair = (pair[:first] + pair[last:]).replace("j += 8", "j += 4")
    first = pair.index("            const float v0")
    last = pair.index("        }", first)
    hand = pair[:first] + hand_step() + pair[first:last] + "#endif\n" + pair[last:]
    src = src[:start] + pair + hand.replace("decode_pair(", "hand_pair(") + src[src.index("static float expected2", end):]
    begin = src.index("static void __attribute__((noinline)) project_serial")
    end = src.index("static checks verify_pair", begin)
    wrapper = src[src.index("static void __attribute__((noinline)) project_decode"):begin]
    src = src[:begin] + wrapper.replace("project_decode", "project_hand").replace(
        "decode_pair(", "hand_pair(") + """
static void (*const projects[])(void) = { project_table, project_decode, project_hand };

static inline __attribute__((unused)) unsigned impl_index(char impl)
{
    return impl == 't' ? 0 : impl == 'c' ? 1 : 2;
}

""" + src[end:]
    src = src.replace("CASES = 16", "CASES = 12").replace("cases=16", "cases=12")
    src = src.replace('"tdtddtdtsmsmmsms"', '"tchtchhcthct"')
    src = src.replace('"iiaaaaiiiiaaaaii"', '"iiiaaaaaaiii"')
    src = src.replace(donor_module.PLAN, PLAN)
    src = src.replace("verify_pair(i >= 8)", "verify_pair(false)").replace("i >= 8 ? 128u : 64u", "64u")
    src = src.replace("k<4", "k<3").replace("const bool paired = k >= 2;", "const bool paired = false;")
    return src.replace("V6U,", "V6Z,").replace("v6multi28", "v6dec28").replace(
        "v6_value_multi", "v6_value_decode").replace("methods=4,logits=384", "methods=3,logits=192")


if __name__ == "__main__":
    print(emit(sys.argv[1]))
