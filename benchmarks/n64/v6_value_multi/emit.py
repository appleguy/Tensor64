"""Exact paired value projection with the accepted V6V transport."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_value_q8"
PIN = "66c998fbc74b61bd7cc716e1822b05934dc68748"


def donor(kind):
    for name in ("emit.py", "core.inc", "band.inc", "main.inc", "host.inc"):
        pinned = subprocess.check_output(
            ["git", "show", f"{PIN}:benchmarks/n64/v6_value_q8/{name}"], cwd=HERE)
        if (DONOR / name).read_bytes() != pinned:
            raise ValueError(f"donor changed: {name}")
    return subprocess.check_output([sys.executable, "-B", "emit.py", kind], cwd=DONOR, text=True)


def pair(name, shared_weights):
    unused = "(void)w1;" if shared_weights else "(void)x1;"
    lines = []
    for j in range(8):
        lane = j % 4
        if shared_weights:
            lines.append(f"            const float q{j} = byte_float[w0[2+j+{j}]];")
            lines.append(f"            a{lane} += x0[i+j+{j}]*q{j};")
            lines.append(f"            b{lane} += x1[i+j+{j}]*q{j};")
        else:
            lines.append(f"            const float v{j} = x0[i+j+{j}];")
            lines.append(f"            a{lane} += v{j}*byte_float[w0[2+j+{j}]];")
            lines.append(f"            b{lane} += v{j}*byte_float[w1[2+j+{j}]];")
    return f"""
static inline void {name}(const uint8_t *w0, const uint8_t *w1,
                          const float *x0, const float *x1, float *out0, float *out1)
{{
    {unused}
    float sum0 = 0, sum1 = 0;
    for (unsigned i = 0; i < COLS; i += GROUP, w0 += BLOCK, w1 += BLOCK) {{
        float a0=0, a1=0, a2=0, a3=0, b0=0, b1=0, b2=0, b3=0;
        for (unsigned j = 0; j < GROUP; j += 8) {{
{chr(10).join(lines)}
        }}
        const float scale = scale_of(w0);
        sum0 += ((a0+a1)+(a2+a3))*scale;
        sum1 += ((b0+b1)+(b2+b3))*{"scale" if shared_weights else "scale_of(w1)"};
    }}
    *out0 = sum0;
    *out1 = sum1;
}}
"""


PLAN = "ti/di/ta/da/da/ta/di/ti/si/mi/sa/ma/ma/sa/mi/si"


def emit(kind):
    src = donor(kind)
    if kind not in ("guest", "host"):
        return src.replace("v6-value-q8-20261227", "v6-value-multi-cache-20261228").replace(
            "v6_value_q8", "v6_value_multi").replace("value_q8_host", "value_multi_host")
    src = src.replace("static _Alignas(64) output_vector output;", "", 1)
    src = src.replace("static _Alignas(64) input_vector input;", """
static _Alignas(64) struct {
    input_vector first;
    float lookup[256];
    input_vector second;
    output_vector first_output, second_output;
} activation_pair;
_Static_assert(offsetof(__typeof__(activation_pair),second) == 4224,"activation cache spacing");
#define input activation_pair.first
#define input2 activation_pair.second
#define output activation_pair.first_output
#define output2 activation_pair.second_output
#define byte_float activation_pair.lookup
""", 1)
    lo = src.index("static _Alignas(64) const float byte_float[256]")
    hi = src.index("\n};", lo) + len("\n};")
    src = src[:lo] + src[hi:]
    src = src.replace("int main(", """static void prepare_lookup(void)
{
    for (unsigned i=0; i<256; ++i)
        byte_float[i] = (float)((int)i - (i >= 128 ? 256 : 0));
}

int main(""", 1)
    src = src.replace("    prepare();", "    prepare_lookup();\n    prepare();")
    src = src.replace("    for (unsigned i = 0; i < 256;", "    prepare_lookup();\n    for (unsigned i = 0; i < 256;", 1) if kind == "host" else src
    src = src.replace("static inline float dot_table(",
                      "static inline __attribute__((always_inline)) float dot_table(", 1)
    anchor = "int main("
    src = src.replace(anchor, pair("decode_pair", False) + pair("prefill_pair", True) +
                      (HERE / "multi.inc").read_text() + "\n" + anchor, 1)
    if kind == "host":
        return src.replace("    printf(\"V6V,HOST", """    prepare_pair();
    for (unsigned k=0; k<4; ++k) {
        const bool paired = k >= 2;
        memset(&output,0xa5,sizeof output);
        reset_pair();
        projects[k]();
        checks c = verify_pair(paired);
        if (c.logits || c.guards || c.inputs)
            return 5;
    }
    puts("V6U,HOST,methods=4,logits=384,ok=1");
    printf("V6V,HOST""")
    return (src.replace('"cttccttc"', '"tdtddtdtsmsmmsms"')
               .replace('"iiaaaaii"', '"iiaaaaiiiiaaaaii"')
               .replace("i%8", "i")
               .replace("impl == 'c' ? project_scalar : project_table", "projects[impl_index(impl)]")
               .replace("    reference();", "    reference();\n    prepare_pair();")
               .replace("        open_profile();", """        reset_pair();
        data_cache_hit_writeback_invalidate(&input2,sizeof input2);
        data_cache_hit_writeback_invalidate(&output2,sizeof output2);
        open_profile();""")
               .replace("        const checks c = verify();", "        const checks c = verify_pair(i >= 8);")
               .replace("logits=64,logit_bad=", "logits=%u,logit_bad=")
               .replace("i,c.logits,c.guards", "i,i >= 8 ? 128u : 64u,c.logits,c.guards")
               .replace("ci/ti/ta/ca/ca/ta/ti/ci,repeats=2", PLAN+",repeats=1")
               .replace("data_cache_hit_invalidate((void *)byte_float,",
                        "data_cache_hit_writeback_invalidate((void *)byte_float,")
               .replace("V6V,", "V6U,").replace("v6val27", "v6multi28")
               .replace("v6_value_q8", "v6_value_multi"))


if __name__ == "__main__":
    print(emit(sys.argv[1]))
