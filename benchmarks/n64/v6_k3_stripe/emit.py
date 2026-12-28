"""Assemble the matched guest from the accepted V6D and V6VB arithmetic."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONORS = {
    "v6_body_scale": ("c5fa94d16ba2284f2d204f8fd992634b5f4ec1bf",
                      ("emit.py", "fixture.inc", "scales.inc", "reduce.inc")),
    "v6_value_block": ("3ee7cd571f3bd4e3c858aba11129d7890d85d45c",
                       ("emit.py", "project.inc", "layout.inc")),
}


def donor(name, kind):
    pin, files = DONORS[name]
    directory = HERE.parent / name
    for file in files:
        pinned = subprocess.check_output(
            ["git", "show", f"{pin}:benchmarks/n64/{name}/{file}"], cwd=HERE)
        if (directory / file).read_bytes() != pinned:
            raise ValueError(f"{name}/{file} differs from {pin}")
    return subprocess.check_output([sys.executable, "-B", "emit.py", kind],
                                   cwd=directory, text=True)


def between(source, begin, end):
    start = source.index(begin)
    return source[start:source.index(end, start)]


def local(name):
    return f'\n#line 1 "{name}"\n' + (HERE / name).read_text() + "\n"


def value_code():
    v = donor("v6_value_block", "guest")
    constants = between(v, "enum { GROUP = ", "typedef struct {")
    constants = constants[:constants.index(", GUARD")] + ", STRIPE = 32, GROUPS = 24 };\n"
    decode = between(v, "static inline float scale_of", "enum { GROUP")
    # Use V6VB's own decoder rather than assuming its edge behavior.
    v_half = between(v, "static float from_half", "static inline float scale_of")
    decode = v_half + decode
    return (constants + decode + between(v, "static uint32_t sample(", "static float input_word(")
            + between(v, "static unsigned block_offset(", "/* Generate the exact bytes")
            + between(v, "static float oracle_scale(", "static float dot(")
            + local("value.inc")
            + between(v, "static inline void add_block_pair(", "static float expected2[ROWS];")
            + local("project.inc"))


def emit(kind):
    body = donor("v6_body_scale", "guest" if kind == "guest" else kind)
    if kind == "host":
        # Retain the native integer model and fixture generator.
        body = body[:body.index("static int carrier(void)")]
        return body + value_code() + local("fixture.inc") + local("host.inc")
    if kind == "guest":
        # Only the weights and output owner move. Keep the store, DMA, scales,
        # accumulation and stock V6D scheduling instructions.
        sp = body[:body.index("typedef struct { unsigned start, work_start")]
        sp = sp.replace("static _Alignas(16) slot returned[MAX_TILES];",
                        "static _Alignas(16) slot slots[2][MAX_TILES];\nstatic slot *returned;\n"
                        "static const tile4 *live_q4;")
        sp = sp.replace("static float actual[MAX_ROWS], expected[MAX_ROWS];",
                        "static _Alignas(16) float results[2][MAX_ROWS];\n"
                        "static float *actual, expected[MAX_ROWS];")
        sp = sp.replace("packed.q4[ix].halves", "live_q4[ix].halves")
        sp = sp.replace("packed.q4[tile].bytes", "live_q4[tile].bytes")
        sp = sp.replace("packed.q4[next].bytes", "live_q4[next].bytes")
        sp = sp.replace(between(sp, "static void poison(void)", "static checks verify("), "")
        sp = sp.replace("result.logits += bits(actual[j]) != bits(expected[j]);",
                        "if (j < p.rows*p.matrices)\n"
                        "            result.logits += bits(actual[j]) != bits(expected[j]);\n"
                        "        else\n"
                        "            result.guards += bits(actual[j]) != 0xa5a5a5a5u;")
        profile = between(body, "static pipe_profile profile;", "static bool reserve_destination(")
        profile = profile.replace("static volatile uint8_t *pi_destination;\n", "")
        profile = profile.replace("static uint8_t expected_packet[CAPACITY];\n", "")
        profile += between(body, "static void emit_profile(", "static bool one_case(")
        geometry = between(body, "static uint32_t salt_case(", "static void build_next_band(")
        return (sp.replace("V6D,", "V6KV,") + geometry + profile.replace("V6D,", "V6KV,") + value_code()
                + local("fixture.inc") + local("guest.inc") + "\n#endif\n")
    if kind == "rules":
        return body.replace("-Wextra -Werror", "-Wextra -Werror -Wno-unused-function").replace("v6_body_scale", "v6_k3_stripe").replace("T64 V6 Body Scale",
                                                                       "T64 V6 K3 Stripe")
    return body


if __name__ == "__main__":
    print(emit(sys.argv[1]), end="")
