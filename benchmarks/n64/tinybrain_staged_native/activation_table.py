"""The gated activation of a decode token from a small table instead of expf.

up *= gate*sigmoid(gate) with sigmoid(|a|)-1/2 taken from 160 chords of width 1/16 up
to 10, and 1/2 above. The error of the sigmoid is below 5e-5, far under the step of
the Q4 weights around it. It calls nothing, so no code placement can make it slower.
"""
import math

from mixed_direct_build import edit

STEPS, SPAN = 16, 10
NAME = "act_chords"


def chords():
    """(value, slope) so that value+slope*(|a|*STEPS) is the chord over |a|."""
    f = lambda i: 1 / (1 + math.exp(-i / STEPS)) - 0.5
    return [(f(i) - i * (f(i + 1) - f(i)), f(i + 1) - f(i)) for i in range(STEPS * SPAN)]


def apply(unit, data):
    if unit.name != "tinybrain.c":
        return data
    data = edit(data, "static bool exec_down(void *ctx, const struct v8x_batch *batch) {\n",
                f"static const _Alignas(16) float {NAME}[{STEPS*SPAN}][2]={{\n"
                + "".join(f"{{{v:.9e}f,{s:.9e}f}},\n" for v, s in chords()) + f"""}};
static void act_gate(const float *gate, float *up) {{
    for (int i = 0; i < HIDDEN; ++i) {{
        float a = gate[i], size = fabsf(a), at = size * {STEPS}.0f, half = 0.5f;
        if (at < {STEPS*SPAN}.0f) {{
            const float *chord = {NAME}[(int)at];
            half = chord[0] + chord[1] * at;
        }}
        up[i] *= 0.5f * a + size * half;
    }}
}}
static bool exec_down(void *ctx, const struct v8x_batch *batch) {{
""")
    return edit(data, """        for (int i = 0; i < HIDDEN; ++i) {
            float a = gate[i], t = fabsf(a) > 80.0f ? 0.0f : expf(-fabsf(a));
            up[i] *= a * ((a >= 0.0f ? 1.0f : t) / (1.0f + t));
        }
        jobs[j] = (struct matvec){.in=up, .out=tile[c->tile].ffn.result[c->rank]};
""", """        act_gate(gate, up);
        jobs[j] = (struct matvec){.in=up, .out=tile[c->tile].ffn.result[c->rank]};
""")

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
