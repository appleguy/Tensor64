/* HOST experiment. Requires IEEE binary32 and round-to-nearest; not target code. */
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

int sigmoid_q30_bits(uint32_t, uint32_t *);

int expert_swiglu_scalar_v2(uint32_t gb, uint32_t ub, uint32_t *out) {
    float g, u, s, a, v;
    uint32_t sb, result;
    if (!out || fegetround() != FE_TONEAREST) return -1;
    memcpy(&g, &gb, sizeof g);
    memcpy(&u, &ub, sizeof u);
    if (!isfinite(g) || !isfinite(u) || sigmoid_q30_bits(gb, &sb)) return -1;
    memcpy(&s, &sb, sizeof s);
    if (!isfinite(s) || s < 0.0f || s > 1.0f) return -1;
    /* Explicit intermediates; compile without contraction or fast math. */
    a = g * s;
    v = a * u;
    if (!isfinite(a) || !isfinite(v)) return -1;
    memcpy(&result, &v, sizeof result);
    *out = result;
    return 0;
}
