#include "t64_kernels.h"
#include <fenv.h>
#include <math.h>
#include <stdio.h>

/* HOST boundary observation for the isolated checked candidate. */
int main(void) {
    int saved = fegetround();
    if (fesetround(FE_TONEAREST)) return 1;
    float x[4] = {0.0f, -0.0f, 0.0f, -0.0f};
    float gamma[4] = {1.0f, 1.0f, -1.0f, -1.0f};
    float y[4] = {1, 1, 1, 1};
    int16_t act[64]; int32_t sums[1];
    t64_quant q = {act, sums, 0, 0};
    if (!t64_norm_quant(x, gamma, 4, &q, y)) return 2;
    const int expected_sign[4] = {0, 1, 1, 0};
    for (unsigned i = 0; i < 4; ++i) {
        if (y[i] != 0.0f || !!signbit(y[i]) != expected_sign[i] || act[i] != 0) return 3;
    }
    for (unsigned i = 4; i < 64; ++i) if (act[i] != 0) return 4;
    if (sums[0] != 0 || !(q.scale > 0.0f) || q.cols != 4) return 5;
    if (!t64_quantize_act(x, 4, &q)) return 6;
    for (unsigned i = 0; i < 64; ++i) if (act[i] != 0) return 7;
    if (sums[0] != 0 || !(q.scale > 0.0f) || q.cols != 4) return 8;
    if (fesetround(saved)) return 9;
    puts("signed-zero: normalized signs +--+, quantized and padded codes zero: PASS");
    return 0;
}
