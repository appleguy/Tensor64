#include "t64_kernels.h"
#include <fenv.h>
#include <float.h>
#include <stdio.h>
#include <string.h>

#pragma STDC FENV_ACCESS ON

int main(void) {
    float x[3] = {0.17f, -0.29f, 0.73f}, gamma[3] = {1.1f, 0.9f, 1.3f};
    int16_t a[64]; int32_t sums[1]; float y[3];
    t64_quant q = {.act=a, .sums=sums};
    int old = fegetround();
    if (old == -1) return 2;
    const int modes[] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    const char *names[] = {"nearest", "down", "up", "zero"};
    for (unsigned i=0; i<4; i++) {
        if (fesetround(modes[i])) return 3;
        int ok = t64_norm_quant(x, gamma, 3, &q, y);
        unsigned scale, y0; memcpy(&scale, &q.scale, 4); memcpy(&y0, &y[0], 4);
        printf("%s ok=%d scale=%08x y0=%08x codes=%d,%d,%d\n", names[i], ok, scale, y0, a[0], a[1], a[2]);
    }
    if (fesetround(FE_TONEAREST)) return 4;
    float big[1] = {FLT_MAX}, one[1] = {1.0f};
    int ok = t64_norm_quant(big, one, 1, &q, y);
    printf("finite_overflow ok=%d y=%a code=%d scale=%a\n", ok, y[0], a[0], q.scale);
    return fesetround(old) ? 5 : 0;
}
