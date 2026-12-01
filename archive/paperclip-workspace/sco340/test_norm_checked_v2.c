#include "t64_kernels.h"
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static int unchanged(const t64_quant *q, const int16_t *a, const int32_t *s, const float *y) {
    return q->scale == 17.0f && q->cols == 99 && a[0] == 123 && s[0] == 456 && y[0] == 789.0f;
}
int main(void) {
    int original = fegetround();
    int16_t a[64]; int32_t sums[1]; float y[3];
    t64_quant q = {a, sums, 17.0f, 99};
    float x[3] = {0.3f, -0.7f, 0.2f}, gamma[3] = {1,1,1};
    int modes[] = {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    for (unsigned i = 0; i < sizeof(modes)/sizeof(modes[0]); ++i) {
        a[0]=123; sums[0]=456; y[0]=789;
        if (fesetround(modes[i]) || t64_norm_quant(x,gamma,3,&q,y) || !unchanged(&q,a,sums,y) ||
            t64_quantize_act(x,3,&q) || !unchanged(&q,a,sums,y)) return 1;
    }
    if (fesetround(FE_TONEAREST)) return 2;
    float bad[] = {FLT_MAX, NAN, INFINITY};
    for (unsigned i=0; i<3; ++i) {
        x[0]=bad[i]; a[0]=123; sums[0]=456; y[0]=789;
        if (t64_norm_quant(x,gamma,3,&q,y) || !unchanged(&q,a,sums,y)) return 3;
    }
    x[0]=0.3f; gamma[2]=NAN; a[0]=123; sums[0]=456; y[0]=789;
    if (t64_norm_quant(x,gamma,3,&q,y) || !unchanged(&q,a,sums,y)) return 4;
    gamma[2]=1; if (!t64_norm_quant(x,gamma,3,&q,y)) return 5;
    if (fesetround(original)) return 6;
    puts("checked environment, invalid inputs, overflow and output preservation: PASS");
    return 0;
}
