#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "falcon_luts.h"

int main(void) {
    int steps = 100000;
    float max_exp_err = 0.0f;
    float max_silu_err = 0.0f;

    // Test exp on [-16.0, 0.0]
    for (int i = 0; i <= steps; i++) {
        float x = -16.0f + (16.0f * (float)i) / (float)steps;
        float expected = expf(x);
        float actual = t64_fast_exp_lut128(x);
        float err = fabsf(actual - expected);
        if (err > max_exp_err) {
            max_exp_err = err;
        }
    }

    // Test silu on [-8.0, 8.0]
    for (int i = 0; i <= steps; i++) {
        float x = -8.0f + (16.0f * (float)i) / (float)steps;
        float expected = x / (1.0f + expf(-x));
        float actual = t64_fast_silu_lut256(x);
        float err = fabsf(actual - expected);
        if (err > max_silu_err) {
            max_silu_err = err;
        }
    }

    printf("Max absolute error for exp (lut128): %f (threshold < 0.002)\n", max_exp_err);
    printf("Max absolute error for silu (lut256): %f (threshold < 0.003)\n", max_silu_err);

    int failed = 0;
    if (max_exp_err >= 0.002f) {
        printf("ERROR: Exp error exceeds threshold!\n");
        failed = 1;
    }
    if (max_silu_err >= 0.003f) {
        printf("ERROR: SiLU error exceeds threshold!\n");
        failed = 1;
    }

    if (!failed) {
        printf("SUCCESS: All LUT approximations meet accuracy requirements!\n");
    }

    return failed;
}
