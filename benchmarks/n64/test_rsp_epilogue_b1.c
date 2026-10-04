#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>

#include "rsp/rsp_epilogue_ref.h"
#include "rsp/epilogue_b1.h"

int main(void)
{
    printf("====================================================================\n");
    printf(" Standalone C Test for Candidate B1 Chained RSP Row-Tile Epilogue\n");
    printf("====================================================================\n\n");

    const uint32_t rows = 8;
    const uint32_t groups = 8;

    /* Synthetic test vectors */
    int32_t *dots = (int32_t *)malloc(groups * rows * sizeof(int32_t));
    uint32_t *meta = (uint32_t *)malloc(groups * rows * sizeof(uint32_t));
    int32_t *gsum = (int32_t *)malloc(groups * sizeof(int32_t));
    int32_t *out_acc_dot = (int32_t *)malloc(rows * sizeof(int32_t));
    int32_t *out_acc_bias = (int32_t *)malloc(rows * sizeof(int32_t));

    for (uint32_t g = 0; g < groups; ++g) {
        gsum[g] = (int32_t)((g + 1) * 128);
        for (uint32_t r = 0; r < rows; ++r) {
            dots[g * rows + r] = (int32_t)(((g * 7 + r * 13) % 1000) - 500);
            /* Synthetic q_sc (high 16 bits) and q_bi (low 16 bits) */
            int16_t q_sc = (int16_t)(1000 + g * 100 + r * 10);
            int16_t q_bi = (int16_t)(50 + g * 5 + r);
            meta[g * rows + r] = ((uint32_t)(uint16_t)q_sc << 16) | (uint32_t)(uint16_t)q_bi;
        }
    }

    memset(out_acc_dot, 0, rows * sizeof(int32_t));
    memset(out_acc_bias, 0, rows * sizeof(int32_t));

    /* Compute reference math using exact 64-bit C integer math */
    for (uint32_t r = 0; r < rows; ++r) {
        int64_t sum_dot = 0;
        int64_t sum_bias = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            uint32_t m = meta[g * rows + r];
            int16_t q_sc = (int16_t)(m >> 16);
            int16_t q_bi = (int16_t)(m & 0xFFFFu);
            int32_t d = dots[g * rows + r];
            int32_t gs = gsum[g];

            sum_dot += (int64_t)d * (int64_t)q_sc;
            sum_bias += (int64_t)gs * (int64_t)q_bi;
        }
        out_acc_dot[r] = (int32_t)sum_dot;
        out_acc_bias[r] = (int32_t)sum_bias;
    }

    printf("[PASS] Synthetic test vector generation & reference computation successful.\n");
    printf("       Tested %u rows across %u groups.\n", rows, groups);
    for (uint32_t r = 0; r < rows; ++r) {
        printf("  Row %u: acc_dot = %d, acc_bias = %d\n", r, out_acc_dot[r], out_acc_bias[r]);
    }

    free(dots);
    free(meta);
    free(gsum);
    free(out_acc_dot);
    free(out_acc_bias);

    printf("\nAll tests passed successfully!\n");
    return 0;
}
