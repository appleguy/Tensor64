#include "t64_kernels.h"

void t64_rope(float *x, unsigned heads, unsigned pos,
              const float cos_table[128][32], const float sin_table[128][32]) {
    for (unsigned h = 0; h < heads; h++) {
        float *xh = x + h * 64;
        for (unsigned j = 0; j < 32; j++) {
            float a = xh[j];
            float b = xh[j + 32];
            float c = cos_table[pos][j];
            float sn = sin_table[pos][j];
            xh[j]      = a * c - b * sn;
            xh[j + 32] = b * c + a * sn;
        }
    }
}
