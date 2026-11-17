#include "t64_kernels.h"
#include <math.h>
#include <stdint.h>

bool t64_rope_build_table(float *cos_table, float *sin_table,
                          unsigned positions, float theta) {
    if (cos_table == NULL || sin_table == NULL || positions == 0 ||
        !isfinite(theta) || theta <= 0.0f ||
        (size_t)positions > SIZE_MAX / (32 * sizeof(float))) return false;
    for (unsigned j = 0; j < 32; j++) {
        float exponent = (float)(2 * j) / (float)64;
        float inverse_frequency = 1.0f / powf(theta, exponent);
        if (!isfinite(inverse_frequency)) return false;
        for (unsigned pos = 0; pos < positions; pos++) {
            float angle = (float)pos * inverse_frequency;
            float c = cosf(angle);
            float s = sinf(angle);
            if (!isfinite(c) || !isfinite(s)) return false;
            cos_table[(size_t)pos * 32 + j] = c;
            sin_table[(size_t)pos * 32 + j] = s;
        }
    }
    return true;
}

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
