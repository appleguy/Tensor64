#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include "../kernels/rope.c"

static uint32_t crc32_f32_be(const float *fptr, unsigned count) {
    uint32_t crc = 0xffffffffu;
    for (unsigned i = 0; i < count; i++) {
        union { float f; uint32_t u; } v = { fptr[i] };
        uint8_t b[4] = {
            (uint8_t)(v.u >> 24),
            (uint8_t)(v.u >> 16),
            (uint8_t)(v.u >> 8),
            (uint8_t)(v.u),
        };
        for (unsigned j = 0; j < 4; j++) {
            crc ^= b[j];
            for (unsigned k = 0; k < 8; k++)
                crc = (crc >> 1) ^ (0xedb88320u & -(crc & 1u));
        }
    }
    return ~crc;
}

static void init_step_embed(unsigned pat, unsigned n, float *x, float *se) {
    for (unsigned i = 0; i < n; i++) {
        if (pat == 0) {
            x[i] = ((int)(i % 31) - 15) / 16.0f;
            se[i] = ((int)((i * 7) % 29) - 14) / 32.0f;
        } else {
            x[i] = ((i & 1) ? -1.0f : 1.0f) * (0.25f + (i % 13) / 16.0f);
            se[i] = ((i % 3) - 1) * 0.125f + (i % 11) / 64.0f;
        }
    }
}

static void init_rope(unsigned pat, unsigned heads, float *x, float cos_tab[128][32], float sin_tab[128][32]) {
    for (unsigned p = 0; p < 128; p++) {
        for (unsigned j = 0; j < 32; j++) {
            int32_t c = (int32_t)((p * 13 + j * 7) % 63) - 31;
            int32_t s = (int32_t)((p * 11 + j * 5) % 63) - 31;
            cos_tab[p][j] = (float)c / 32.0f;
            sin_tab[p][j] = (float)s / 32.0f;
        }
    }
    for (unsigned i = 0; i < heads * 64; i++) {
        if (pat == 0)
            x[i] = ((int)(i % 23) - 11) / 8.0f;
        else
            x[i] = ((i & 1) ? 0.5f : -0.5f) * (1.0f + (i % 9) / 16.0f);
    }
}

int main(void) {
    float x[1024], se[1024];
    float cos_tab[128][32], sin_tab[128][32];
    const unsigned embed_sizes[] = {256, 512, 768, 1024};
    for (unsigned pat = 0; pat < 2; pat++) {
        for (unsigned s = 0; s < 4; s++) {
            unsigned n = embed_sizes[s];
            init_step_embed(pat, n, x, se);
            for (unsigned d = 0; d < n; d++)
                x[d] = x[d] + se[d];
            printf("op=step_embed,pat=%u,n=%u,crc=%08x\n", pat, n, crc32_f32_be(x, n));
        }
    }
    const unsigned rope_heads[] = {2, 4, 8, 12};
    for (unsigned pat = 0; pat < 2; pat++) {
        for (unsigned s = 0; s < 4; s++) {
            unsigned h = rope_heads[s];
            unsigned pos = pat == 0 ? 17u : 73u;
            init_rope(pat, h, x, cos_tab, sin_tab);
            t64_rope(x, h, pos, cos_tab, sin_tab);
            printf("op=rope,pat=%u,n=%u,crc=%08x\n", pat, h, crc32_f32_be(x, h * 64u));
        }
    }
    return 0;
}
