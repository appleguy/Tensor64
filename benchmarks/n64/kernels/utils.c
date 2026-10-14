#include "t64_kernels.h"
#include <math.h>
#include <string.h>

/* Deterministic exp matching sim_e2e_v1.py and e2e_core.c */
float t64_expf(float x) {
    if (x < -86.0f) return 0.0f;
    if (x > 87.0f) x = 87.0f;
    float y = x * 0x1.715476p+0f;
    int n = (int)lrintf(y);
    float r = (y - (float)n) * 0x1.62e43p-1f;
    float p = 0x1.a01a02p-13f;
    p = p * r + 0x1.6c16c2p-10f;
    p = p * r + 0x1.111112p-7f;
    p = p * r + 0x1.555556p-5f;
    p = p * r + 0x1.555556p-3f;
    p = p * r + 0x1.0p-1f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    uint32_t bits = (uint32_t)(n + 127) << 23;
    float sc;
    memcpy(&sc, &bits, 4);
    return p * sc;
}

uint32_t t64_crc32(uint32_t crc, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    crc = ~crc;
    for (size_t i = 0; i < n; i++) {
        crc ^= b[i];
        for (int k = 0; k < 8; k++) {
            crc = (crc >> 1) ^ (0xedb88320u & (uint32_t)-(int32_t)(crc & 1u));
        }
    }
    return ~crc;
}

uint32_t t64_crc32_be_floats(const float *x, unsigned n) {
    uint32_t crc = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, x + i, 4);
        uint8_t b[4] = {
            (uint8_t)(u >> 24),
            (uint8_t)(u >> 16),
            (uint8_t)(u >> 8),
            (uint8_t)u
        };
        crc = t64_crc32(crc, b, 4);
    }
    return crc;
}
