#include "t64_kernels.h"
#include <math.h>
#include <string.h>

/* Deterministic exp is defined as static inline in t64_kernels.h */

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
