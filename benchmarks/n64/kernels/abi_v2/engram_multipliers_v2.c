/* HOST candidate: deterministic Engram hash multipliers. */
#include <stddef.h>
#include <stdint.h>

static uint64_t mix64(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

/* out holds order+1 words; no output is written on checked errors. */
int engram_multipliers_v2(uint32_t order, uint32_t head, uint64_t seed,
                          uint32_t *out) {
    if (!out || order < 2 || order > 3) return -1;
    uint64_t state = mix64((seed << 16) ^ ((uint64_t)order << 8) ^ head);
    for (uint32_t i = 0; i <= order; ++i) {
        state = mix64(state + i);
        out[i] = (uint32_t)state | 1u;
    }
    return 0;
}
