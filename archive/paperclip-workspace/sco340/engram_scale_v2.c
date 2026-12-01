/* HOST candidate: decode one packed Engram row. Nonoverlapping buffers. */
#include <stdint.h>
#include <string.h>
int engram_scale_v2(const int8_t *codes, uint16_t h, float *out) {
    if (!codes || !out) return -1;
    unsigned sign = h >> 15, exp = (h >> 10) & 31u, frac = h & 1023u;
    if (exp == 31u || (sign && (exp || frac))) return -1;
    for (unsigned i = 0; i < 64; ++i)
        if (codes[i] < -8 || codes[i] > 7 || (!(exp || frac) && codes[i])) return -1;
    uint32_t bits;
    if (!exp && !frac) bits = sign << 31;
    else if (exp) bits = ((exp + 112u) << 23) | (frac << 13);
    else {
        unsigned top = 0, t = frac;
        while (t >>= 1) ++top;
        bits = ((top + 103u) << 23) | ((frac - (1u << top)) << (23u - top));
    }
    float scale;
    memcpy(&scale, &bits, sizeof scale);
    for (unsigned i = 0; i < 64; ++i) out[i] = (float)codes[i] * scale;
    return 0;
}
