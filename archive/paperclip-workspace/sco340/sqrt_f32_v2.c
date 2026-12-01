#include <stdint.h>

/* Candidate: correctly rounded binary32 square root using integer arithmetic.
 * Finite nonnegative inputs only; preserves negative zero. No output on error. */
int sco340_sqrt_f32_bits(uint32_t bits, uint32_t *out) {
    if (!out || (bits & 0x7f800000u) == 0x7f800000u ||
        ((bits >> 31) && (bits & 0x7fffffffu))) return -1;
    if (!(bits & 0x7fffffffu)) { *out = bits; return 0; }
    uint32_t m = bits & 0x7fffffu;
    int e = (int)((bits >> 23) & 255u);
    if (e) { m |= 0x800000u; e -= 127; }
    else { e = -126; while (m < 0x800000u) { m <<= 1; --e; } }
    if (e % 2) { m <<= 1; --e; }
    uint64_t n = (uint64_t)m << 23;
    uint64_t lo = 0, hi = 1u << 25;
    while (lo + 1 < hi) {
        uint64_t mid = (lo + hi) / 2;
        if (mid * mid <= n) lo = mid; else hi = mid;
    }
    uint64_t rem = n - lo * lo;
    if (rem > lo) ++lo;
    e = e / 2 + 127;
    if (lo == (1u << 24)) { lo >>= 1; ++e; }
    *out = ((uint32_t)e << 23) | ((uint32_t)lo & 0x7fffffu);
    return 0;
}
