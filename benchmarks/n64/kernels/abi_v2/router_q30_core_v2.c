/* HOST experiment: core only. Input deltas are already rounded Q8.24.
 * 1..16 entries, winner index has delta zero. No target/RSP claim. */
#include <stdint.h>
#include <stddef.h>
#define ONE (UINT64_C(1) << 30)
#define LIMIT (UINT32_C(16) << 24)
static uint64_t round_even(uint64_t n, uint64_t d) {
    uint64_t q = n / d, r = n % d;
    return q + (r > d - r || (r == d - r && (q & 1)));
}
int router_q30_core(const uint32_t *delta, size_t count, size_t winner, uint32_t *result) {
    uint64_t sum = 0;
    if (!delta || !result || !count || count > 16 || winner >= count || delta[winner]) return -1;
    for (size_t i = 0; i < count; ++i) {
        uint64_t v;
        if (delta[i] >= LIMIT) continue;
        v = ONE - round_even(delta[i], 16);
        for (int j = 0; j < 10; ++j) v = round_even(v * v, ONE);
        sum += v;
    }
    *result = (uint32_t)round_even(ONE * ONE, sum);
    return 0;
}
