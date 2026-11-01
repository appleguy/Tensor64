#include "attention_partials.h"
#include <assert.h>

static void put(uint16_t *raw, unsigned p, unsigned d, int32_t value) {
    uint32_t bits = (uint32_t)value;
    uint16_t *group = raw + p * 128 + (d / 8) * 16;
    group[d % 8] = (uint16_t)bits;
    group[8 + d % 8] = (uint16_t)(bits >> 16);
}

int main(void) {
    uint16_t raw[256] = {0};
    int32_t out[64];
    for (unsigned d = 0; d < 64; d++) {
        put(raw, 0, d, (int32_t)d * 100000 - 3000000);
        put(raw, 1, d, 123456 - (int32_t)d * 17);
    }
    assert(e_reduce_value_partials(raw, 1, out));
    for (unsigned d = 0; d < 64; d++) assert(out[d] == (int32_t)d * 100000 - 3000000);
    assert(e_reduce_value_partials(raw, 2, out));
    for (unsigned d = 0; d < 64; d++) assert(out[d] == (int32_t)d * 100000 - 3000000 + 123456 - (int32_t)d * 17);
    put(raw, 0, 63, INT32_MAX); put(raw, 1, 63, 1);
    for (unsigned d = 0; d < 64; d++) out[d] = 42;
    assert(!e_reduce_value_partials(raw, 2, out));
    for (unsigned d = 0; d < 64; d++) assert(out[d] == 42);
    put(raw, 0, 63, INT32_MIN); put(raw, 1, 63, -1);
    assert(!e_reduce_value_partials(raw, 2, out));
    for (unsigned d = 0; d < 64; d++) assert(out[d] == 42);
    put(raw, 1, 63, 0);
    assert(e_reduce_value_partials(raw, 2, out) && out[63] == INT32_MIN);
    assert(!e_reduce_value_partials(raw, 0, out));
    assert(!e_reduce_value_partials(raw, 3, out));
    assert(!e_reduce_value_partials(0, 1, out));
    assert(!e_reduce_value_partials(raw, 1, 0));
    return 0;
}
