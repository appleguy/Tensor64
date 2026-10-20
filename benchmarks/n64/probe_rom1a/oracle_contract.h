#ifndef T64_PROBE_ROM1A_ORACLE_CONTRACT_H
#define T64_PROBE_ROM1A_ORACLE_CONTRACT_H

#include <stddef.h>
#include <stdint.h>

static inline int64_t t64_probe_dot_i32_i16(const int32_t *weights,
    const int16_t *activations, size_t count)
{
    int64_t sum = 0;
    for (size_t i = 0; i < count; ++i)
        sum += (int64_t)weights[i] * activations[i];
    return sum;
}

static inline int32_t t64_probe_floor_div_512(int64_t value)
{
    if (value >= 0)
        return (int32_t)(value / 512);
    return (int32_t)-(((-value) + 511) / 512);
}

static inline int32_t t64_probe_int2_decode(uint8_t packed, unsigned lane)
{
    const int32_t code = (packed >> (2u * lane)) & 3u;
    return code >= 2 ? code - 4 : code;
}

static inline int32_t t64_probe_grouped_contribution(int64_t centered_dot,
    uint16_t q15_scale)
{
    return t64_probe_floor_div_512(centered_dot * q15_scale);
}

static inline int32_t t64_probe_row_scale_output(int64_t signed_dot,
    uint16_t q15_row_scale)
{
    return t64_probe_floor_div_512(signed_dot * q15_row_scale);
}

#endif
