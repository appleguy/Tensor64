#ifndef T64_RSP_MULTIPOS_Q6_TRACE_SUPPORT_H
#define T64_RSP_MULTIPOS_Q6_TRACE_SUPPORT_H

#include <stdint.h>
#include "q6_contract.h"

enum {
    T64MP_Q6_TRACE_STATE_BYTES = 0xDA0,
    T64MP_Q6_TRACE_ACT = 0x000,
    T64MP_Q6_TRACE_WEIGHT = 0x400,
    T64MP_Q6_TRACE_META = 0x800,
    T64MP_Q6_TRACE_DOT = 0x940,
    T64MP_Q6_TRACE_OUT_LO = 0x960,
    T64MP_Q6_TRACE_OUT_HI = 0xB60,
};

static inline int16_t t64mp_q6trace_read_be_i16(const uint8_t *p)
{
    const uint16_t bits = t64mp_read_be16(p);
    const int32_t value = bits <= INT16_MAX ? (int32_t)bits : (int32_t)bits - 65536;
    return (int16_t)value;
}

static inline int32_t t64mp_q6trace_read_be_i32(const uint8_t *p)
{
    const uint32_t bits = t64mp_read_be32(p);
    const int64_t value = bits <= INT32_MAX ? (int64_t)bits : (int64_t)bits - INT64_C(0x100000000);
    return (int32_t)value;
}

static inline int16_t t64mp_q6trace_activation(const uint8_t *state,
                                               unsigned position,
                                               unsigned column)
{
    return t64mp_q6trace_read_be_i16(state + T64MP_Q6_TRACE_ACT +
                                     position * T64MP_GROUP * 2u + column * 2u);
}

static inline int t64mp_q6trace_weight(const uint8_t *state,
                                       unsigned row,
                                       unsigned column)
{
    const size_t tile = (size_t)(row / 8u) * 256u;
    const size_t offset = tile + (size_t)(column / 4u) * 16u + (row % 8u) * 2u;
    const uint16_t packed = t64mp_read_be16(state + T64MP_Q6_TRACE_WEIGHT + offset);
    return (int)((packed >> ((column % 4u) * 4u)) & 15u) - 8;
}

static inline uint16_t t64mp_q6trace_scale(const uint8_t *state,
                                           unsigned group,
                                           unsigned row)
{
    const size_t offset = ((size_t)group * (T64MP_ROWS / 8u) + row / 8u) * 2u;
    return t64mp_read_be16(state + T64MP_Q6_TRACE_META + offset);
}

static inline int32_t t64mp_q6trace_sum(const uint8_t *state,
                                        unsigned group,
                                        unsigned position,
                                        unsigned m)
{
    const size_t index = (size_t)group * m + position;
    return t64mp_q6trace_read_be_i32(state + T64MP_Q6_TRACE_META + 64u + index * 4u);
}

static inline int32_t t64mp_q6trace_output(const uint8_t *state,
                                           unsigned position,
                                           unsigned row)
{
    const size_t offset = position * T64MP_ROWS * 2u + row * 2u;
    const uint32_t low = t64mp_read_be16(state + T64MP_Q6_TRACE_OUT_LO + offset);
    const uint32_t high = t64mp_read_be16(state + T64MP_Q6_TRACE_OUT_HI + offset);
    const uint32_t bits = low | (high << 16);
    return bits <= INT32_MAX ? (int32_t)bits : (int32_t)((int64_t)bits - INT64_C(0x100000000));
}

#endif
