#include "fixedpoint_gru.h"

#include <limits.h>

int64_t nc_fixedpoint_round_shift(int64_t value, int shift)
{
    uint64_t magnitude;
    uint64_t scaled;
    bool negative = value < 0;
    if (negative)
        magnitude = (uint64_t)(-(value + 1)) + 1u;
    else
        magnitude = (uint64_t)value;

    if (shift >= 0) {
        if (shift >= 63 || magnitude > ((uint64_t)INT64_MAX >> shift))
            return negative ? INT64_MIN : INT64_MAX;
        scaled = magnitude << shift;
    } else {
        unsigned right = (unsigned)(-shift);
        if (right >= 64)
            return 0;
        uint64_t divisor = UINT64_C(1) << right;
        scaled = (magnitude + divisor / 2u) / divisor;
    }

    if (negative)
        return scaled >= (UINT64_C(1) << 63) ? INT64_MIN : -(int64_t)scaled;
    return scaled > INT64_MAX ? INT64_MAX : (int64_t)scaled;
}

int32_t nc_fixedpoint_sat_i32(int64_t value)
{
    if (value > INT32_MAX) return INT32_MAX;
    if (value < INT32_MIN) return INT32_MIN;
    return (int32_t)value;
}

static uint32_t lut_offset(int32_t value_q12)
{
    if (value_q12 < -32768) value_q12 = -32768;
    if (value_q12 > 32768) value_q12 = 32768;
    return (uint32_t)(value_q12 + 32768);
}

int32_t nc_fixedpoint_interp_sigmoid_q15(int32_t value_q12)
{
    uint32_t offset = lut_offset(value_q12);
    uint32_t index = offset >> 6;
    uint32_t remainder = offset & 63u;
    if (index >= NC_FIXED_LUT_LEN - 1)
        return nc_sigmoid_lut_q15[NC_FIXED_LUT_LEN - 1];
    int32_t y0 = nc_sigmoid_lut_q15[index];
    int32_t delta = (int32_t)nc_sigmoid_lut_q15[index + 1] - y0;
    return y0 + (int32_t)nc_fixedpoint_round_shift((int64_t)delta * remainder, -6);
}

int32_t nc_fixedpoint_interp_tanh_q15(int32_t value_q12)
{
    uint32_t offset = lut_offset(value_q12);
    uint32_t index = offset >> 6;
    uint32_t remainder = offset & 63u;
    if (index >= NC_FIXED_LUT_LEN - 1)
        return nc_tanh_lut_q15[NC_FIXED_LUT_LEN - 1];
    int32_t y0 = nc_tanh_lut_q15[index];
    int32_t delta = (int32_t)nc_tanh_lut_q15[index + 1] - y0;
    return y0 + (int32_t)nc_fixedpoint_round_shift((int64_t)delta * remainder, -6);
}
