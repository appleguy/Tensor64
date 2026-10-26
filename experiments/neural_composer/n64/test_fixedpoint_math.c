#include "fixedpoint_gru.h"

#include <assert.h>
#include <limits.h>
#include <stdio.h>

const uint16_t nc_sigmoid_lut_q15[NC_FIXED_LUT_LEN] = {
    [512] = 1000, [513] = 1100, [1024] = 32768,
};
const int16_t nc_tanh_lut_q15[NC_FIXED_LUT_LEN] = {
    [0] = -32767, [512] = 0, [513] = 100, [1024] = 32767,
};

int main(void)
{
    assert(nc_fixedpoint_round_shift(3, -1) == 2);
    assert(nc_fixedpoint_round_shift(-3, -1) == -2);
    assert(nc_fixedpoint_round_shift(1, -1) == 1);
    assert(nc_fixedpoint_round_shift(-1, -1) == -1);
    assert(nc_fixedpoint_round_shift(7, 2) == 28);
    assert(nc_fixedpoint_round_shift(INT64_MAX, 1) == INT64_MAX);
    assert(nc_fixedpoint_round_shift(INT64_MIN, 1) == INT64_MIN);
    assert(nc_fixedpoint_sat_i32((int64_t)INT32_MAX + 1) == INT32_MAX);
    assert(nc_fixedpoint_sat_i32((int64_t)INT32_MIN - 1) == INT32_MIN);

    assert(nc_fixedpoint_interp_sigmoid_q15(0) == 1000);
    assert(nc_fixedpoint_interp_sigmoid_q15(32) == 1050);
    assert(nc_fixedpoint_interp_sigmoid_q15(100000) == 32768);
    assert(nc_fixedpoint_interp_tanh_q15(-100000) == -32767);
    assert(nc_fixedpoint_interp_tanh_q15(0) == 0);
    assert(nc_fixedpoint_interp_tanh_q15(100000) == 32767);
    puts("fixed-point math PASS");
    return 0;
}
