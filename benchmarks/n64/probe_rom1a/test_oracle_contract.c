#include <stdint.h>
#include "oracle_contract.h"

int main(void)
{
    const int32_t weights[] = {-8, 7, -1, 3};
    const int16_t activations[] = {8191, -8191, -513, 512};
    const int64_t dot = t64_probe_dot_i32_i16(weights, activations, 4);
    if (dot != -120816)
        return 1;
    if (t64_probe_floor_div_512(-1) != -1 ||
        t64_probe_floor_div_512(-512) != -1 ||
        t64_probe_floor_div_512(-513) != -2 ||
        t64_probe_floor_div_512(513) != 1)
        return 2;
    if (t64_probe_grouped_contribution(dot, 512) != -120816 ||
        t64_probe_grouped_contribution(dot, 513) != -121052)
        return 3;
    if (t64_probe_row_scale_output(dot, 4096) != -966528)
        return 4;
    const uint8_t packed_int2 = 0xe4; /* low-to-high codes: 0,1,-2,-1 */
    if (t64_probe_int2_decode(packed_int2, 0) != 0 ||
        t64_probe_int2_decode(packed_int2, 1) != 1 ||
        t64_probe_int2_decode(packed_int2, 2) != -2 ||
        t64_probe_int2_decode(packed_int2, 3) != -1)
        return 5;
    return 0;
}
