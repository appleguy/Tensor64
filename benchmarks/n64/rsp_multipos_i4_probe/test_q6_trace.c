#include <stdio.h>
#include <string.h>
#include "q6_trace_support.h"

static void fail(const char *message)
{
    fprintf(stderr, "FAIL q6 trace decoder: %s\n", message);
}

int main(void)
{
    static uint8_t state[T64MP_Q6_TRACE_STATE_BYTES];
    memset(state, 0, sizeof(state));

    t64mp_be16(state + T64MP_Q6_TRACE_ACT + 3u * 2u, (uint16_t)-1234);
    t64mp_be16(state + T64MP_Q6_TRACE_ACT + T64MP_GROUP * 2u + 63u * 2u, 8191u);
    t64mp_be16(state + T64MP_Q6_TRACE_WEIGHT + 256u + 3u * 16u + 1u * 2u,
               (uint16_t)(15u << 4));
    t64mp_be16(state + T64MP_Q6_TRACE_META + ((3u * 4u + 2u) * 2u), 32767u);
    t64mp_be32(state + T64MP_Q6_TRACE_META + 64u + (3u * 2u + 1u) * 4u,
               (uint32_t)-98765);

    const size_t output_offset = T64MP_ROWS * 2u + 31u * 2u;
    const uint32_t output_bits = (uint32_t)-1234567;
    t64mp_be16(state + T64MP_Q6_TRACE_OUT_LO + output_offset, (uint16_t)output_bits);
    t64mp_be16(state + T64MP_Q6_TRACE_OUT_HI + output_offset,
               (uint16_t)(output_bits >> 16));

    if (t64mp_q6trace_activation(state, 0, 3) != -1234) {
        fail("signed big-endian activation");
        return 1;
    }
    if (t64mp_q6trace_activation(state, 1, 63) != 8191) {
        fail("position-strided activation");
        return 1;
    }
    if (t64mp_q6trace_weight(state, 9, 13) != 7) {
        fail("tiled signed weight nibble");
        return 1;
    }
    if (t64mp_q6trace_scale(state, 3, 16) != 32767u) {
        fail("group and row-group scale address");
        return 1;
    }
    if (t64mp_q6trace_sum(state, 3, 1, 2) != -98765) {
        fail("compact group-position sum address");
        return 1;
    }
    if (t64mp_q6trace_output(state, 1, 31) != -1234567) {
        fail("low/high output plane reconstruction");
        return 1;
    }

    puts("PASS Q6 trace decodes actual DMEM activation, tiled weight, metadata, and output offsets");
    return 0;
}
