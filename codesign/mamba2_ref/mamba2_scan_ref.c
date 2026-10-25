#include "mamba2_scan_ref.h"

int64_t t64_mamba2_scan_row_q15(int16_t state[T64_MAMBA2_STATE_DIM],
                                const int16_t B_q15[T64_MAMBA2_STATE_DIM],
                                const int16_t C_q14[T64_MAMBA2_STATE_DIM],
                                int16_t r_q15, int16_t c_q15)
{
    int64_t dot = 0;
    for (size_t n = 0; n < T64_MAMBA2_STATE_DIM; ++n) {
        int64_t acc = (int64_t)state[n] * r_q15 + (int64_t)B_q15[n] * c_q15;
        /* C division truncates toward zero; this shift is arithmetic floor,
         * matching the N64 RSP's signed accumulator extraction. */
        int64_t next = acc + INT64_C(0x4000);
        int64_t q = next >= 0 ? next / INT64_C(32768)
                              : -((-next + INT64_C(32767)) / INT64_C(32768));
        if (q > INT16_MAX) q = INT16_MAX;
        if (q < INT16_MIN) q = INT16_MIN;
        state[n] = (int16_t)q;
        dot += q * C_q14[n];
    }
    return dot;
}
