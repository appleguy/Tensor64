#ifndef T64_MAMBA2_SCAN_REF_H
#define T64_MAMBA2_SCAN_REF_H

#include <stddef.h>
#include <stdint.h>

#define T64_MAMBA2_STATE_DIM 64

/* One Mamba2 scan row using the probe's quantized recurrence contract.
 * r_q15/c_q15 and state/B are signed Q15 values; C is signed Q14.
 * Each state update is floor((state*r + B*c + 0x4000) / 2^15),
 * saturated to int16. dot is the exact signed sum(state_new*C).
 */
int64_t t64_mamba2_scan_row_q15(int16_t state[T64_MAMBA2_STATE_DIM],
                                const int16_t B_q15[T64_MAMBA2_STATE_DIM],
                                const int16_t C_q14[T64_MAMBA2_STATE_DIM],
                                int16_t r_q15, int16_t c_q15);

#endif
