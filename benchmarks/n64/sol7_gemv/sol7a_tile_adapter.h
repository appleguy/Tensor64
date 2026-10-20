#ifndef TENSOR64_SOL7A_TILE_ADAPTER_H
#define TENSOR64_SOL7A_TILE_ADAPTER_H
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
/* Physical RDRAM planar 8-row signed32 raw tile: low halfwords then high.
 * RSPQ command computes 128*sum(n*act) only; these methods complete the
 * canonical floor(Q6) GEMV contract after each 64-col group.
 */
bool sol7a_finish_tile(int64_t sums_out[8], const uint8_t raw32_be[32],
                       int32_t signed_activation_sum, uint16_t scale_q15);
bool sol7a_finish_rows(int32_t *out, const int64_t *accumulator, unsigned rows);
void sol7a_raw_from_host_oracle(uint8_t raw32_be[32],
                 const uint8_t packed256[256],
                 const int16_t even[32],const int16_t hi[32],const int16_t lo[32]);
#endif
