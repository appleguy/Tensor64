#ifndef TENSOR64_MAMBA_SCAN_H
#define TENSOR64_MAMBA_SCAN_H

#include <stdint.h>

#ifndef T64_NATIVE_FALCON
#include <libdragon.h>

void mamba_scan_init(void);

/* Submits a Mamba2 scan for a layer:
 * - state: RDRAM pointer to int16_t state[rows][64] (in/out, 128 bytes per row)
 * - bc: RDRAM pointer to int16_t B_q15[64] followed by C_q15[64] (256 bytes)
 * - rc: RDRAM pointer to int16_t rc[rows][2] (r_q15, c_q15, 4 bytes per row)
 * - dots: RDRAM pointer to int32_t dots[rows] (4 bytes per row)
 * - rows: number of rows (multiple of 8, typically 768)
 *
 * Caller rspq_wait()s for completion.
 */
void mamba_scan_submit(int16_t *state, const int16_t *bc, const int16_t *rc,
                       int32_t *dots, uint32_t rows);
#endif

#endif /* TENSOR64_MAMBA_SCAN_H */
