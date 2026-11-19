#ifndef TENSOR64_GEMV_W8_H
#define TENSOR64_GEMV_W8_H

#include <stdint.h>

void gemv_w8_init(void);
/* One 32-column group of the group-major W8 slab: weights = rows x 32 signed bytes (16-byte
 * aligned), act = 32 int16 (8-byte aligned), out[r] = 256 * dot (int32, 8-byte aligned),
 * rows a multiple of 32. Asynchronous: the caller rspq_wait()s and invalidates out. */
void gemv_w8_submit(const uint8_t *weights, const int16_t *act, int32_t *out, uint32_t rows);

#endif
