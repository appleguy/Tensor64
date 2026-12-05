#ifndef TENSOR64_PEBBLE_V3_WRAP_H
#define TENSOR64_PEBBLE_V3_WRAP_H

/* Guest side of the Pebble-25M RSP tile GEMV v3 overlay
 * (benchmarks/n64/pebble25_rsp_v3/rsp_pebble_tile_v3.S).
 *
 * One call runs one 64-column group of T64TIL03 records: all four Q5
 * activation planes over every 8-row block, chunked inside the ucode at six
 * records.  The records stay in RDRAM (416 B each: 384 B of six-bit planes and
 * 32 B of per-row FP32 scales); the RSP reads only the 384-B code part with a
 * width-384 / pitch-416 DMA and writes nblocks * 64 B of big-endian int16 raw
 * dots.  The CPU applies the per-row scale. */

#include <stdint.h>

void pebble_v3_init(void);
int pebble_v3_submit(const void *records, uint32_t nblocks, const void *x16,
                     void *out);
void pebble_v3_wait(void);
int pebble_v3_run(const void *records, uint32_t nblocks, const void *x16,
                  void *out);

#endif
