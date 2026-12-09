#ifndef TENSOR64_PEBBLE_V3_WRAP_H
#define TENSOR64_PEBBLE_V3_WRAP_H

/* Guest side of the Pebble-25M RSP tile GEMV v3 overlay
 * (benchmarks/n64/pebble25_rsp_v3/rsp_pebble_tile_v3.S).
 *
 * One call runs one 64-column group of 416-byte T64TIL03 (or, with
 * PEBBLE_TIL04=1, 400-byte) records, six records per DMEM batch. The x16/output ABI must match the overlay build:
 * - Legacy: four 128-byte BE i16 activation planes, 64 B/block output.
 * - Wide: three 128-byte BE i16 planes, 32 B/block of eight signed high
 *   halfwords followed by eight unsigned low halfwords.
 * - Wide with scale relay: same dots followed by the record's 32-byte
 *   big-endian FP32 scale tail, so output is 64 B/block.
 * Dots are unscaled and the CPU performs FP32 scaling and accumulation.
 *
 * bits selects the record width: 5 (T64TIL05/T64TIL04 six-bit) or, in a
 * PEBBLE_TIL06 overlay, 4 for the mixed-width pack's 4-bit entries. */

#include <stdbool.h>
#include <stdint.h>

void pebble_v3_init(void);
int pebble_v3_submit(const void *records, uint32_t nblocks, const void *x16,
                     void *out, uint32_t bits);
int pebble_v3_submit_tail(const void *records, uint32_t nblocks,
                          const void *x16, void *out, uint32_t bits);
/* Per-layer mixed digits: two activation planes, N = h*8192 + m*64. */
int pebble_v3_submit_2d(const void *records, uint32_t nblocks,
                        const void *x16, void *out, uint32_t bits);
int pebble_v3_submit_tail_2d(const void *records, uint32_t nblocks,
                             const void *x16, void *out, uint32_t bits);
void pebble_v3_wait(void);
/* Queue the completion fence before kicking the command. >0 ID or -1. */
int pebble_v3_submit_fenced(const void *records, uint32_t nblocks,
                            const void *x16, void *out, uint32_t bits);
int pebble_v3_submit_fenced_tail(const void *records, uint32_t nblocks,
                                 const void *x16, void *out, uint32_t bits);
int pebble_v3_submit_fenced_2d(const void *records, uint32_t nblocks,
                               const void *x16, void *out, uint32_t bits);
int pebble_v3_submit_fenced_tail_2d(const void *records, uint32_t nblocks,
                                    const void *x16, void *out, uint32_t bits);
bool pebble_v3_ready(int fence);
void pebble_v3_wait_fence(int fence);
int pebble_v3_run(const void *records, uint32_t nblocks, const void *x16,
                  void *out, uint32_t bits);

#endif
