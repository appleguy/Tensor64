/* Pebble-25M RSP tile GEMV v2: C wrapper, one RSPQ command per matrix slice. */
#ifndef PEBBLE_V2_WRAP_H
#define PEBBLE_V2_WRAP_H

#include <stdint.h>

#define PEBBLE_V2_MAX_BLOCKS 32
#define PEBBLE_V2_MAX_GROUPS 16

void pebble_v2_init(void);

/* Runs ngroups 64-column groups x nblocks 8-row blocks in ONE RSPQ command.
 * blocks: T64TIL03 blocks, group-major, nblocks*block_bytes(bits) per group.
 * x:      ngroups * 64 int8 activations in [-16, 16].
 * out:    ngroups * nblocks * 8 int32, group-major then block then row.
 * Returns 0 on success. */
int pebble_v2_run(int bits, const uint8_t *blocks, uint32_t nblocks,
                  uint32_t ngroups, const int8_t *x, int32_t *out);

/* TEMPORARY diagnostic (PB_DIAG_DMEM): the raw DMEM image the overlay copied
 * over the out buffer, 544 B starting at DMEM 0x200. */
const uint8_t *pebble_v2_last_raw(void);
uint32_t pebble_v2_overlay_id(int i);
extern uint32_t dbg_words, dbg_cmd[8];

#endif
