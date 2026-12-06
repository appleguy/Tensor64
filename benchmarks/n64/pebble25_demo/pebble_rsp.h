#ifndef TENSOR64_PEBBLE_RSP_H
#define TENSOR64_PEBBLE_RSP_H

/* RSP tile GEMV v3 dispatch for pb_matvec (PEBBLE_RSP builds).
 *
 * Guest: the pebble25_rsp_v3 RSPQ overlay over a T64TIL03 pack (header flag
 * bit 3). Host: the identical fixed-point reference on the CPU, so host
 * parity compares the CPU float path against the fixed-point path token by
 * token. PEBBLE_RSP=0 (default): everything here is a no-op and pb_matvec is
 * untouched, so the CPU build is byte-identical in behaviour. */

#include "pebble_core.h"

#ifndef PEBBLE_RSP
#define PEBBLE_RSP 0
#endif

/* T64PBL01 header flag bit 3: group-major T64TIL03 records (416 B each). */
#define PB_FLAG_TIL03 8u
#define PB_TIL03_REC  416u  /* 384 B six-bit planes + 8 FP32 row scales */
#define PB_TIL03_CODE 384u  /* code bytes before the scale tail */

void pb_rsp_init(void);
bool pb_rsp_prealloc(pb_model *m);
uint32_t pb_rsp_slots(void);
bool pb_rsp_matvec(pb_model *m, const pb_entry *e, const float *x, float *y);
uint32_t pb_rsp_commands(void);
uint32_t pb_rsp_ticks(void);
uint64_t pb_rsp_stage_ticks(void);
uint64_t pb_rsp_recomb_ticks(void);
uint64_t pb_rsp_submit_ticks(void);

#endif
