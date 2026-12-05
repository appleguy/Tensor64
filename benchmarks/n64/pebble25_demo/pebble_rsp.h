#ifndef TENSOR64_PEBBLE_RSP_H
#define TENSOR64_PEBBLE_RSP_H

/* RSP tile GEMV v2 dispatch for pb_matvec (PEBBLE_RSP builds).
 *
 * Guest: the validated pebble25_rsp_v2 RSPQ overlays. Host: the identical
 * fixed-point reference on the CPU (pebble_v2_ref_block), so host parity
 * compares the CPU float path against the fixed-point path token by token.
 * PEBBLE_RSP=0 (default): everything here is a no-op and pb_matvec is
 * untouched, so the CPU build is byte-identical in behaviour. */

#include "pebble_core.h"

#ifndef PEBBLE_RSP
#define PEBBLE_RSP 0
#endif

void pb_rsp_init(void);
bool pb_rsp_matvec(pb_model *m, const pb_entry *e, const float *x, float *y);
uint32_t pb_rsp_commands(void);
uint32_t pb_rsp_ticks(void);

#endif
