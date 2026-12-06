#ifndef TENSOR64_PEBBLE_SCAN_WRAP_H
#define TENSOR64_PEBBLE_SCAN_WRAP_H

/* Guest side of the Pebble-25M RSP Mamba2 scan v4 overlay
 * (benchmarks/n64/pebble25_rsp_scan/rsp_mamba_scan_v4.S).
 *
 * One call runs one head: 64 state rows x 128 elements of the mode-3
 * fixed-point scan. The state is planar per row in RDRAM (lo16 plane then
 * hi16 plane, 512 B per row). The caller supplies Bq rows (64 x 256 B) and an
 * aux block: Cq[128] at +0, rc rows (dA15, K) at +256, dots at +768 and the
 * broadcast constants at +1280. Dots come back as big-endian int64 at aux+768.
 *
 * The kernel arithmetic is rsplib/kernels/mamba_scan_v4.inc, bit-exact
 * against the host mode-3 model in pebble_ops.c. */

#include <stdbool.h>
#include <stdint.h>

#define PB_SCAN_ROWS 64u
#define PB_SCAN_AUX_BYTES 1344u
#define PB_SCAN_CQ_OFF 0u
#define PB_SCAN_RC_OFF 256u
#define PB_SCAN_DOT_OFF 768u
#define PB_SCAN_K_OFF 1280u

void pebble_scan_init(void);
/* Queue one head. state/bq/aux are RDRAM pointers. >0 fence ID or -1. */
int pebble_scan_submit_fenced(void *state, const void *bq, const void *aux);
int pebble_scan_submit(void *state, const void *bq, const void *aux);
bool pebble_scan_ready(int fence);
void pebble_scan_wait_fence(int fence);
void pebble_scan_wait(void);
int pebble_scan_run(void *state, const void *bq, const void *aux);

#endif
