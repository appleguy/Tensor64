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

#if defined(T64_GUEST) && PEBBLE_RSP && PEBBLE_RSP_SCAN == 3
#include "pebble_scan_wrap.h"
#endif

/* T64PBL01 header flag bit 3: group-major T64TIL03 records (416 B each). */
#define PB_FLAG_TIL03 8u
#define PB_TIL03_REC  416u  /* 384 B six-bit planes + 8 FP32 row scales */
#define PB_TIL03_CODE 384u  /* code bytes before the scale tail */
/* Flag bit 4: the same records with 8 big-endian FP16 row scales (400 B). */
#define PB_FLAG_TIL04 16u
#if PEBBLE_SCALES_RESIDENT
#define PB_TIL04_REC  384u  /* code-only record; scales preloaded separately */
#else
#define PB_TIL04_REC  400u
#endif
#define PB_TIL04_CODE 384u
#define PB_TIL04_SCALE 16u

/* Build switch: the pack's record layout is compile-time because the RSP
 * overlay stages a fixed record width.  The pack header flag must match. */
#ifndef PEBBLE_TIL04
#define PEBBLE_TIL04 0
#endif
#if PEBBLE_TIL04
#if PEBBLE_W5
#define PB_REC_STRIDE      PB_TIL05_REC
#define PB_REC_FLAG        PB_FLAG_TIL04
#define PB_REC_SCALE_BYTES 0u
#else
#define PB_REC_STRIDE      PB_TIL04_REC
#define PB_REC_FLAG        PB_FLAG_TIL04
#if PEBBLE_SCALES_RESIDENT
#define PB_REC_SCALE_BYTES 0u
#else
#define PB_REC_SCALE_BYTES PB_TIL04_SCALE
#endif
#endif
#else
#define PB_REC_STRIDE      PB_TIL03_REC
#define PB_REC_FLAG        PB_FLAG_TIL03
#define PB_REC_SCALE_BYTES 32u
#endif

/* A T64TIL06 pack keeps the TIL05 five-bit records and adds 4-bit ones at
 * 256 B full / 128 B tail.  Both widths need the exact-fit tail and a
 * preloaded scale array, so the pack is always a W5 exact-fit build. */
#if PEBBLE_TIL06
#if !PEBBLE_W5 || !PEBBLE_EXACT_FIT || !PEBBLE_SCALES_RESIDENT
#error PEBBLE_TIL06 needs PEBBLE_W5, PEBBLE_EXACT_FIT and PEBBLE_SCALES_RESIDENT
#endif
#define PB_TIL06_REC      256u
#define PB_TIL06_TAIL_REC 128u
/* The mixed pack is its own record container: it clears the TIL03/TIL04
 * bits, so the group-major record paths key on flag bit 7. */
#undef PB_REC_FLAG
#define PB_REC_FLAG       PB_FLAG_TIL06
#endif

/* Bytes one record of this tensor occupies in the pack (code only: the
 * TIL05/TIL06 scale arrays live in their own region). */
static inline uint32_t pb_rec_bytes(const pb_entry *e, bool tail)
{
#if PEBBLE_TIL06
    if (e->bits == 4u)
        return tail ? PB_TIL06_TAIL_REC : PB_TIL06_REC;
#endif
    return tail ? PB_TIL04_TAIL_REC : PB_REC_STRIDE;
}

#ifndef PEBBLE_STREAM
#define PEBBLE_STREAM 0
#endif

/* PI idle attribution hook: 0 other, 1 recomb, 2 scan prep, 3 scan drain,
 * 4 matvec wait, 5 token boundary. */
void pb_pi_phase_set(int phase);
int pb_pi_phase_get(void);

void pb_rsp_init(void);
bool pb_rsp_prealloc(pb_model *m);
uint32_t pb_rsp_slots(void);
bool pb_rsp_matvec(pb_model *m, const pb_entry *e, const float *x, float *y);
uint32_t pb_rsp_commands(void);
uint32_t pb_rsp_ticks(void);
uint64_t pb_rsp_stage_ticks(void);
uint64_t pb_rsp_recomb_ticks(void);
uint64_t pb_rsp_submit_ticks(void);
#if PEBBLE_PIPELINE
uint32_t pb_rsp_early_jobs(void);
uint64_t pb_rsp_early_ticks(void);
/* PEBBLE_TIMELINE=1: RSP fence windows vs CPU recombine windows. */
uint64_t pb_tl_rsp_busy(void);
uint64_t pb_tl_recomb_in_rsp(void);
uint64_t pb_tl_submits(void);
#endif

/* Execution-order chain (same order the per-token matvecs run). */
const pb_entry *pb_rsp_successor(const pb_entry *e);
const pb_entry *pb_rsp_first(const pb_model *m);

/* Mamba2 scan ticks (state update + C dot), for the stages row. */
uint64_t pb_scan_ticks(void);
uint64_t pb_scan_prep_ticks(void);   /* scan CPU prep (quantize B/C, K) */
uint64_t pb_scan_table_ticks(void);
uint64_t pb_scan_k_ticks(void);
uint64_t pb_scan_q_ticks(void);
uint64_t pb_scan_wb_ticks(void);
uint64_t pb_scan_inv_ticks(void);
uint64_t pb_scan_kernel_ticks(void); /* scan state update + dot */
float pb_scan_max_mb(void);          /* max |wx*max|B|| seen (K range) */
uint32_t pb_scan_da_clamps(void);
uint32_t pb_scan_state_sats(void);
uint32_t pb_scan_k_clamps(void);
int32_t pb_scan_max_state(void);     /* max |state| before the +-2^23 clamp */
int32_t pb_scan_max_dotq(void);      /* max |dot >> 20| */

#if PEBBLE_RSP && PEBBLE_STREAM
/* RDRAM read-ahead ring, implemented in main.c over the pack reader.  The
 * pump starts the next group's PI DMA only when the PI is idle, so it never
 * blocks; the matvec consumes groups in execution order and releases each
 * one after the last reader (RSP fence with scale relay, otherwise CPU). */
void pb_stream_init(pb_model *m);
void pb_stream_prime(pb_model *m);
void pb_stream_pump(void);
/* Non-NULL when this tensor is held whole in RDRAM: the group's records are
 * at base + g * group_bytes and no PI read is needed. */
const uint8_t *pb_stream_resident(const pb_entry *e);
const uint8_t *pb_stream_take(pb_model *m, const pb_entry *e, uint32_t g,
                              uint32_t bytes, int *ring);
#if PEBBLE_PIPELINE
/* NULL with waiting=true means the group is queued but PI is not done yet.
 * NULL with waiting=false means use the synchronous reader. */
const uint8_t *pb_stream_try_take(const pb_entry *e, uint32_t g,
                                  uint32_t bytes, int *ring, bool *waiting);
void pb_stream_note_stall(uint32_t ticks);
#endif
void pb_stream_release(int ring);
void pb_stream_tensor_done(pb_model *m, const pb_entry *e);
bool pb_stream_enabled(void);
uint64_t pb_stream_stall_ticks(void);
uint64_t pb_stream_bytes_total(void);
uint64_t pb_stream_pi_ticks(void);
uint32_t pb_stream_slots(void);
uint32_t pb_stream_misses(void);
#else
static inline void pb_stream_pump(void) {}
#endif

#endif
