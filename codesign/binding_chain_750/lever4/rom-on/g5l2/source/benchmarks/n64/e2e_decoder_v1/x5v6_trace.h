/* X5 v6 event trace: preallocated RDRAM buffers, no printing inside the timed window. 8-byte records
 * {u32 CP0 Count, u8 type, u8 src (0 main, 1 PI ISR), u16 arg}, big-endian on the console. Main-thread and ISR events go to
 * separate single-writer buffers (the ISR can interrupt a main-thread record; one shared index would race), merged by tick
 * on the host. */
#ifndef X5V6_TRACE_H
#define X5V6_TRACE_H
#include <stdint.h>
/* Main-thread event buffer length; the overlap build raises it (its per-pass head and FFN-chunk events overflow 16384). */
#ifndef X5V6_TRACE_MAIN_CAP
#define X5V6_TRACE_MAIN_CAP 16384
#endif
#ifndef X5T_NOW
#define X5T_NOW() ((uint32_t)TICKS_READ())
#endif

enum {
    EV_NONE = 0,
    EV_PI_ISSUE = 1,       /* arg = load id k */
    EV_PI_COMPLETE = 2,    /* arg = load id k; src=1 completion seen by the ISR, 0 by a poll/dma_wait (late bound) */
    EV_ISR_ENTER = 3, EV_ISR_EXIT = 4,
    EV_SD_READ_BEG = 5, EV_SD_READ_END = 6,   /* arg = sector index 0..7 */
    EV_SD_ASYNC_ISSUE = 7, EV_SD_ASYNC_READY = 8,
    EV_RSP_SUBMIT = 9,     /* arg = kind<<12 | count (kind 0 gemv, 1 key, 2 val, 3 engram) */
    EV_RSP_WAIT_BEG = 10, EV_RSP_WAIT_END = 11,
    EV_STAGE_BEG = 12, EV_STAGE_END = 13,     /* arg = SOL5 stage id (e_stage_names) */
    EV_FENCE_BEG = 14, EV_FENCE_END = 15,     /* arg = load id k (CPU waits for load k's data) */
    EV_CACHE_BEG = 16, EV_CACHE_END = 17,     /* arg = 1 writeback, 2 invalidate, 3 wb+inv, 4 fence invalidate */
    EV_SLOT = 18,          /* arg = state<<12 | slot<<10 | k; state 1 LOADING, 2 LOADED, 3 READY (fence + cache done); k is masked to 10 bits (the full id is in PI_ISSUE/COMPLETE) */
    EV_PASS_BEG = 19, EV_PASS_END = 20,       /* arg = pass index 0..2GR-1 (compute interval, after prepare / before next) */
    EV_SD_PI_WAIT_BEG = 21, EV_SD_PI_WAIT_END = 22,  /* tokstart/forced: waiting for the in-flight PI DMA */
    EV_ENGRAM_BEG = 23, EV_ENGRAM_END = 24,   /* stand-in compute: dequant + quantize + RSP GEMV */
    EV_SD_JOB_BEG = 25, EV_SD_JOB_END = 26,   /* the 8-read SD job (arg 0 tokstart, 1 deferred, 2 forced at deadline, 3 tokstart_idle) */
    EV_SD_DEADLINE_HIT = 27,                  /* deferred job still pending at the start of layer-pass 1 */
    EV_TOKEN_BEG = 28, EV_TOKEN_END = 29,     /* arg = token index j (0 in single mode, 0..3 in steady mode) */
    EV_BRAM_COPY_BEG = 30, EV_BRAM_COPY_END = 31, /* arg = sector index; short PI DMA */
#if X5V6_OVERLAP
    EV_OVL_KEY_ISSUE = 32, EV_OVL_KEY_DONE = 33, EV_OVL_SOFTMAX = 34,
    EV_OVL_VAL_ISSUE = 35, EV_OVL_VAL_DONE = 36,
    EV_OVL_FFN_ISSUE = 37, EV_OVL_FFN_DONE = 38,
    EV_OVL_FFN_CPU_BEG = 39, EV_OVL_FFN_CPU_END = 40,
#endif
};
typedef struct { uint32_t tick; uint8_t type, src; uint16_t arg; } x5_ev;
typedef struct { x5_ev *buf; uint32_t cap, n, dropped; } x5_tbuf;

static x5_tbuf x5t_main, x5t_isr;
static volatile uint32_t x5t_on, x5t_in_isr;

static inline void x5t_reset(void) { x5t_main.n = x5t_main.dropped = 0; x5t_isr.n = x5t_isr.dropped = 0; }
static inline void x5t(uint8_t type, uint16_t arg) {
    if (!x5t_on) return;
    uint32_t now = X5T_NOW();
    x5_tbuf *b = x5t_in_isr ? &x5t_isr : &x5t_main;
    if (b->n >= b->cap) { b->dropped++; return; }
    x5_ev *e = &b->buf[b->n++];
    e->tick = now; e->type = type; e->src = (uint8_t)x5t_in_isr; e->arg = arg;
}
#endif
