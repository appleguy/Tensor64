/* Helpers shared by the two W7 ROMs (w7a_main.c decoder schedules, w7b_main.c PI ring + contention). N64 only. */
#ifndef X5V5_COMMON_H
#define X5V5_COMMON_H
#include <libdragon.h>
#include <malloc.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "e2e_core.h"
#include "hardware_telemetry.h"
#include "sc64aux.h"

enum { DOT_BYTES = 65536, GUARD_BYTES = 64 };
#define PI_REG_DOM1_LAT (*(volatile uint32_t *)0xA4600014u)
#define PI_REG_DOM1_PWD (*(volatile uint32_t *)0xA4600018u)
#define PI_REG_DOM1_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PI_REG_DOM1_RLS (*(volatile uint32_t *)0xA4600020u)
#define PI_REG_DRAM (*(volatile uint32_t *)0xA4600000u)
#define PI_REG_CART (*(volatile uint32_t *)0xA4600004u)
#define PI_REG_WR_LEN (*(volatile uint32_t *)0xA460000Cu) /* cart -> RDRAM */
#define PI_REG_STATUS (*(volatile uint32_t *)0xA4600010u)
#define PI_STATUS_BUSY 3u      /* DMA busy | IO busy: the bits libdragon's dma_wait() polls */
#define PI_STATUS_DMA_BUSY 1u

/* Timed-window print guard: every log goes through w7_log(), and a log while w7_in_window is set is counted and
 * reported (the verifier requires window_prints == 0). Failure-path logs count too, but a failing run is rejected anyway. */
static volatile unsigned w7_in_window;
static unsigned w7_window_prints;
/* Count and suppress every attempted record in a timed interval; failed intervals are rejected after the window closes. */
#define w7_log(...) do { if (w7_in_window) w7_window_prints++; else t64_hwtelemetry_logf(__VA_ARGS__); } while (0)
#ifdef W7_LATCH_IN_WINDOW_ERRORS
static char w7_latched_error[256];
static unsigned w7_latched_error_count;
static inline void w7_step_fail(const char *step, const char *fmt, ...) {
    char line[256];
    va_list ap;
    va_start(ap, fmt);
    int n = snprintf(line, sizeof(line), "ERROR,X5_STEP,step=%s,", step);
    if (n >= 0 && (size_t)n < sizeof(line)) vsnprintf(line + n, sizeof(line) - (size_t)n, fmt, ap);
    va_end(ap);
    size_t used = strlen(line);
    if (used + 1 < sizeof(line)) { line[used++] = '\n'; line[used] = 0; }
    if (w7_in_window) {
        w7_window_prints++;
        w7_latched_error_count++;
        if (w7_latched_error_count == 1) { strncpy(w7_latched_error, line, sizeof(w7_latched_error) - 1); w7_latched_error[sizeof(w7_latched_error) - 1] = 0; }
    } else t64_hwtelemetry_logf("%s", line);
}
#define X5_STEP_FAIL(step, ...) w7_step_fail(step, __VA_ARGS__)
#else
#define X5_STEP_FAIL(step, ...) do { if (w7_in_window) w7_window_prints++; else t64_hwtelemetry_logf("ERROR,X5_STEP,step=%s," __VA_ARGS__, step); } while (0)
#endif
static inline void w7_window_begin(void) {
    w7_in_window = 1;
#ifdef W7_LATCH_IN_WINDOW_ERRORS
    w7_latched_error_count = 0;
    w7_latched_error[0] = 0;
#endif
}
static inline void w7_window_close_p5(void) {
    w7_in_window = 0;
#ifdef W7_LATCH_IN_WINDOW_ERRORS
    if (w7_latched_error_count) {
        t64_hwtelemetry_logf("ERROR,WINDOW_LATCHED,count=%u\n", w7_latched_error_count);
        t64_hwtelemetry_logf("%s", w7_latched_error);
    }
#endif
}

static inline bool dma_busy(void) { return (PI_REG_STATUS & PI_STATUS_BUSY) != 0; }
static inline void dma_wait(void) { while (dma_busy()) {} }

/* 64-byte align pointers for DMA and cache boundaries. */
static inline void *align64(void *p) { return (void *)(((uintptr_t)p + 63u) & ~63u); }

/* In-place scratch buffer with guards before and after. */
typedef struct {
    uint8_t *raw, *buf;
    size_t bytes;
} guarded_buf;

static inline bool guarded_alloc(guarded_buf *g, size_t payload_bytes) {
    size_t total = payload_bytes + 2 * GUARD_BYTES + 64;
    g->raw = malloc(total);
    if (!g->raw) return false;
    g->buf = align64(g->raw + GUARD_BYTES);
    g->bytes = payload_bytes;
    memset(g->buf - GUARD_BYTES, 0xA5, GUARD_BYTES);
    memset(g->buf + payload_bytes, 0x5A, GUARD_BYTES);
    return true;
}

static inline bool guarded_check(const guarded_buf *g) {
    if (!g->raw) return false;
    const uint8_t *pre = g->buf - GUARD_BYTES;
    for (size_t i = 0; i < GUARD_BYTES; ++i) if (pre[i] != 0xA5) return false;
    const uint8_t *post = g->buf + g->bytes;
    for (size_t i = 0; i < GUARD_BYTES; ++i) if (post[i] != 0x5A) return false;
    return true;
}

static inline void guarded_free(guarded_buf *g) {
    if (g->raw) free(g->raw);
    g->raw = g->buf = NULL; g->bytes = 0;
}

/* Heap high-water mark probe: how many bytes from the current heap break to the top of 8 MB RDRAM. */
static inline size_t heap_remaining(void) {
    extern char *sbrk(int);
    char *cur = sbrk(0);
    uintptr_t top = 0x80000000u + 8 * 1024 * 1024;
    return (uintptr_t)cur < top ? (size_t)(top - (uintptr_t)cur) : 0;
}

static inline uint32_t rd32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static inline bool w7_expired(uint32_t t0, uint32_t max_ticks) {
    return (uint32_t)(TICKS_READ() - t0) >= max_ticks;
}

#endif
