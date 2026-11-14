/* Helpers shared by the two W7 ROMs (w7a_main.c decoder schedules, w7b_main.c PI ring + contention). N64 only. */
#ifndef X5V6_COMMON_H
#define X5V6_COMMON_H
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

/* rsp_gemv requires rows*4 <= DOT_BYTES; the 16,384-row LM head needs the full 64 KiB, so it is already minimal. */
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
#if defined(X5V6_PROD) && X5V6_PROD
#include "t64_rec.h"
/* Production: numeric records the host decodes (t64_rec.h); the format strings are not linked. ERROR/STATUS stay plain. */
#define w7_log(...) do { if (w7_in_window) w7_window_prints++; else T64_LOG(__VA_ARGS__); } while (0)
#else
#define w7_log(...) do { if (w7_in_window) w7_window_prints++; else t64_hwtelemetry_logf(__VA_ARGS__); } while (0)
#endif
#if defined(X5V6_PROD) && X5V6_PROD
/* Production: failure text is reduced to the step name; the formatted diagnostics (and their strings) are not linked.
 * Pass-path output is unchanged. Debug builds keep the full text below. */
static char w7_latched_error[256];
static unsigned w7_latched_error_count;
static inline void w7_step_fail_min(const char *step) {
    if (w7_in_window) {
        w7_window_prints++;
        if (++w7_latched_error_count == 1) { snprintf(w7_latched_error, sizeof(w7_latched_error), "ERROR,X5_STEP,step=%s\n", step); }
    } else t64_hwtelemetry_logf("ERROR,X5_STEP,step=%s\n", step);
}
#define X5_STEP_FAIL(step, ...) w7_step_fail_min(step)
#elif defined(W7_LATCH_IN_WINDOW_ERRORS)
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
#define X5_STEP_FAIL(step, fmt, ...) w7_step_fail(step, fmt, ##__VA_ARGS__)
#else
#define X5_STEP_FAIL(step, fmt, ...) w7_log("ERROR,X5_STEP,step=%s," fmt "\n", step, ##__VA_ARGS__)
#endif

static inline bool w7_expired(uint32_t start, uint32_t ticks) { return (uint32_t)(TICKS_READ() - start) >= ticks; }
static inline uint32_t w7_phys24(const void *p) { return PhysicalAddr(p) & 0xffffffu; }
static inline uint32_t rd32be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static inline float rdf32be(const uint8_t *p) { uint32_t u = rd32be(p); float f; memcpy(&f, &u, 4); return f; }
static inline size_t align64(size_t n) { return (n + 63u) & ~(size_t)63u; }

static inline void unpack_dots(const uint16_t *r, unsigned rows, int32_t *out) {
    for (unsigned i = 0; i < rows; i += 8) {
        const uint16_t *d = r + (i / 8) * 16;
        out[i + 0] = (int32_t)(((uint32_t)d[8] << 16) | d[0]);
        out[i + 1] = (int32_t)(((uint32_t)d[9] << 16) | d[1]);
        out[i + 2] = (int32_t)(((uint32_t)d[10] << 16) | d[2]);
        out[i + 3] = (int32_t)(((uint32_t)d[11] << 16) | d[3]);
        out[i + 4] = (int32_t)(((uint32_t)d[12] << 16) | d[4]);
        out[i + 5] = (int32_t)(((uint32_t)d[13] << 16) | d[5]);
        out[i + 6] = (int32_t)(((uint32_t)d[14] << 16) | d[6]);
        out[i + 7] = (int32_t)(((uint32_t)d[15] << 16) | d[7]);
    }
}

/* Bounded wait for an RSP syncpoint (hang rule: every hardware wait has a Count deadline). `acc` accumulates the ticks
 * the CPU spent blocked here. Interrupts must be on: syncpoints are counted by the SP interrupt handler. */
enum { W7_RSP_TIMEOUT_MS = 4000 };
static inline bool w7_sp_wait(rspq_syncpoint_t sp, uint64_t *acc) {
    uint32_t t0 = TICKS_READ();
    while (!rspq_syncpoint_check(sp))
        if (w7_expired(t0, (uint32_t)TICKS_FROM_MS(W7_RSP_TIMEOUT_MS))) return false;
    *acc += (uint32_t)(TICKS_READ() - t0);
    return true;
}
/* Queue a syncpoint behind everything queued so far and start the RSP on it. */
static inline rspq_syncpoint_t w7_sp_new(void) {
    rspq_syncpoint_t sp = rspq_syncpoint_new();
    rspq_flush();
    return sp;
}

static bool load_asset(const char *name, void **out, size_t *bytes) {
    int n = dfs_rom_size(name); uint32_t addr = dfs_rom_addr(name);
    if (n <= 0 || !addr) return false;
    uint32_t size = (uint32_t)n;
    uint8_t *buf = memalign(64, align64(size));
    if (!buf) return false;
    size_t done = 0;
    while (done < size) {
        uint32_t source = addr + (uint32_t)done;
        size_t chunk = 65536u - (source & 0xffffu);
        if (chunk > size - done) chunk = size - done;
        dma_read(buf + done, source, chunk);
        done += chunk;
    }
    data_cache_hit_invalidate(buf, align64(size));
    *out = buf; *bytes = size; return true;
}
#endif
