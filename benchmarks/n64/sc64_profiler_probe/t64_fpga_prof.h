/* Reusable SC64 FPGA PI profiler helper (bitstream 4d450c6e867a), extracted from main.c (mode 3 pattern).
 * Header-only, no libdragon dependency beyond uint types; the caller supplies the log sink.
 * Usage per sampled unit:  t64prof_unlock() once; t64prof_arm(); <unit's PI DMAs>; t64prof_stop();
 * then, OUTSIDE any timed window, t64prof_dump(sink, ctx, tag) to print and re-idle.
 * All PI MMIO uses 32-bit accesses and drains PI_STATUS after writes (posted-write echo fix, ac65eb1d). */
#ifndef T64_FPGA_PROF_H
#define T64_FPGA_PROF_H
#include <stdint.h>

#define T64PROF_BASE 0xBFFF0100u
#define T64PROF_MAX_RECORDS 4u

static inline uint16_t t64prof_rd(unsigned o) {
    uint32_t w = *(volatile uint32_t *)(T64PROF_BASE + (o & ~3u));
    return (o & 2u) ? (uint16_t)w : (uint16_t)(w >> 16);
}
/* o==0: status/control (upper half); otherwise record index (lower half). */
static inline void t64prof_wr(unsigned o, uint16_t v) {
    *(volatile uint32_t *)T64PROF_BASE = o == 0 ? (uint32_t)v << 16 : (uint32_t)v;
    while (*(volatile uint32_t *)0xA4600010u & 3u) {}
}
static inline uint32_t t64prof_rd32(unsigned off) { return t64prof_rd(off) | ((uint32_t)t64prof_rd(off + 2) << 16); }
static inline int t64prof_idle(void) {
    for (unsigned i = 0; i < 100000; ++i) if (!(t64prof_rd(0) & 12)) return 1;
    return 0;
}
/* Unlock handshake; returns 1 when ID reads SCv2 and the profiler is idle. Needs <libdragon.h> io_write/io_read. */
static inline int t64prof_unlock(void) {
    *(volatile uint32_t *)0xBFFF0010u = 0; *(volatile uint32_t *)0xBFFF0010u = 0x5f554e4c;
    *(volatile uint32_t *)0xBFFF0010u = 0x4f434b5f;
    while (*(volatile uint32_t *)0xA4600010u & 3u) {}
    return *(volatile uint32_t *)0xBFFF000Cu == 0x53437632u && t64prof_idle();
}
/* Returns 1 if armed (status bit 1 set). Adds ~1 PI write + 1 read; profiler is timing-transparent once armed. */
static inline int t64prof_arm(void) { t64prof_wr(0, 1); return (t64prof_rd(0) & 2) != 0; }
static inline int t64prof_stop(void) { t64prof_wr(0, 2); return t64prof_idle(); }

typedef void (*t64prof_sink)(void *ctx, const char *line);
/* Print META + up to 4 REC lines in the same format decode.py parses, prefixed with tag (e.g. "tok=3,unit=ffn_e2"). */
static inline int t64prof_dump(t64prof_sink sink, void *ctx, const char *tag, char *line, unsigned cap,
                               int (*fmt)(char *, unsigned, const char *, ...)) {
    unsigned status = t64prof_rd(0), records = t64prof_rd(6);
    int n = fmt(line, cap, "T64PROF,META,%s,status=%u,records=%u,loss=%u,waits=%u,failures=%u",
                tag, status, records, (unsigned)t64prof_rd32(8), (unsigned)t64prof_rd32(12), (unsigned)t64prof_rd32(16));
    (void)n; sink(ctx, line);
    if (records > T64PROF_MAX_RECORDS || (status & 14)) return 0;
    for (unsigned i = 0; i < records; ++i) {
        int pos = fmt(line, cap, "T64PROF,REC,%s,%u", tag, i);
        for (unsigned j = 0; j < 16; ++j) {
            t64prof_wr(2, (uint16_t)(i * 16 + j));
            pos += fmt(line + pos, cap - pos, ",%04x", t64prof_rd(4));
        }
        sink(ctx, line);
    }
    return 1;
}
#endif
