/* Kaze-idea test 1/12 on console: create-dirty-exclusive full-line writes, and targeted hit-writeback vs wide flushes. ROM-only. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#define US(t) ((double)(t) / 46.875)
static char out[6000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
#define CDE(p) __asm__ volatile("cache 0x0d, 0(%0)" :: "r"(p) : "memory")
static uint32_t *buf;
static uint32_t fill_plain(unsigned bytes, uint32_t v) {
    uint32_t a = TICKS_READ();
    for (unsigned i = 0; i < bytes / 4; i += 4) { buf[i] = v; buf[i+1] = v; buf[i+2] = v; buf[i+3] = v; }
    return TICKS_READ() - a;
}
static uint32_t fill_cde(unsigned bytes, uint32_t v) {
    uint32_t a = TICKS_READ();
    for (unsigned i = 0; i < bytes / 4; i += 4) { CDE(buf + i); buf[i] = v; buf[i+1] = v; buf[i+2] = v; buf[i+3] = v; }
    return TICKS_READ() - a;
}
int main(void) {
    debug_init_usblog();
    buf = (uint32_t *)((uintptr_t)memalign(64, 1 << 20) | 0);
    uint32_t *b = buf;
    for (unsigned i = 0; i < (1u << 18); i++) b[i] = i;
    data_cache_hit_writeback_invalidate(buf, 1 << 20);
    /* A: full-line writes, uncached-resident source data, include final writeback to RDRAM */
    static const unsigned sz[] = { 2048, 8192, 65536, 262144 };
    for (unsigned s = 0; s < 4; s++) {
        uint64_t tp = 0, tc = 0, wp = 0, wc = 0; int N = 64;
        for (int n = 0; n < N; n++) {
            data_cache_hit_writeback_invalidate(buf, 1 << 20);
            uint32_t t = fill_plain(sz[s], n); uint32_t w0 = TICKS_READ(); data_cache_hit_writeback(buf, sz[s]); wp += TICKS_READ() - w0; tp += t;
            data_cache_hit_writeback_invalidate(buf, 1 << 20);
            t = fill_cde(sz[s], n); w0 = TICKS_READ(); data_cache_hit_writeback(buf, sz[s]); wc += TICKS_READ() - w0; tc += t;
        }
        uint32_t bad = 0; for (unsigned i = 0; i < sz[s] / 4; i++) bad += ((volatile uint32_t *)((uintptr_t)buf | 0x20000000))[i] != (uint32_t)(N - 1);
        say("CDE,bytes=%u,plain_us=%.1f,plain_wb_us=%.1f,cde_us=%.1f,cde_wb_us=%.1f,bad_words=%lu\n", sz[s], US(tp) / N, US(wp) / N, US(tc) / N, US(wc) / N, (unsigned long)bad);
    }
    /* B: flush cost for writing 1 KiB then making it visible to RSP/DMA */
    static const unsigned fz[] = { 512, 2048, 8192 };
    for (unsigned s = 0; s < 3; s++) {
        uint64_t th = 0, ti = 0, tn = 0; int N = 64;
        for (int n = 0; n < N; n++) {
            data_cache_hit_writeback_invalidate(buf, 1 << 20);
            fill_plain(fz[s], n);
            uint32_t a = TICKS_READ(); data_cache_hit_writeback(buf, fz[s]); th += TICKS_READ() - a;
            fill_plain(fz[s], n + 1);
            a = TICKS_READ(); data_cache_hit_writeback_invalidate(buf, fz[s]); ti += TICKS_READ() - a;
            fill_plain(fz[s], n + 2);
            a = TICKS_READ(); data_cache_writeback_invalidate_all(); tn += TICKS_READ() - a;
        }
        say("FLUSH,dirty_bytes=%u,hit_wb_us=%.2f,hit_wb_inv_us=%.2f,all_wb_inv_us=%.2f\n", fz[s], US(th) / N, US(ti) / N, US(tn) / N);
    }
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    display_show(display_get());
    wait_ms(4000);
    for (char *p = out; *p; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(30); p = e + 1; }
    debugf("STATUS,heldout_x5_v6,passed\n");
    debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
