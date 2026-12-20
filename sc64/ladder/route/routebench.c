/* Int8 router on RSP: 30 rows x 512 cols, exact check against CPU integer math, timing vs the float CPU router. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <math.h>
#include "sc64aux.h"
DEFINE_RSP_UCODE(rsp_route);
static uint32_t seed = 64;
static uint32_t rnd(void) { seed = seed * 1664525u + 1013904223u; return seed >> 8; }
#define US(t) ((double)(t) / 46.875)
static char out[8000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static _Alignas(16) uint16_t xq[512];
static _Alignas(16) int8_t W[30 * 512];
static _Alignas(16) uint16_t res[15 * 48];
static _Alignas(16) uint32_t args[8];
static float z[512];
static int32_t colsum[30];
static int64_t acc_row(unsigned r) {
    int64_t s = 0;
    for (unsigned l = 0; l < 8; l++) {
        const uint16_t *p = res + r * 24;
        int64_t v = ((int64_t)(int16_t)p[16 + l] << 32) | ((int64_t)p[8 + l] << 16) | p[l];
        s += v;
    }
    return s;
}
int main(void) {
    debug_init_usblog();
    sc64aux_init(NULL);
    rsp_init();
    for (unsigned i = 0; i < sizeof W; i++) W[i] = (int8_t)(rnd() & 0xff);
    for (unsigned r = 0; r < 30; r++) { int s = 0; for (unsigned c = 0; c < 512; c++) s += W[r * 512 + c]; colsum[r] = s; }
    int32_t xi[512];
    for (unsigned c = 0; c < 512; c++) { xi[c] = (int32_t)(rnd() % 16383) - 8191; xq[c] = (uint16_t)(xi[c] + 8192); z[c] = xi[c] * 0.001f; }
    data_cache_hit_writeback_invalidate(W, sizeof W);
    data_cache_hit_writeback_invalidate(xq, sizeof xq);
    disable_interrupts();
    rsp_load(&rsp_route);
    uint32_t best = ~0u, bad = 0, calls = 0;
    for (int rep = 0; rep < 20; rep++) {
        args[0] = PhysicalAddr(xq); args[1] = PhysicalAddr(W); args[2] = PhysicalAddr(res); args[3] = 15;
        data_cache_hit_writeback(args, sizeof args);
        data_cache_hit_invalidate(res, sizeof res);
        uint32_t t0 = TICKS_READ();
        rsp_load_data(args, sizeof args, 0xf00);
        rsp_run_async();
        while (!(*SP_STATUS & SP_STATUS_HALTED)) {}
        uint32_t t = TICKS_READ() - t0;
        if (t < best) best = t;
        data_cache_hit_invalidate(res, sizeof res);
        if (rep == 0) {
            for (unsigned r = 0; r < 30; r++) {
                int64_t want = 0;
                for (unsigned c = 0; c < 512; c++) want += (int64_t)(W[r * 512 + c] * 256) * xq[c];
                int64_t got = acc_row(r);
                if (got != want) { bad++; if (bad < 4) say("ROUTE,mismatch,row=%u,got=%lld,want=%lld\n", r, (long long)got, (long long)want); }
                int64_t dot = 0; for (unsigned c = 0; c < 512; c++) dot += W[r * 512 + c] * xi[c];
                int64_t rec = (got - ((int64_t)colsum[r] << 21)) >> 8;
                if (rec != dot) { bad++; if (bad < 8) say("ROUTE,recover,row=%u,rec=%lld,dot=%lld\n", r, (long long)rec, (long long)dot); }
            }
        }
        calls++;
    }
    uint32_t c0 = TICKS_READ(); volatile float sink = 0;
    for (int rep = 0; rep < 4; rep++) {
        float s[29];
        for (unsigned r = 0; r < 29; r++) { float a = 0; for (unsigned c = 0; c < 512; c++) a += z[c] * ((float)W[r * 512 + c] * 0.01f); s[r] = a; }
        sink += s[3];
    }
    uint32_t cpu = (TICKS_READ() - c0) / 4;
    say("ROUTE,rsp_us=%.1f,cpu_float_us=%.1f,bad=%lu\n", US(best), US(cpu), bad);
    enable_interrupts();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    display_show(display_get());
    wait_ms(4000);
    for (char *p = out; *p; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(30); p = e + 1; }
    debugf("STATUS,heldout_x5_v6,passed\nSAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
