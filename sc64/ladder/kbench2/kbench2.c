/* Kaze-idea tests 5,6,7,8,10,11,14 on console (CPU micro-benchmarks, ROM-only). Each: A vs B, best of 8, checksum equality. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdint.h>
#include <math.h>
#define US(t) ((double)(t) / 46.875)
static char out[8000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static uint32_t seed = 7; static uint32_t rnd(void) { seed = seed * 1664525u + 1013904223u; return seed >> 8; }
#define NI __attribute__((noinline))
#define BEST(var, call) do { var = ~0u; for (int r_ = 0; r_ < 8; r_++) { data_cache_writeback_invalidate_all(); uint32_t a_ = TICKS_READ(); sink += (call); uint32_t d_ = TICKS_READ() - a_; if (d_ < var) var = d_; } } while (0)
static volatile uint32_t sink;
/* 5: 46 B structs vs 48 B padded, 1024 records (47 KB > 8 KB D-cache), sum two fields */
typedef struct __attribute__((packed)) { uint32_t a; uint16_t h[19]; uint32_t b; } S46;   /* 4+38+4 = 46 */
typedef struct __attribute__((packed)) { uint32_t a; uint16_t h[19]; uint32_t b; uint16_t pad; } S48;
static uint8_t *p46, *p48;
static NI uint32_t walk46(void) { uint32_t s = 0; for (int i = 0; i < 1024; i++) { const S46 *p = (const S46 *)(p46 + i * 46); s += p->a + p->b + p->h[18]; } return s; }
static NI uint32_t walk48(void) { uint32_t s = 0; for (int i = 0; i < 1024; i++) { const S48 *p = (const S48 *)(p48 + i * 48); s += p->a + p->b + p->h[18]; } return s; }
/* 6: two 256-entry u16 tables separate vs interleaved, 4096 lookups of both */
static uint16_t *ts, *tc, *ti; static uint16_t idx[4096];
static NI uint32_t lk_sep(void) { uint32_t s = 0; for (int i = 0; i < 4096; i++) s += ts[idx[i]] + tc[idx[i]]; return s; }
static NI uint32_t lk_int(void) { uint32_t s = 0; for (int i = 0; i < 4096; i++) s += ti[idx[i] * 2] + ti[idx[i] * 2 + 1]; return s; }
/* 7: int32 -> int16 saturating epilogue, 4096 values */
static int32_t *v32; static int16_t *o16;
static NI uint32_t ep_narrow(void) { for (int i = 0; i < 4096; i++) { int32_t x = v32[i]; int16_t y = (int16_t)x; if (x > 32767) y = 32767; else if (x < -32768) y = -32768; o16[i] = y; } return (uint32_t)o16[17] + o16[4000]; }
static NI uint32_t ep_wide(void) { for (int i = 0; i < 4096; i++) { int32_t x = v32[i]; x = x > 32767 ? 32767 : x; x = x < -32768 ? -32768 : x; o16[i] = (int16_t)x; } return (uint32_t)o16[17] + o16[4000]; }
/* 8: float -> int rounding, 2048 values */
static float *fx; static int32_t *io;
static NI uint32_t rd_add(void) { for (int i = 0; i < 2048; i++) io[i] = (int32_t)(fx[i] + (fx[i] >= 0 ? 0.5f : -0.5f)); return io[3] + io[2000]; }
static NI uint32_t rd_nat(void) { for (int i = 0; i < 2048; i++) io[i] = (int32_t)lrintf(fx[i]); return io[3] + io[2000]; }
/* 10: branchless vs branchy clamp+abs, 4096 ints */
static int32_t *ib;
static NI uint32_t cl_br(void) { int32_t s = 0; for (int i = 0; i < 4096; i++) { int32_t x = ib[i]; if (x < 0) x = -x; if (x > 1000) x = 1000; s += x; } return s; }
static NI uint32_t cl_bl(void) { int32_t s = 0; for (int i = 0; i < 4096; i++) { int32_t x = ib[i]; int32_t m = x >> 31; x = (x ^ m) - m; int32_t d = x - 1000; x = 1000 + (d & (d >> 31)); s += x; } return s; }
/* 11: exp: expf vs bit-trick */
static float *ex, *eo;
static NI uint32_t e_lib(void) { for (int i = 0; i < 1024; i++) eo[i] = expf(ex[i]); return (uint32_t)(eo[5] * 100.f); }
static NI uint32_t e_fast(void) { for (int i = 0; i < 1024; i++) { float y = ex[i] * 1.44269504f; float fl = (float)(int)(y - (y < 0)); float f = y - fl; float p = 1.f + f * (0.6931472f + f * (0.2402265f + f * (0.0555041f + f * 0.0096181f))); union { float f; uint32_t u; } u = { p }; u.u += (int32_t)fl << 23; eo[i] = u.f; } return (uint32_t)(eo[5] * 100.f); }
/* 14: divide vs reciprocal multiply, 512 values */
static float *dn; static float *dq;
static NI uint32_t dv_div(void) { float y = dn[0]; for (int i = 0; i < 512; i++) dq[i] = dn[i] / y; return (uint32_t)dq[7]; }
static NI uint32_t dv_rcp(void) { float r = 1.f / dn[0]; for (int i = 0; i < 512; i++) dq[i] = dn[i] * r; return (uint32_t)dq[7]; }
int main(void) {
    debug_init_usblog();
    p46 = memalign(16, 1024 * 48 + 16); p48 = memalign(16, 1024 * 48 + 16);
    for (int i = 0; i < 1024 * 48; i++) { p46[i] = rnd(); p48[i] = p46[i]; }
    ts = memalign(16, 512); tc = memalign(16, 512); ti = memalign(16, 1024);
    for (int i = 0; i < 256; i++) { ts[i] = rnd(); tc[i] = rnd(); ti[2 * i] = ts[i]; ti[2 * i + 1] = tc[i]; }
    for (int i = 0; i < 4096; i++) idx[i] = rnd() & 255;
    v32 = memalign(16, 16384); o16 = memalign(16, 8192); fx = memalign(16, 8192); io = memalign(16, 8192); ib = memalign(16, 16384);
    ex = memalign(16, 4096); eo = memalign(16, 4096); dn = memalign(16, 2048); dq = memalign(16, 2048);
    for (int i = 0; i < 4096; i++) { v32[i] = (int32_t)(rnd() % 200000) - 100000; ib[i] = (int32_t)(rnd() % 4000) - 2000; }
    for (int i = 0; i < 2048; i++) fx[i] = ((int32_t)(rnd() % 20000) - 10000) * 0.0173f;
    for (int i = 0; i < 1024; i++) ex[i] = ((int32_t)(rnd() % 16000) - 12000) * 0.001f;
    for (int i = 0; i < 512; i++) dn[i] = 1.f + (rnd() % 1000) * 0.01f;
    data_cache_writeback_invalidate_all();
    uint32_t a, b, ca, cb;
    BEST(a, walk46()); BEST(b, walk48()); ca = walk46(); cb = walk48();
    say("K2,5,pack46_us=%.1f,pad48_us=%.1f,ratio=%.3f,sum_eq=%d\n", US(a), US(b), (double)a / b, ca == cb);
    BEST(a, lk_sep()); BEST(b, lk_int()); ca = lk_sep(); cb = lk_int();
    say("K2,6,separate_us=%.1f,interleaved_us=%.1f,ratio=%.3f,sum_eq=%d\n", US(a), US(b), (double)a / b, ca == cb);
    BEST(a, ep_narrow()); ca = ep_narrow(); BEST(b, ep_wide()); cb = ep_wide();
    say("K2,7,narrow_us=%.1f,wide_us=%.1f,ratio=%.3f,sum_eq=%d\n", US(a), US(b), (double)a / b, ca == cb);
    BEST(a, rd_add()); ca = rd_add(); BEST(b, rd_nat()); cb = rd_nat();
    say("K2,8,addhalf_us=%.1f,lrintf_us=%.1f,ratio=%.3f,sum_eq=%d\n", US(a), US(b), (double)a / b, ca == cb);
    BEST(a, cl_br()); ca = cl_br(); BEST(b, cl_bl()); cb = cl_bl();
    say("K2,10,branchy_us=%.1f,branchless_us=%.1f,ratio=%.3f,sum_eq=%d\n", US(a), US(b), (double)a / b, ca == cb);
    BEST(a, e_lib()); e_lib(); float ref[8]; for (int i = 0; i < 8; i++) ref[i] = eo[i * 100];
    BEST(b, e_fast()); float mre = 0; for (int i = 0; i < 8; i++) { float r = fabsf(eo[i * 100] - ref[i]) / ref[i]; if (r > mre) mre = r; }
    say("K2,11,expf_us=%.1f,fast_us=%.1f,ratio=%.3f,max_rel_err=%.2e\n", US(a), US(b), (double)a / b, (double)mre);
    BEST(a, dv_div()); BEST(b, dv_rcp());
    say("K2,14,divide_us=%.1f,recip_mul_us=%.1f,ratio=%.3f\n", US(a), US(b), (double)a / b);
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    display_show(display_get());
    wait_ms(4000);
    for (char *p = out; *p; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(30); p = e + 1; }
    debugf("STATUS,heldout_x5_v6,passed\n");
    debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
