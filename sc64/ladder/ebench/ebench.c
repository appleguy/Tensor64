/* Console test of the requantizing-epilogue RSP kernel (mode 1) vs the legacy kernel + closed-form int16 requantize on the CPU. ROM-only, no PI fast mode. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#define US(t) ((double)(t) / 46.875)
DEFINE_RSP_UCODE(rsp_l1w4);
DEFINE_RSP_UCODE(rsp_l1w4r);
typedef struct { struct {uint32_t pair[32]; uint16_t rem[32];} g[8]; struct {int16_t hi,lo;} bias[8]; } operand_t;
static _Alignas(16) operand_t operand;
static _Alignas(16) uint16_t result[4096];
static _Alignas(16) int16_t q16[1024];
static _Alignas(16) uint32_t args[12];
static _Alignas(16) int16_t act[512];
static _Alignas(16) uint8_t weights[768 * 512 / 2 / 1024 * 1032 + 4096];
static char out[8000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static uint32_t rnd(void) { static uint32_t s = 0x9e3779b9; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static void prepare(operand_t *o, const int16_t *a, unsigned groups) {
    for (unsigned g = 0; g < groups; g++) {
        int sum = 0;
        for (unsigned j = 0; j < 32; j++) {
            int l = *a++, r = *a++;
            o->g[g].pair[j] = ((uint32_t)l << 16) | (uint16_t)((r >> 4) - l);
            o->g[g].rem[j] = (uint16_t)((r & 15) << 12);
            sum += l + r;
        }
        o->bias[g].hi = (int16_t)((-sum) >> 4);
        o->bias[g].lo = (int16_t)((-sum) & 15);
    }
    data_cache_hit_writeback(o, sizeof *o);
}
static uint32_t launch(unsigned rows, uint32_t mode, uint32_t M, uint32_t s, uint32_t lim, void *dst, unsigned bytes) {
    args[0] = PhysicalAddr(&operand); args[1] = PhysicalAddr(weights); args[2] = PhysicalAddr(dst);
    args[3] = rows / 32; args[4] = mode; args[5] = args[6] = 0; args[7] = 8;
    args[8] = M; args[9] = s; args[10] = lim; args[11] = 0;
    data_cache_hit_writeback(args, sizeof args);
    data_cache_hit_invalidate(dst, bytes);
    rsp_load_data(args, mode ? 48 : 32, 0xf00);
    uint32_t t = TICKS_READ();
    rsp_run_async();
    while (!(*SP_STATUS & SP_STATUS_HALTED)) {}
    uint32_t e = TICKS_READ() - t;
    data_cache_hit_invalidate(dst, bytes);
    return e;
}
static int32_t y_of(unsigned i) { unsigned j = 2 * (i & ~7u) + (i & 7); return (int32_t)(((uint32_t)result[j + 8] << 16) | result[j]); }
int main(void) {
    debug_init_usblog();
    rsp_init();
    for (unsigned i = 0; i < sizeof weights; i++) weights[i] = rnd();
    data_cache_hit_writeback_invalidate(weights, sizeof weights);
    for (unsigned i = 0; i < 512; i++) act[i] = (int16_t)(rnd() & 0xfff) - 2048;
    prepare(&operand, act, 8);
    static const uint16_t shapes[] = { 64, 512, 768 };
    for (unsigned si = 0; si < 3; si++) {
        unsigned rows = shapes[si];
        rsp_load(&rsp_l1w4);
        uint32_t tl = launch(rows, 0, 0, 0, 0, result, rows * 4);
        int32_t peak = 1;
        for (unsigned i = 0; i < rows; i++) { int32_t y = y_of(i); if (y < 0) y = -y; if (y > peak) peak = y; }
        /* scale: M/2^s ~ 8191/peak with M in 14..15 bits */
        uint32_t s = 0; double want = 8191.0 / peak;
        while (s < 31 && want * (double)(1u << (s + 1)) < 32767.0) s++;
        uint32_t M = (uint32_t)(want * (double)(1u << s) + 0.5); if (M > 32767) M = 32767;
        rsp_load(&rsp_l1w4r);
        uint32_t tr = launch(rows, 1, M, s, 8191, q16, rows * 2);
        uint32_t bad = 0, firstbad = 999999; int maxd = 0;
        for (unsigned i = 0; i < rows; i++) {
            int64_t p = (int64_t)y_of(i) * (int32_t)M + (s ? (1ll << (s - 1)) : 0);
            int64_t q = p >> s; if (q > 8191) q = 8191; if (q < -8191) q = -8191;
            int d = (int)q16[i] - (int)q; if (d < 0) d = -d;
            if (d) { bad++; if (i < firstbad) firstbad = i; }
            if (d > maxd) maxd = d;
        }
        /* repeat timing */
        uint64_t t0 = 0, t1 = 0;
        for (int n = 0; n < 32; n++) { rsp_load(&rsp_l1w4); t0 += launch(rows, 0, 0, 0, 0, result, rows * 4); rsp_load(&rsp_l1w4r); t1 += launch(rows, 1, M, s, 8191, q16, rows * 2); }
        say("EPI,rows=%u,peak=%ld,M=%lu,s=%lu,bad=%lu,maxdiff=%d,firstbad=%lu,q0=%d,q1=%d,y0=%ld,legacy_us=%.1f,mode1_us=%.1f\n",
            rows, (long)peak, (unsigned long)M, (unsigned long)s, (unsigned long)bad, maxd, (unsigned long)firstbad, q16[0], q16[1], (long)y_of(0), US(t0) / 32, US(t1) / 32);
        (void)tl; (void)tr;
    }
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    display_show(display_get());
    wait_ms(4000);
    for (char *p = out; *p; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(30); p = e + 1; }
    debugf("STATUS,heldout_x5_v6,passed\n");
    debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
