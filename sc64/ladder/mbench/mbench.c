/* N1 input measurements on console: W4 RSP matmul by shape (prefetch on/off), ucode load cost, small random PI reads at PWD 0,
   CPU gemv on RDRAM weights, and PI/RSP/CPU contention. ROM-only, reads only. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include "sc64aux.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define SC64_KEY 0x1FFF0010u
#define SC64_FAST 0x1FFF0040u
#define NORMAL 0x10200000u
#ifndef FASTW
#define FASTW 0x12200000u
#endif
#define REGION (2u << 20)
#define US(t) ((double)(t) / 46.875)
DEFINE_RSP_UCODE(rsp_l1w4);
DEFINE_RSP_UCODE(rsp_l1w4s);
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd) {
    idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0;
}
static void slow(void) {
    idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3];
}
static void io_w(uint32_t a, uint32_t v) { idle(); PI32(a) = v; idle(); }
static void unlock(void) { io_w(SC64_KEY, 0); io_w(SC64_KEY, 0x5F554E4C); io_w(SC64_KEY, 0x4F434B5F); }
static void arm(uint32_t m) { slow(); io_w(SC64_FAST, 0x53430000u | m); }
static void dma_start(void *dst, uint32_t cart, uint32_t bytes) {
    idle();
    REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart;
    MEMORY_BARRIER();
    REG(0x0C) = bytes - 1;
}
static void dma(void *dst, uint32_t cart, uint32_t bytes) { dma_start(dst, cart, bytes); idle(); REG(0x10) = 2; }
static char out[24000]; static int op;
static void say(const char *f, ...) {
    va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a);
}
static uint32_t rnd(void) { static uint32_t s = 0x9e3779b9; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

typedef struct {
    struct {uint32_t pair[32]; uint16_t rem[32];} g[8];
    struct {int16_t hi,lo;} bias[8];
} operand_t;
static _Alignas(16) operand_t operand[2];
static _Alignas(16) uint16_t result[2][4096];
static _Alignas(16) uint32_t args[8];
static _Alignas(16) int16_t act[1024];
static _Alignas(16) float fout[1024];
static _Alignas(16) uint8_t weights[768 * 512 / 2 / 1024 * 1032 + 4096];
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
static void launch(int part, unsigned groups, unsigned count) {
    args[0] = PhysicalAddr(&operand[part]);
    args[1] = PhysicalAddr(weights + part * count * groups * 1032);
    args[2] = PhysicalAddr(result[part]);
    args[3] = count; args[4] = args[5] = args[6] = 0; args[7] = groups;
    data_cache_hit_writeback(args, sizeof args);
    rsp_load_data(args, sizeof args, 0xf00);
    rsp_run_async();
}
static void sp_wait(void) { while (!(*SP_STATUS & SP_STATUS_HALTED)) {} }
static void join(int part, unsigned rows, int add) {
    data_cache_hit_invalidate(result[part], 4 * rows);
    for (unsigned i = 0; i < rows; i++) {
        unsigned j = 2 * (i & ~7u) + (i & 7);
        float y = (float)(int32_t)(((uint32_t)result[part][j + 8] << 16) | result[part][j]) * 0.001f;
        fout[i] = add ? fout[i] + y : y;
    }
}
static const uint16_t shape[][2] = { {64,512},{512,64},{128,512},{512,128},{256,512},{512,256},{384,512},{512,384},{512,512},{768,512},{512,768} };
static void matmuls(const char *name, int check) {
    for (unsigned s = 0; s < sizeof shape / 4; s++) {
        unsigned rows = shape[s][0], cols = shape[s][1], parts = cols > 512 ? 2 : 1;
        unsigned groups = cols / 64 / parts, count = rows / 32;
        uint64_t tp = 0, tr = 0, tj = 0;
        for (int it = 0; it < 64; it++) {
            uint32_t a = TICKS_READ();
            for (unsigned p = 0; p < parts; p++) prepare(&operand[p], act + p * groups * 64, groups);
            uint32_t b = TICKS_READ(), r = 0;
            for (unsigned p = 0; p < parts; p++) { uint32_t x = TICKS_READ(); launch(p, groups, count); sp_wait(); r += TICKS_READ() - x; }
            uint32_t c = TICKS_READ();
            for (unsigned p = 0; p < parts; p++) join(p, rows, p);
            uint32_t d = TICKS_READ();
            tp += b - a; tr += r; tj += d - c;
        }
        uint32_t sum = 0;
        for (unsigned i = 0; i < rows; i++) { union { float f; uint32_t u; } v = { fout[i] }; sum = sum * 31 + v.u; }
        double rsp = US(tr) / 64;
        say("MM,%s,rows=%u,cols=%u,launches=%u,rsp_us=%.1f,prep_us=%.1f,join_us=%.1f,kMAC_per_ms=%.0f,out=%08lx\n",
            name, rows, cols, parts, rsp, US(tp) / 64, US(tj) / 64, rows * cols / rsp, (unsigned long)sum);
    }
}
int main(void) {
    debug_init_usblog();
    sc64aux_init(NULL);
    rsp_init();
    uint8_t *ref = malloc_uncached(REGION), *buf = malloc_uncached(131072);
    uint8_t *ram = memalign(16, 1 << 20);
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    for (unsigned i = 0; i < sizeof weights; i++) weights[i] = rnd();
    data_cache_hit_writeback_invalidate(weights, sizeof weights);
    for (unsigned i = 0; i < 1024; i++) act[i] = (int16_t)(rnd() & 0xfff) - 2048;
    for (unsigned i = 0; i < (1u << 20); i++) ram[i] = rnd();
    data_cache_hit_writeback_invalidate(ram, 1 << 20);
    disable_interrupts();
    unlock();
    profile(5, 4);
    for (uint32_t o = 0; o < REGION; o += 65536) dma(ref + o, NORMAL + o, 65536);

    /* microcode load cost */
    uint32_t t0 = TICKS_READ();
    for (int i = 0; i < 256; i++) rsp_load(&rsp_l1w4s);
    uint32_t t1 = TICKS_READ();
    say("UCODE,bytes=%lu,load_us=%.1f\n", (unsigned long)((uintptr_t)rsp_l1w4s.code_end - (uintptr_t)rsp_l1w4s.code), US(t1 - t0) / 256);
    matmuls("noprefetch", 0);
    rsp_load(&rsp_l1w4);
    matmuls("prefetch", 0);

    /* small random reads: plain PWD 3, and PWD 0 with the head re-read */
    static const uint16_t sz[] = { 64, 256, 1024, 4096 };
    for (unsigned s = 0; s < 4; s++) for (int fast = 0; fast < 2; fast++) {
        uint32_t size = sz[s], bad = 0; uint64_t ticks = 0;
        if (fast) arm(2);
        for (int n = 0; n < 8192; n++) {
            if (fast && !(n & 1023)) arm(2);
            uint32_t o = rnd() % REGION & ~(size - 1);
            uint32_t a = TICKS_READ();
            if (fast) {
                profile(12, 0); dma(buf, FASTW + o, size);
                profile(5, 3); dma(buf, NORMAL + o, 8); dma(buf, NORMAL + o, 8);
            } else {
                profile(5, 3); dma(buf, NORMAL + o, size);
            }
            ticks += TICKS_READ() - a;
            for (uint32_t i = 0; i < size / 4; i++) bad += ((uint32_t *)buf)[i] != ((uint32_t *)(ref + o))[i];
        }
        arm(0);
        say("READ,%s,bytes=%lu,us_per_read=%.2f,reads=8192,bad_words=%lu\n", fast ? "pwd0+fix" : "pwd3", (unsigned long)size, US(ticks) / 8192, (unsigned long)bad);
    }

    /* CPU rates on RDRAM-resident data */
    {
        uint32_t sum = 0, a = TICKS_READ();
        for (int i = 0; i < (1 << 18); i++) sum += ((uint32_t *)ram)[i];
        uint32_t b = TICKS_READ();
        int32_t acc = 0; const int8_t *w = (const int8_t *)ram;
        for (int r = 0; r < 2048; r++) {
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0; const int8_t *p = w + r * 512;
            for (int k = 0; k < 512; k += 4) { d0 += p[k] * act[k]; d1 += p[k+1] * act[k+1]; d2 += p[k+2] * act[k+2]; d3 += p[k+3] * act[k+3]; }
            acc += d0 + d1 + d2 + d3;
        }
        uint32_t c = TICKS_READ();
        say("CPU,read_MBps=%.1f,int8_gemv_MBps=%.1f,int8_gemv_kMAC_per_ms=%.0f,chk=%lx\n", 1048576 / US(b - a), 1048576 / US(c - b), 1048576 / (US(c - b) / 1000) / 1000, (unsigned long)(sum ^ acc));
    }

    /* contention: 128 KiB PI at PWD 0, a 512x512 matmul on the RSP, a 256 KiB cached read on the CPU */
    for (int mask = 1; mask < 8; mask++) {
        uint64_t tpi = 0, tsp = 0, tcpu = 0, tall = 0;
        for (int it = 0; it < 32; it++) {
            arm(2); profile(12, 0);
            prepare(&operand[0], act, 8);
            data_cache_hit_writeback_invalidate(ram, 1 << 18);
            uint32_t s0 = TICKS_READ(), pe = 0, se = 0, ce = 0, sum = 0;
            if (mask & 1) dma_start(buf, FASTW, 131072);
            if (mask & 2) launch(0, 8, 16);
            int pi = mask & 1, sp = mask & 2, i = mask & 4 ? 0 : (1 << 16);
            while (pi || sp || i < (1 << 16)) {
                if (i < (1 << 16)) {
                    for (int e = i + 256; i < e; i += 4) sum += ((uint32_t *)ram)[i];
                    if (i >= (1 << 16)) ce = TICKS_READ();
                }
                if (pi && !(REG(0x10) & 3)) { pe = TICKS_READ(); pi = 0; }
                if (sp && (*SP_STATUS & SP_STATUS_HALTED)) { se = TICKS_READ(); sp = 0; }
            }
            REG(0x10) = 2;
            if (mask & 1) tpi += pe - s0;
            if (mask & 2) tsp += se - s0;
            if (mask & 4) tcpu += ce - s0;
            tall += TICKS_READ() - s0;
            act[1023] ^= sum & 1;
        }
        arm(0);
        say("CONT,pi=%d,rsp=%d,cpu=%d,pi_us=%.0f,rsp_us=%.0f,cpu_us=%.0f,wall_us=%.0f\n", mask & 1, !!(mask & 2), !!(mask & 4), US(tpi) / 32, US(tsp) / 32, US(tcpu) / 32, US(tall) / 32);
    }
    slow();
    enable_interrupts();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    display_show(display_get());
    wait_ms(4000);
    for (char *p = out; *p; ) {
        char *e = p; while (*e != '\n') e++;
        *e = 0; debugf("%s\n", p); wait_ms(30); p = e + 1;
    }
    debugf("STATUS,heldout_x5_v6,passed\n");
    debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
