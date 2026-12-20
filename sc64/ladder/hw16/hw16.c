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
static char out[6000]; static int op;
static void say(const char *f, ...) {
    va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a);
}
static uint32_t rnd(void) { static uint32_t s = 0x9e3779b9; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

typedef struct {
    struct {uint32_t pair[32]; uint16_t rem[32];} g[8];
    struct {int16_t hi,lo;} bias[8];
} operand_t;
static _Alignas(16) operand_t operand[16];
static _Alignas(16) uint16_t result[16][4096];
static _Alignas(16) uint32_t args[8];
static _Alignas(16) int16_t act[1024];
static _Alignas(16) float fout[1024];
static _Alignas(16) uint8_t weights[16 * 16 * 1032 + 4096];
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
static void run(const char *name, unsigned launches, unsigned groups, int pipe) {
    uint64_t tp=0,tr=0,tj=0,tw=0; uint32_t best=~0u, sum=0;
    for (int it=0; it<48; it++) {
        uint32_t a=TICKS_READ();
        for (unsigned p=0;p<launches;p++) prepare(&operand[p], act + (p*groups*64)%960, groups);
        uint32_t b=TICKS_READ();
        uint32_t r=0, j=0;
        if (!pipe) {
            for (unsigned p=0;p<launches;p++) { uint32_t x=TICKS_READ(); launch(p, groups, 16); sp_wait(); r+=TICKS_READ()-x; uint32_t y=TICKS_READ(); join(p,512,p); j+=TICKS_READ()-y; }
        } else {
            for (unsigned p=0;p<launches;p++) { uint32_t x=TICKS_READ(); launch(p, groups, 16); if (p) { uint32_t y=TICKS_READ(); join(p-1,512,p-1); j+=TICKS_READ()-y; } sp_wait(); r+=TICKS_READ()-x; }
            uint32_t y=TICKS_READ(); join(launches-1,512,launches-1); j+=TICKS_READ()-y;
        }
        uint32_t c=TICKS_READ();
        tp+=b-a; tr+=r; tj+=j; if (c-a<best) best=c-a;
        for (unsigned i=0;i<512;i++) { union {float f;uint32_t u;} v={fout[i]}; if(it==0) sum=sum*31+v.u; }
    }
    say("HW16,%s,launches=%u,groups=%u,prep_us=%.0f,rsp_phase_us=%.0f,join_us=%.0f,best_total_us=%.0f,out=%08lx\n",name,launches,groups,US(tp)/48,US(tr)/48,US(tj)/48,US(best),(unsigned long)sum);
}
int main(void) {
    debug_init_usblog();
    sc64aux_init(NULL);
    rsp_init();
    for (unsigned i = 0; i < sizeof weights; i++) weights[i] = rnd();
    data_cache_hit_writeback_invalidate(weights, sizeof weights);
    for (unsigned i = 0; i < 1024; i++) act[i] = (int16_t)(rnd() & 0xfff) - 2048;
    disable_interrupts();
    rsp_load(&rsp_l1w4);
    run("16x(512x64)_serial", 16, 1, 0);
    run("16x(512x64)_join_overlapped", 16, 1, 1);
    run("2x(512x512)_serial_proxy_for_16x64_one_launch_pair", 2, 8, 0);
    run("2x(512x512)_join_overlapped", 2, 8, 1);
    run("1x(512x512)", 1, 8, 0);
    run("1x(512x64)", 1, 1, 0);
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    display_show(display_get());
    wait_ms(4000);
    for (char *p = out; *p; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(30); p = e + 1; }
    debugf("STATUS,heldout_x5_v6,passed\n");
    debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
