/* RSP weight-format GEMV slab timings (8 rows x 128 cols per slab).
 * Prints T64BENCH lines.  Ticks are CPU COP0 Count (46.875 MHz nominal);
 * rsp_cyc = ticks*4/3 (RSP 62.5 MHz).  Build-only lane: run via sc64_session. */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_wfmt_w16);
DEFINE_RSP_UCODE(rsp_wfmt_w8_lpv);
DEFINE_RSP_UCODE(rsp_wfmt_w8_luv);
DEFINE_RSP_UCODE(rsp_wfmt_w4_serial);
DEFINE_RSP_UCODE(rsp_wfmt_w4_grouped);
DEFINE_RSP_UCODE(rsp_wfmt_w4_swpipe);
DEFINE_RSP_UCODE(rsp_wfmt_w4_dualfill);

#define NC 128
#define X_OFF 0x100
#define OUT_OFF 0x200
#define W_OFF 0x300
#define CONST_OFF 0x10
#define CYC(t) (((t) * 4u) / 3u)

enum { W16, W8L, W8U, W4S, W4G, W4P, W4D, NV };
static const char *const vname[NV] = {"w16", "w8_lpv", "w8_luv", "w4_serial",
                                      "w4_grouped", "w4_swpipe", "w4_dualfill"};
static rsp_ucode_t *const uc[NV] = {&rsp_wfmt_w16, &rsp_wfmt_w8_lpv, &rsp_wfmt_w8_luv,
    &rsp_wfmt_w4_serial, &rsp_wfmt_w4_grouped, &rsp_wfmt_w4_swpipe, &rsp_wfmt_w4_dualfill};
static const unsigned wbytes[NV] = {2048, 1024, 1024, 512, 512, 512, 512};

static uint8_t dmem[4096] __attribute__((aligned(16)));
static uint8_t out[32] __attribute__((aligned(16)));
static int16_t x[NC];
static int16_t w16[NC][8];        /* [col][row], signed 13-bit */
static int8_t w8[NC][8];
static uint8_t w8u[NC][8];
static uint16_t w4p[32][8];       /* [q][row], nibble j = col 4q+j */
static uint8_t nib[NC][8];
static int16_t deq[2][NC][8] __attribute__((aligned(16)));  /* variant 4 ping-pong */
static uint32_t rng = 0x1234567u;

static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

static void be32(unsigned off, uint32_t v) { dmem[off] = v >> 24; dmem[off+1] = v >> 16; dmem[off+2] = v >> 8; dmem[off+3] = v; }
static void be16(unsigned off, uint16_t v) { dmem[off] = v >> 8; dmem[off+1] = v; }

static void init_fixture(void)
{
    for (int c = 0; c < NC; c++) {
        x[c] = (int16_t)((int)(rnd() % 512) - 256);
        for (int r = 0; r < 8; r++) {
            w16[c][r] = (int16_t)((int)(rnd() % 8192) - 4096);
            w8[c][r] = (int8_t)(rnd() & 255);
            w8u[c][r] = (uint8_t)(rnd() & 255);
            nib[c][r] = rnd() & 15;
        }
    }
    for (int q = 0; q < 32; q++)
        for (int r = 0; r < 8; r++)
            w4p[q][r] = nib[4*q][r] | (nib[4*q+1][r] << 4) | (nib[4*q+2][r] << 8) | (nib[4*q+3][r] << 12);
}

static const void *wsrc(int v)
{
    switch (v) { case W16: return w16; case W8L: return w8; case W8U: return w8u; default: return w4p; }
}

/* Host float (double) reference, scaled to the kernel's accumulator domain. */
static double ref_row(int v, int r)
{
    double s = 0;
    for (int c = 0; c < NC; c++) {
        switch (v) {
        case W16: s += (double)w16[c][r] * x[c]; break;
        case W8L: s += 256.0 * w8[c][r] * x[c]; break;
        case W8U: s += 128.0 * w8u[c][r] * x[c]; break;
        default:  s += (double)nib[c][r] * x[c]; break;
        }
    }
    return s;
}

static void load_ctx(int v, unsigned reps, const void *wptr)
{
    memset(dmem, 0, sizeof(dmem));
    be32(0, reps);
    static const uint16_t k[4] = {15, 4096, 256, 16};
    for (int i = 0; i < 4; i++) for (int l = 0; l < 8; l++) be16(CONST_OFF + 16*i + 2*l, k[i]);
    for (int c = 0; c < NC; c++) be16(X_OFF + 2*c, (uint16_t)x[c]);
    memcpy(dmem + W_OFF, wptr, wbytes[v]);
    data_cache_hit_writeback(dmem, sizeof(dmem));
    rsp_load(uc[v]);
    rsp_load_data(dmem, sizeof(dmem), 0);
}

static unsigned run_ticks(void)
{
    uint32_t t0 = TICKS_READ();
    rsp_run_async();
    rsp_wait();
    return TICKS_READ() - t0;
}

static double check(int v)
{
    rsp_read_data(out, 32, OUT_OFF);
    double maxe = 0;
    for (int r = 0; r < 8; r++) {
        int32_t hi = (int16_t)((out[2*r] << 8) | out[2*r+1]);
        int32_t md = (out[16+2*r] << 8) | out[16+2*r+1];
        double got = (double)(hi * 65536 + md), e = got - ref_row(v, r);
        if (e < 0) e = -e;
        if (e > maxe) maxe = e;
    }
    return maxe;
}

/* ABBA slope of ticks over reps: per-slab ticks x1000. */
static void time_variant(int v)
{
    enum { R1 = 16, R2 = 64, N = 4 };
    uint32_t sum1 = 0, sum2 = 0;
    double maxe = 0;
    for (int i = 0; i < N; i++) {
        unsigned order = (i & 1) ? 1 : 0;
        for (int k = 0; k < 2; k++) {
            unsigned reps = ((k ^ order) ? R2 : R1);
            load_ctx(v, reps, wsrc(v));
            uint32_t t = run_ticks();
            if (reps == R1) sum1 += t; else sum2 += t;
            double e = check(v);
            if (e > maxe) maxe = e;
        }
    }
    uint32_t slope = (sum2 - sum1) * 1000u / (N * (R2 - R1));
    debugf("T64BENCH,KERNEL,variant=%s,slab=8x128,wbytes=%u,ticks_per_slab_x1000=%" PRIu32
           ",rsp_cyc_per_slab_x1000=%" PRIu32 ",ticks_r%u=%" PRIu32 ",ticks_r%u=%" PRIu32
           ",max_err=%.1f,errors=%u\n", vname[v], wbytes[v], slope, CYC(slope),
           R1, sum1 / N, R2, sum2 / N, maxe, maxe != 0.0);
}

/* DMA/PI/RDRAM: SP DMA RDRAM->DMEM of one slab (cache already written back). */
static void time_dma(int v)
{
    static uint8_t src[2048] __attribute__((aligned(16)));
    enum { N = 64 };
    memcpy(src, wsrc(v), wbytes[v]);
    data_cache_hit_writeback(src, sizeof(src));
    rsp_load_data(src, wbytes[v], W_OFF);
    uint32_t t0 = TICKS_READ();
    for (int i = 0; i < N; i++) rsp_load_data(src, wbytes[v], W_OFF);
    uint32_t t = TICKS_READ() - t0;
    unsigned slabs256 = 2, slabs512 = 4;  /* d=256/512 row tile = d/128 slabs */
    debugf("T64BENCH,DMA,variant=%s,bytes_per_slab=%u,ticks_per_slab_x1000=%" PRIu32
           ",rsp_cyc_per_slab_x1000=%" PRIu32 ",tile_d256_ticks=%" PRIu32 ",tile_d512_ticks=%" PRIu32
           ",ctx64_d256_ticks=%" PRIu32 ",ctx64_d512_ticks=%" PRIu32 "\n",
           vname[v], wbytes[v], t * 1000u / N, CYC(t * 1000u / N),
           t * slabs256 / N, t * slabs512 / N, t * slabs256 * 8 / N, t * slabs512 * 8 / N);
}

/* ---- Variant 4: VR4300 dequant W4 -> int16 while RSP runs previous slab ---- */
static volatile int sp_irq;
static void sp_handler(void) { sp_irq = 1; *SP_STATUS = SP_WSTATUS_CLEAR_INTR; }

static void cpu_dequant(int buf, const uint16_t *p)
{
    for (int q = 0; q < 32; q++)
        for (int r = 0; r < 8; r++) {
            uint16_t v = p[q*8 + r];
            deq[buf][4*q][r] = (int)(v & 15) - 8;
            deq[buf][4*q+1][r] = (int)((v >> 4) & 15) - 8;
            deq[buf][4*q+2][r] = (int)((v >> 8) & 15) - 8;
            deq[buf][4*q+3][r] = (int)(v >> 12) - 8;
        }
}

enum { H_POLL_STATUS, H_POLL_SEMA, H_IRQ, H_SERIAL, NH };
static const char *const hname[NH] = {"poll_status", "poll_semaphore", "irq", "serial"};

static void wait_rsp(int mode)
{
    if (mode == H_POLL_SEMA) {
        while (*SP_SEMAPHORE) {}       /* read returns 0 once RSP released it */
    } else if (mode == H_IRQ) {
        while (!sp_irq) {}
        sp_irq = 0;
    } else {
        rsp_wait();
    }
}

static uint32_t pass(int mode, unsigned slabs, unsigned reps, int do_deq)
{
    uint32_t dma_ticks = 0;
    load_ctx(W16, reps, deq[0]);
    cpu_dequant(0, w4p[0]);
    uint32_t t0 = TICKS_READ();
    for (unsigned s = 0; s < slabs; s++) {
        int cur = s & 1;
        data_cache_hit_writeback(deq[cur], sizeof(deq[cur]));
        uint32_t d0 = TICKS_READ();
        rsp_load_data(deq[cur], sizeof(deq[cur]), W_OFF);   /* DMA wait */
        dma_ticks += TICKS_READ() - d0;
        be32(0, reps);
        if (mode == H_POLL_SEMA) { (void)*SP_SEMAPHORE; }    /* acquire */
        if (mode == H_IRQ) { sp_irq = 0; *SP_STATUS = SP_WSTATUS_SET_INTR_BREAK; }
        rsp_run_async();
        if (do_deq && mode != H_SERIAL) cpu_dequant(cur ^ 1, w4p[0]);
        wait_rsp(mode);
        if (do_deq && mode == H_SERIAL) cpu_dequant(cur ^ 1, w4p[0]);
    }
    uint32_t t = TICKS_READ() - t0;
    debugf("T64BENCH,HANDOFF,mode=%s,slabs=%u,rsp_reps=%u,cpu_dequant=%d,total_ticks=%" PRIu32
           ",ticks_per_slab=%" PRIu32 ",dma_wait_ticks_per_slab=%" PRIu32 "\n",
           hname[mode], slabs, reps, do_deq, t, t / slabs, dma_ticks / slabs);
    return t;
}

static void variant4(void)
{
    /* correctness: dequant -> w16 kernel vs double reference on (n-8)*x */
    cpu_dequant(0, w4p[0]);
    load_ctx(W16, 1, deq[0]);
    run_ticks();
    rsp_read_data(out, 32, OUT_OFF);
    double maxe = 0;
    for (int r = 0; r < 8; r++) {
        int32_t hi = (int16_t)((out[2*r] << 8) | out[2*r+1]);
        int32_t md = (out[16+2*r] << 8) | out[16+2*r+1];
        double ref = 0;
        for (int c = 0; c < NC; c++) ref += (double)((int)nib[c][r] - 8) * x[c];
        double e = (double)(hi * 65536 + md) - ref; if (e < 0) e = -e; if (e > maxe) maxe = e;
    }
    uint32_t d0 = TICKS_READ();
    for (int i = 0; i < 16; i++) cpu_dequant(0, w4p[0]);
    uint32_t dq = (TICKS_READ() - d0) / 16;
    debugf("T64BENCH,DEQUANT,variant=w4_cpu_to_i16,slab=8x128,ticks_per_slab=%" PRIu32
           ",rsp_cyc_equiv=%" PRIu32 ",max_err=%.1f,errors=%u\n", dq, CYC(dq), maxe, maxe != 0.0);
    register_SP_handler(sp_handler);
    set_SP_interrupt(1);
    for (int m = 0; m < NH; m++)
        for (unsigned reps = 1; reps <= 16; reps *= 16) {
            pass(m, 16, reps, 0);      /* pure handoff + DMA chain */
            pass(m, 16, reps, 1);      /* CPU dequant overlapped (serial: not) */
        }
    set_SP_interrupt(0);
    unregister_SP_handler(sp_handler);
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("rsp_weight_format_bench", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    init_fixture();
    debugf("T64BENCH,BEGIN,build=%s,clock=cop0_count_46.875MHz,rsp_cyc=ticks*4/3\n", T64_BUILD_SHA);
    for (int v = 0; v < NV; v++) { time_variant(v); time_dma(v); }
    variant4();
    debugf("T64BENCH,END\n");
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
