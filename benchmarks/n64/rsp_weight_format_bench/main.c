/* RSP weight-format GEMV slab timings (8 rows x 128 cols per slab).
 * Prints T64BENCH lines.  Ticks are CPU COP0 Count (46.875 MHz nominal);
 * rsp_cyc = ticks*4/3 (RSP 62.5 MHz).  Build-only lane: run via sc64_session. */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"
#include "tile_overlap_math.h"

DEFINE_RSP_UCODE(rsp_wfmt_w16);
DEFINE_RSP_UCODE(rsp_wfmt_w8_lpv);
DEFINE_RSP_UCODE(rsp_wfmt_w8_luv);
DEFINE_RSP_UCODE(rsp_wfmt_w4_serial);
DEFINE_RSP_UCODE(rsp_wfmt_w4_grouped);
DEFINE_RSP_UCODE(rsp_wfmt_w4_swpipe);
DEFINE_RSP_UCODE(rsp_wfmt_w4_dualfill);
DEFINE_RSP_UCODE(rsp_wfmt_w2_xd);
DEFINE_RSP_UCODE(rsp_wfmt_w4_xd);
DEFINE_RSP_UCODE(rsp_wfmt_w3_vcc);
DEFINE_RSP_UCODE(rsp_wfmt_t_vcc);
DEFINE_RSP_UCODE(rsp_wfmt_w4_bat);
DEFINE_RSP_UCODE(rsp_wfmt_t5_bat);
DEFINE_RSP_UCODE(rsp_wfmt_w4_cmp);
DEFINE_RSP_UCODE(rsp_wfmt_w4_bfp);
DEFINE_RSP_UCODE(rsp_wfmt_mpeg);

#define NC 128
#define X_OFF 0x100
#define OUT_OFF 0x200
#define W_OFF 0x300
#define CONST_OFF 0x10
#define CYC(t) (((t) * 4u) / 3u)
#define KA_OFF 0x50
#define KB_OFF 0x60
#define MPEG_OUT 0x400
#define XH_OFF 0xC00

enum { W16, W8L, W8U, W4S, W4G, W4P, W4D, W2X, W4X, W3V, TVC, W4B, T5B, W4C, W4F, NV };
static const char *const vname[NV] = {"w16", "w8_lpv", "w8_luv", "w4_serial",
                                      "w4_grouped", "w4_swpipe", "w4_dualfill", "w2_xd", "w4_xd",
                                      "w3_vcc", "t_vcc", "w4_bat", "t5_bat", "w4_cmp", "w4_bfp"};
static rsp_ucode_t *const uc[NV] = {&rsp_wfmt_w16, &rsp_wfmt_w8_lpv, &rsp_wfmt_w8_luv,
    &rsp_wfmt_w4_serial, &rsp_wfmt_w4_grouped, &rsp_wfmt_w4_swpipe, &rsp_wfmt_w4_dualfill,
    &rsp_wfmt_w2_xd, &rsp_wfmt_w4_xd, &rsp_wfmt_w3_vcc, &rsp_wfmt_t_vcc, &rsp_wfmt_w4_bat,
    &rsp_wfmt_t5_bat, &rsp_wfmt_w4_cmp, &rsp_wfmt_w4_bfp};
static const unsigned wbytes[NV] = {2048, 1024, 1024, 512, 512, 512, 512,
                                    256, 512, 384, 256, 512, 208, 512, 576};
/* Radix-folded kernels: ACC[47:16] = 2^shift * dot, checked to be an exact multiple.
 * They MAC with vmadh: vand/vmrg overwrite ACC[15:0], so a bit-0 (vmadn) sum is clobbered. */
static const unsigned acc0_shift[NV] = {[W2X] = 13, [W4X] = 11, [W3V] = 13};

static uint8_t dmem[4096] __attribute__((aligned(16)));
static uint8_t out[48] __attribute__((aligned(16)));
static int16_t x[NC];
static int16_t w16[NC][8];        /* [col][row], signed 13-bit */
static int8_t w8[NC][8];
static uint8_t w8u[NC][8];
static uint16_t w4p[32][8];       /* [q][row], nibble j = col 4q+j */
static uint8_t nib[NC][8];
static int16_t deq[2][NC][8] __attribute__((aligned(16)));  /* variant 4 ping-pong */
static uint8_t pi_dest[2048] __attribute__((aligned(16)));  /* PI cartridge -> RDRAM */
static uint8_t c2[NC][8], c3[NC][8], tri[NC][8], ex[4][8];  /* 2-bit, 3-bit, trit 0..2, 2^e */
static uint8_t wbuf[2048] __attribute__((aligned(16)));
static int16_t xbuf[NC];
static unsigned bench_errors;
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
    for (int c = 0; c < NC; c++)
        for (int r = 0; r < 8; r++) { c2[c][r] = rnd() & 3; c3[c][r] = rnd() & 7; tri[c][r] = rnd() % 3; }
    for (int g = 0; g < 4; g++) for (int r = 0; r < 8; r++) ex[g][r] = rnd() & 3;
}

static int cmp_level(int n) { int s = n - 8; return s * ((s < 0 ? -s : s) + 4); }

/* Decoded weight the low-bit kernels multiply by x (t5_bat: raw trit code, ternary = code - 1). */
static int wval(int v, int c, int r)
{
    switch (v) {
    case W2X: return c2[c][r];
    case W3V: return c3[c][r];
    case TVC: return (int)tri[c][r] - 1;
    case T5B: return tri[c][r];
    case W4C: return cmp_level(nib[c][r]);
    case W4F: return nib[c][r] << ex[c / 32][r];
    default:  return nib[c][r];
    }
}

/* Low-bit slab layouts; see generate.py for the matching kernels. */
static const void *pack(int v)
{
    memset(wbuf, 0, sizeof(wbuf));
    switch (v) {
    case W2X: case W3V:   /* luv byte 8p+r: 2-bit fields of columns 4p..4p+3 */
        for (int p = 0; p < 32; p++) for (int r = 0; r < 8; r++) {
            unsigned b = 0;
            for (int j = 0; j < 4; j++) b |= (unsigned)((v == W2X ? c2 : c3)[4*p+j][r] & 3) << (2*j);
            wbuf[8*p + r] = b;
        }
        if (v == W3V)     /* hi bit plane: one VCC lane mask byte per column */
            for (int c = 0; c < NC; c++) {
                unsigned m = 0;
                for (int r = 0; r < 8; r++) m |= (unsigned)(c3[c][r] >> 2) << r;
                wbuf[256 + c] = m;
            }
        break;
    case W4X:             /* luv byte 8p+r: column 2p low nibble, 2p+1 high */
        for (int p = 0; p < 64; p++) for (int r = 0; r < 8; r++) wbuf[8*p + r] = nib[2*p][r] | nib[2*p+1][r] << 4;
        break;
    case TVC:             /* halfword per column: N mask << 8 | P mask */
        for (int c = 0; c < NC; c++) {
            unsigned m = 0;
            for (int r = 0; r < 8; r++) m |= (tri[c][r] == 2 ? 1u : 0u) << r | (tri[c][r] == 0 ? 0x100u : 0u) << r;
            wbuf[2*c] = m >> 8; wbuf[2*c + 1] = m;
        }
        break;
    case T5B:             /* byte 8g+r: trits of columns 5g.., base 3, first column least significant */
        for (int g = 0; g < 26; g++) for (int r = 0; r < 8; r++) {
            unsigned q = 0;
            for (int k = (g == 25 ? 2 : 4); k >= 0; k--) q = q * 3 + tri[5*g + k][r];
            wbuf[8*g + r] = q;
        }
        break;
    default:              /* W4B, W4C, W4F: the w4p layout; W4F adds per-row int16 2^e per 32 columns */
        memcpy(wbuf, w4p, sizeof(w4p));
        if (v == W4F)
            for (int g = 0; g < 4; g++) for (int r = 0; r < 8; r++) wbuf[512 + 16*g + 2*r + 1] = 1u << ex[g][r];
        break;
    }
    return wbuf;
}

/* Activation table the kernel reads at X_OFF: radix-folded for the shift-free unpacks.
 * In-place (luv) fields: x'_j = x_j R^(n-1-j) - x_(j-1) R^(n-j); shifted fields: x'_j = x_j - R x_(j-1). */
static const int16_t *xsrc(int v)
{
    int R, n, inpl = 1;
    switch (v) {
    case W2X: case W3V: R = 4; n = 4; break;
    case W4X: R = 16; n = 2; break;
    case T5B: R = 3; n = 5; inpl = 0; break;
    default: return x;
    }
    for (int c = 0; c < NC; c++) {
        int j = c % n, pw = 1;
        for (int k = j; k < n - 1 && inpl; k++) pw *= R;
        xbuf[c] = inpl ? x[c] * pw - (j ? x[c-1] * pw * R : 0) : x[c] - (j ? R * x[c-1] : 0);
    }
    return xbuf;
}

static void kconsts(int v, int16_t *ka, int16_t *kb)
{
    static const int16_t t5m[8] = {512, 21846, 7282, 2428, 810, 0, 0, 0};
    static const int16_t w2m[8] = {0x7E00, 0x7800, 0x6000, 0, 0, 0, 0, 0};
    for (int l = 0; l < 8; l++) {
        ka[l] = 1; kb[l] = 0;
        switch (v) {
        case W4X: kb[l] = 0x7800; break;
        case W2X: case W3V: ka[l] = 0x4000; kb[l] = w2m[l]; break;
        case TVC: kb[l] = -1; break;
        case T5B: kb[l] = t5m[l]; break;
        case W4C: kb[l] = l ? 4 : 8; break;
        default: break;
        }
    }
}

static const void *wsrc(int v)
{
    if (v >= W2X) return pack(v);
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
        default:  s += (double)(v >= W2X ? wval(v, c, r) : nib[c][r]) * x[c]; break;
        }
    }
    return s;
}

static void load_dmem(rsp_ucode_t *u, int v, unsigned reps, const void *wptr, unsigned nb)
{
    memset(dmem, 0, sizeof(dmem));
    be32(0, reps);
    static const uint16_t k[4] = {15, 4096, 256, 16};
    for (int i = 0; i < 4; i++) for (int l = 0; l < 8; l++) be16(CONST_OFF + 16*i + 2*l, k[i]);
    const int16_t *xs = v < 0 ? x : xsrc(v);
    int16_t ka[8], kb[8];
    kconsts(v, ka, kb);
    for (int l = 0; l < 8; l++) { be16(KA_OFF + 2*l, (uint16_t)ka[l]); be16(KB_OFF + 2*l, (uint16_t)kb[l]); }
    for (int c = 0; c < NC; c++) { be16(X_OFF + 2*c, (uint16_t)xs[c]); be16(XH_OFF + 2*c, (uint16_t)(v == W3V ? 2 * x[c] : x[c])); }
    memcpy(dmem + W_OFF, wptr, nb);
    data_cache_hit_writeback(dmem, sizeof(dmem));
    rsp_load(u);
    rsp_load_data(dmem, sizeof(dmem), 0);
}

static void load_ctx(int v, unsigned reps, const void *wptr) { load_dmem(uc[v], v, reps, wptr, wbytes[v]); }

/* Hardware waits must be bounded: an N64 guest hang can outlive USB reboot. */
#define WAIT_DEADLINE_TICKS 46875000u  /* one nominal CPU-Count second */
#define PI_STATUS_REG (*(volatile uint32_t *)0xA4600010u)
static void wait_halt(const char *phase)
{
    uint32_t t0 = TICKS_READ();
    unsigned spins = 0;
    while (!(*SP_STATUS & SP_STATUS_HALTED)) {
        if ((++spins & 255u) == 0u &&
            (uint32_t)(TICKS_READ() - t0) > WAIT_DEADLINE_TICKS) {
            debugf("T64BENCH,TIMEOUT,phase=%s,sp_status=%08" PRIx32 "\n",
                   phase, *SP_STATUS);
            abort();  /* crash_recovery catches and software-reboots */
        }
    }
}

static void wait_pi_dma(void)
{
    uint32_t t0 = TICKS_READ();
    unsigned spins = 0;
    while (PI_STATUS_REG & 3u) {
        if ((++spins & 255u) == 0u &&
            (uint32_t)(TICKS_READ() - t0) > WAIT_DEADLINE_TICKS) {
            debugf("T64BENCH,TIMEOUT,phase=pi_dma,pi_status=%08" PRIx32 "\n",
                   PI_STATUS_REG);
            abort();
        }
    }
}

static unsigned run_ticks(void)
{
    uint32_t t0 = TICKS_READ();
    rsp_run_async();
    wait_halt("kernel");
    return TICKS_READ() - t0;
}

static double check(int v)
{
    rsp_read_data(out, 48, OUT_OFF);
    double maxe = 0;
    for (int r = 0; r < 8; r++) {
        int64_t hi = (int16_t)((out[2*r] << 8) | out[2*r+1]);
        int64_t md = (out[16+2*r] << 8) | out[16+2*r+1];
        int64_t a = hi * 65536 + md;
        unsigned sh = acc0_shift[v];
        if (sh) {
            if (a & ((1 << sh) - 1)) a = INT64_MAX >> 12;   /* not a multiple: flag as error */
            a >>= sh;
        }
        double got = (double)a, e = got - ref_row(v, r);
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
    if (maxe != 0.0) bench_errors++;
    /* These are linear projections from physically timed 8x128 slabs, not direct
     * whole-tile RSP cycle measurements. DMA and PI are reported separately. */
    for (unsigned d = 256; d <= 512; d *= 2) {
        unsigned slabs = d / NC;
        debugf("T64BENCH,TILE,variant=%s,d=%u,rows=8,context=64,slabs=%u,"
               "rsp_cyc_per_tile_x1000=%" PRIu32 ",rsp_cyc_ctx64_x1000=%" PRIu32
               ",basis=linear_slab_projection\n", vname[v], d, slabs,
               CYC(slope) * slabs, CYC(slope) * slabs * 8u);
    }
}

/* SP DMA: RDRAM->DMEM of one slab (cache already written back). No PI access. */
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

/* PI cartridge -> RDRAM. Separate from the SP RDRAM -> DMEM measurement;
 * no DOM1 changes and no console ownership outside sc64_session. */
static void time_pi(void)
{
    int rc = dfs_init(DFS_DEFAULT_LOCATION);
    if (rc != DFS_ESUCCESS) {
        debugf("T64BENCH,PI,status=dfs_init_failed,code=%d\n", rc);
        bench_errors++;
        return;
    }
    uint32_t base = dfs_rom_addr("weights.bin");
    if (!base) {
        debugf("T64BENCH,PI,status=fixture_missing\n");
        bench_errors++;
        return;
    }
    base = (base & 0x1fffffffu) | 0x10000000u;
    for (int v = 0; v < NV; v++) {
        unsigned bytes = wbytes[v];
        enum { N = 64 };
        uint32_t total = 0;
        for (unsigned n = 0; n < N; n++) {
            data_cache_hit_invalidate(pi_dest, bytes);
            uint32_t t0 = TICKS_READ();
            dma_read_async(pi_dest, base, bytes);
            wait_pi_dma();
            total += TICKS_READ() - t0;
        }
        data_cache_hit_invalidate(pi_dest, bytes);
        unsigned errors = 0;
        for (unsigned j = 0; j < bytes; j++)
            if (pi_dest[j] != (uint8_t)j) errors++;
        if (errors) bench_errors++;
        uint32_t t_x1000 = total * 1000u / N;
        debugf("T64BENCH,PI,variant=%s,bytes_per_slab=%u,"
               "ticks_per_slab_x1000=%" PRIu32 ",tile_d256_ticks_x1000=%" PRIu32
               ",tile_d512_ticks_x1000=%" PRIu32 ",ctx64_d256_ticks_x1000=%" PRIu32
               ",ctx64_d512_ticks_x1000=%" PRIu32 ",errors=%u,"
               "scope=cartridge_to_rdram,measurement=pi_issue_to_wait\n",
               vname[v], bytes, t_x1000, 2u * t_x1000, 4u * t_x1000,
               16u * t_x1000, 32u * t_x1000, errors);
    }
}

/* MPEG-1 opcodes (VMULQ/VMACQ/VRNDP/VRNDN): ABBA-timed loop of 128 ops, then raw
 * vd/ACC dumps of six cases for the host oracle (lowbit_table.py, Ares semantics). */
static const int16_t mpeg_in[3][8] = {
    {0x7fff, -0x8000, 1234, -1234, 37, -37, 0x4000, -1},
    {0x7fff, 0x7fff, -517, -517, 16, 16, -0x8000, 3},
    {-1, 2, -0x4000, 0x3fff, -37, 100, 0, -0x7fff}};
static void mpeg_probe(void)
{
    static uint8_t w[48] __attribute__((aligned(16)));
    static uint8_t m[384] __attribute__((aligned(16)));
    static const char *const cname[6] = {"vmulq", "vmacq", "vrndp", "vrndn", "vrndp16", "vrndn16"};
    static const char *const part[4] = {"vd", "hi", "md", "lo"};
    for (int i = 0; i < 3; i++)
        for (int l = 0; l < 8; l++) { w[16*i + 2*l] = (uint16_t)mpeg_in[i][l] >> 8; w[16*i + 2*l + 1] = mpeg_in[i][l]; }
    enum { R1 = 4, R2 = 16, N = 4 };
    uint32_t s1 = 0, s2 = 0;
    for (int i = 0; i < N; i++)
        for (int k = 0; k < 2; k++) {
            unsigned reps = ((k ^ (i & 1)) ? R2 : R1);
            load_dmem(&rsp_wfmt_mpeg, -1, reps, w, sizeof(w));
            uint32_t t = run_ticks();
            if (reps == R1) s1 += t; else s2 += t;
        }
    uint32_t slope = (s2 - s1) * 1000u / (N * (R2 - R1));
    debugf("T64BENCH,MPEGTIME,ops_per_loop=128,ticks_per_loop_x1000=%" PRIu32 ",rsp_cyc_per_loop_x1000=%" PRIu32 "\n",
           slope, CYC(slope));
    for (int i = 0; i < 3; i++) {
        debugf("T64BENCH,MPEGIN,reg=v%02d,val=", i + 1);
        for (int l = 0; l < 8; l++) debugf("%04x", (uint16_t)mpeg_in[i][l]);
        debugf("\n");
    }
    rsp_read_data(m, sizeof(m), MPEG_OUT);
    for (int c = 0; c < 6; c++) {
        debugf("T64BENCH,MPEG,case=%s", cname[c]);
        for (int k = 0; k < 4; k++) {
            debugf(",%s=", part[k]);
            for (int l = 0; l < 8; l++) debugf("%02x%02x", m[64*c + 16*k + 2*l], m[64*c + 16*k + 2*l + 1]);
        }
        debugf("\n");
    }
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
    uint32_t t0 = TICKS_READ();
    unsigned spins = 0;
    if (mode == H_POLL_SEMA) {
        while (*SP_SEMAPHORE) {       /* read returns 0 once RSP released it */
            if ((++spins & 255u) == 0u &&
                (uint32_t)(TICKS_READ() - t0) > WAIT_DEADLINE_TICKS) {
                debugf("T64BENCH,TIMEOUT,phase=poll_semaphore\n");
                abort();
            }
        }
    } else if (mode == H_IRQ) {
        while (!sp_irq) {
            if ((++spins & 255u) == 0u &&
                (uint32_t)(TICKS_READ() - t0) > WAIT_DEADLINE_TICKS) {
                debugf("T64BENCH,TIMEOUT,phase=irq\n");
                abort();
            }
        }
        sp_irq = 0;
    }
    /* A cleared semaphore can precede BREAK. Always confirm SP HALTED. */
    wait_halt("handoff");
}

static uint32_t pass(int mode, unsigned d, unsigned reps, int do_deq)
{
    unsigned slabs = (d / NC) * 8u;  /* complete 64-token context */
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
    debugf("T64BENCH,HANDOFF,mode=%s,d=%u,context=64,slabs=%u,rsp_reps=%u,"
           "cpu_dequant=%d,total_ticks=%" PRIu32 ",ticks_per_tile=%" PRIu32
           ",ticks_per_slab=%" PRIu32 ",dma_wait_ticks_per_slab=%" PRIu32 "\n",
           hname[mode], d, slabs, reps, do_deq, t, t / 8u,
           t / slabs, dma_ticks / slabs);
    return t;
}

/* Whole-tile RDRAM staging. Unlike HANDOFF above, which continually replaces one
 * 8x128 slab, this owns TWO COMPLETE 8xd tiles in RDRAM. The RSP still loads
 * 128-column slabs serially into 4 KiB DMEM; while it processes tile T, the CPU
 * decodes ALL 2/4 slabs of tile T+1 into the inactive RDRAM bank.
 *
 * Safety: the active bank is never written until the previous tile's last
 * RSP wait completes. No DMA is issued while RSP runs. Every prepared slab is
 * cache-written back before it can be consumed by SP DMA. A separate validation
 * pass checks all 8 rows of each of the 8 context tiles against an exact integer oracle.
 */
static uint16_t tile_src[T64_TILE_CTX_TILES][T64_TILE_MAX_SLABS]
                        [T64_TILE_QWORDS][T64_TILE_ROWS] __attribute__((aligned(16)));
static int16_t tile_bank[2][T64_TILE_MAX_SLABS][T64_TILE_COLS]
                        [T64_TILE_ROWS] __attribute__((aligned(16)));

typedef struct {
    uint32_t wall, prefill, cpu_decode, cache_wb, sp_dma, rsp_wait;
    unsigned errors;
    double max_err;
} tile_timing_t;

static void tile_prepare(unsigned tile, unsigned slab, tile_timing_t *t)
{
    unsigned bank = tile & 1u;
    uint32_t start = TICKS_READ();
    t64_tile_decode(tile_bank[bank][slab], tile_src[tile][slab]);
    t->cpu_decode += TICKS_READ() - start;
    start = TICKS_READ();
    data_cache_hit_writeback(tile_bank[bank][slab], sizeof(tile_bank[bank][slab]));
    t->cache_wb += TICKS_READ() - start;
}

/* One 64-token context. The RSP reads the current tile; CPU only writes
 * the *other* tile, either after the barrier (serial), all at once (burst),
 * or in corresponding slabs while RSP is active (striped). */
static void tile_run(unsigned d, enum t64_tile_schedule mode, unsigned reps,
                     int verify, tile_timing_t *timing)
{
    unsigned ns = d / T64_TILE_COLS;
    memset(timing, 0, sizeof(*timing));

    /* Count the cold prefill separately. Exclude microcode/initial DMEM setup
     * from both modes, and include prefill + 64-token execution in wall. */
    uint32_t begin = TICKS_READ();
    for (unsigned slab = 0; slab < ns; slab++) tile_prepare(0, slab, timing);
    timing->prefill = TICKS_READ() - begin;
    load_ctx(W16, reps, tile_bank[0][0]);
    begin = TICKS_READ();
    for (unsigned tile = 0; tile < T64_TILE_CTX_TILES; tile++) {
        int64_t accumulated[T64_TILE_ROWS] = {0};
        for (unsigned slab = 0; slab < ns; slab++) {
            /* The active bank was fully prepared in the PREVIOUS tile.
             * SP DMA here is blocking, never concurrent with RSP execution. */
            uint32_t start = TICKS_READ();
            rsp_load_data(tile_bank[tile & 1u][slab],
                          sizeof(tile_bank[0][0]), W_OFF);
            timing->sp_dma += TICKS_READ() - start;
            rsp_run_async();
            if (tile + 1u < T64_TILE_CTX_TILES) {
                unsigned next_n = t64_tile_prepare_count(mode, slab, ns);
                unsigned first = mode == T64_TILE_BURST ? 0u : slab;
                for (unsigned j = 0; j < next_n; j++)
                    tile_prepare(tile + 1u, first + j, timing);
            }
            start = TICKS_READ();
            wait_halt("tile_overlap");
            timing->rsp_wait += TICKS_READ() - start;
            if (verify) {
                rsp_read_data(out, 32, OUT_OFF);
                for (unsigned row = 0; row < T64_TILE_ROWS; row++)
                    accumulated[row] += t64_tile_output_row(out, row);
            }
        }
        if (verify) {
            for (unsigned row = 0; row < T64_TILE_ROWS; row++) {
                int64_t expected = 0;
                for (unsigned slab = 0; slab < ns; slab++)
                    expected += t64_tile_reference_slab(tile_src[tile][slab], x, row);
                int64_t difference = accumulated[row] - expected;
                double err = (double)(difference < 0 ? -difference : difference);
                if (err > timing->max_err) timing->max_err = err;
                if (difference) timing->errors++;
            }
        }
        if (tile + 1u < T64_TILE_CTX_TILES && mode == T64_TILE_SERIAL) {
            for (unsigned slab = 0; slab < ns; slab++)
                tile_prepare(tile + 1u, slab, timing);
        }
    }
    timing->wall = timing->prefill + (uint32_t)(TICKS_READ() - begin);
}

static void tile_overlap_probe(void)
{
    static const char *const mode_name[] = {"serial", "burst", "striped"};
    for (unsigned tile = 0; tile < T64_TILE_CTX_TILES; tile++)
        for (unsigned slab = 0; slab < T64_TILE_MAX_SLABS; slab++)
            t64_tile_pack(tile_src[tile][slab], tile, slab);

    for (unsigned d = 256; d <= 512; d *= 2)
        for (unsigned reps = 1; reps <= 16; reps *= 16) {
            uint32_t serial_wall = 0;
            for (unsigned m = T64_TILE_SERIAL; m <= T64_TILE_STRIPED; m++) {
                tile_timing_t verified, measured;
                tile_run(d, (enum t64_tile_schedule)m, reps, 1, &verified);
                tile_run(d, (enum t64_tile_schedule)m, reps, 0, &measured);
                if (m == T64_TILE_SERIAL) serial_wall = measured.wall;
                int32_t gain_milli_pct = serial_wall ?
                    (int32_t)((100000LL * ((int64_t)serial_wall - measured.wall))
                              / serial_wall) : 0;
                if (verified.errors) bench_errors++;
                debugf("T64BENCH,TILEOVERLAP,mode=%s,d=%u,rows=8,context=64,"
                       "slabs_per_tile=%u,rsp_reps=%u,tiles=8,wall_ticks=%" PRIu32
                       ",ticks_per_tile=%" PRIu32 ",serial_gain_pct_x1000=%" PRId32
                       ",prefill_ticks=%" PRIu32 ",cpu_decode_ticks=%" PRIu32
                       ",cache_wb_ticks=%" PRIu32 ",sp_dma_wait_ticks=%" PRIu32
                       ",rsp_wait_remaining_ticks=%" PRIu32 ",max_err=%.1f,errors=%u,"
                       "granularity=whole_tile_rdram,sp_chunk_cols=128,handoff=poll_status,"
                       "scope=no_pi,validation=separate_64output_pass\n",
                       mode_name[m], d, d / T64_TILE_COLS, reps,
                       measured.wall, measured.wall / T64_TILE_CTX_TILES,
                       gain_milli_pct, measured.prefill, measured.cpu_decode,
                       measured.cache_wb, measured.sp_dma, measured.rsp_wait,
                       verified.max_err, verified.errors);
            }
        }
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
    if (maxe != 0.0) bench_errors++;
    register_SP_handler(sp_handler);
    set_SP_interrupt(1);
    for (int m = 0; m < NH; m++)
        for (unsigned reps = 1; reps <= 16; reps *= 16)
            for (unsigned d = 256; d <= 512; d *= 2) {
                pass(m, d, reps, 0);    /* pure handoff + DMA chain */
                pass(m, d, reps, 1);    /* CPU dequant overlaps previous slab */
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
    for (int v = 0; v < NV; v++) {
        t64_status_update(&(t64_status_data){.phase = "kernels", .token = (unsigned)v, .tokens = NV});
        time_variant(v); time_dma(v);
    }
    t64_status_update(&(t64_status_data){.phase = "PI"});
    time_pi();
    t64_status_update(&(t64_status_data){.phase = "dequant"});
    variant4();
    t64_status_update(&(t64_status_data){.phase = "tile overlap"});
    tile_overlap_probe();
    t64_status_update(&(t64_status_data){.phase = "MPEG"});
    mpeg_probe();
    debugf("T64BENCH,END,errors=%u,pass=%u\n", bench_errors, bench_errors == 0);
    t64_status_update(&(t64_status_data){.phase = "done"});
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
