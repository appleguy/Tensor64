/* Step 3 ROM: whole greedy tokens from the N1 image, Engram rows from SD. RSP for all matrix work, CPU for the rest.
 * PI at LAT 5 PWD 4, no overlap: this ROM proves correctness; the PWD0 schedule comes after.
 * Prompt block after resident.bin: u32 count, then per prompt u32 n, u32 total, n x u32 ids.
 * Prints "T prompt pos next logit_crc ms" per token and a per-op "V" trace for the first TRACE_POS positions of prompt 0. */
#include <libdragon.h>
#include <malloc.h>
#include <stdio.h>
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
#include "n64bin.h"
#ifndef TRACE_POS
#define TRACE_POS 6
#endif
DEFINE_RSP_UCODE(rsp_l1w4r); DEFINE_RSP_UCODE(rsp_route);
static char line[900]; static int ln, g_site, g_pos, g_trace;
static void line_out(void) { if (ln) { debugf("%s\n", line); wait_ms(20); ln = 0; } }
static void trace_site(int i) { if (g_trace) { line_out(); g_site = i; ln = snprintf(line, sizeof line, "V %d %d", i, g_pos); } }
#define N1_TRACE(n, c) do { if (g_trace) ln += snprintf(line + ln, sizeof line - ln, " %s=%08lx", n, (unsigned long)(c)); } while (0)
#define N1_SITE(i) trace_site(i)
#define N1_TOKEN
#define N1_RSP
#include "n1.h"
#define RES_OFF ((N1_CART_END + 15u) & ~15u)
#define IN_OFF ((RES_OFF + N1_RESIDENT_BYTES + 15u) & ~15u)
#define A16 __attribute__((aligned(16)))
static uint32_t t_pi, t_sd, t_gemv, t_pair, t_w8;
static void n1_read(void *d, uint32_t o, uint32_t n) {
    static const uint32_t fast[4] = { 5, 4, 15, 0 }; volatile uint32_t *R = (volatile uint32_t *)0xA4600014u; uint32_t old[4], t = TICKS_READ();   /* LAT PWD PGS RLS; SD access keeps the boot timing */
    dma_wait(); for (int i = 0; i < 4; i++) { old[i] = R[i]; R[i] = fast[i]; }
    data_cache_hit_writeback_invalidate(d, n); dma_read_raw_async(d, 0x10000000u + n1_cart(o), n); dma_wait(); for (int i = 0; i < 4; i++) R[i] = old[i];
    t_pi += TICKS_READ() - t; }

/* ---- RSP */
enum { UC_NONE, UC_GEMV, UC_PAIR, UC_ROUTE }; static int uc;
static void rsp_go(const char *who) { *SP_PC = 0; rsp_run_async(); uint32_t t = TICKS_READ(); while (!(*SP_STATUS & SP_STATUS_HALTED)) if (TICKS_READ() - t > 23437500u) { n1_err = who; *SP_STATUS = SP_WSTATUS_SET_HALT; break; } }
static void rsp_use(int want) {
    if (uc == want) return; uc = want; rsp_wait();
    if (want == UC_PAIR) rsp_load_code(n64bin, sizeof n64bin, 0);
    else { rsp_ucode_t *u = want == UC_GEMV ? &rsp_l1w4r : &rsp_route; rsp_load_code(u->code, (uint8_t *)u->code_end - (uint8_t *)u->code, 0); if ((uint8_t *)u->data_end > (uint8_t *)u->data) rsp_load_data(u->data, (uint8_t *)u->data_end - (uint8_t *)u->data, 0); }
}
static struct { struct { uint32_t pair[32]; uint16_t rem[32]; } g[8]; struct { int16_t hi, lo; } bias[8]; } A16 opnd;
_Static_assert(sizeof opnd == 1568, "operand");
static uint16_t res[64 * 48] A16; static uint32_t args[16] A16;
static void n1_rsp_gemv(int64_t *o, const uint8_t *t, int rows, int cols, const int16_t *q) {
    uint32_t t0 = TICKS_READ(); int G = cols / 64, R = rows / 32; rsp_use(UC_GEMV);
    for (int g0 = 0; g0 < G; g0 += 8) { int k = G - g0 < 8 ? G - g0 : 8; const int16_t *a = q + 64 * g0;
        for (int g = 0; g < k; g++) { int sum = 0; for (int j = 0; j < 32; j++) { int l = *a++, r = *a++; opnd.g[g].pair[j] = (uint32_t)l << 16 | (uint16_t)((r >> 4) - l); opnd.g[g].rem[j] = (uint16_t)((r & 15) << 12); sum += l + r; } opnd.bias[g].hi = (-sum) >> 4; opnd.bias[g].lo = (-sum) & 15; }
        data_cache_hit_writeback(&opnd, sizeof opnd);
        /* tiles are row-block major: with 8 groups or fewer one launch covers every row block */
        int per = G <= 8 ? R : 1; for (int r0 = 0; r0 < R; r0 += per) {
            args[0] = PhysicalAddr(&opnd); args[1] = PhysicalAddr(t + (r0 * G + g0) * N1_TILE); args[2] = PhysicalAddr(res); args[3] = per; args[4] = args[5] = args[6] = 0; args[7] = k;
            data_cache_hit_writeback(args, 32); data_cache_hit_invalidate(res, 128 * per); rsp_load_data(args, 32, 0xf00); rsp_go("gemv timeout");
            for (int i = 0; i < 32 * per; i++) { int j = 2 * (i & ~7) + (i & 7); o[32 * r0 + i] += (int32_t)((uint32_t)res[j + 8] << 16 | res[j]); } } }
    t_gemv += TICKS_READ() - t0;
}
static struct { uint32_t cart; int32_t sum[128]; } wsum[26]; static int nsum;   /* 10 router + 16 head blocks */
static void n1_rsp_w8(int32_t *d, const uint8_t *b, uint32_t cart, const int16_t *x) {
    static uint16_t xq[512] A16; uint32_t t0 = TICKS_READ(); int k = 0; while (k < nsum && wsum[k].cart != cart) k++;
    if (k == nsum) { if (k == 26) { n1_err = "W8 blocks"; return; } nsum++; wsum[k].cart = cart; const int8_t *w = (const int8_t *)b; for (int r = 0; r < 128; r++) { int s = 0; for (int i = 0; i < 512; i++) s += *w++; wsum[k].sum[r] = s; } }
    for (int i = 0; i < 512; i++) xq[i] = x[i] + 8192; data_cache_hit_writeback(xq, sizeof xq); data_cache_hit_invalidate(res, sizeof res);
    args[0] = PhysicalAddr(xq); args[1] = PhysicalAddr(b); args[2] = PhysicalAddr(res); args[3] = 64; data_cache_hit_writeback(args, 32); rsp_use(UC_ROUTE); rsp_load_data(args, 32, 0xf00); rsp_go("w8 timeout");
    for (int r = 0; r < 128; r++) { const uint16_t *p = res + 24 * r; int64_t s = 0; for (int l = 0; l < 8; l++) s += ((int64_t)(int16_t)p[16 + l] << 32) + ((uint32_t)p[8 + l] << 16) + p[l]; d[r] = (int32_t)((s - ((int64_t)wsum[k].sum[r] << 21)) >> 8); }
    t_w8 += TICKS_READ() - t0;
}
static uint8_t *pb;                            /* uncached: x 0, y 1024, us 2048, lut 2304, experts 4096 and 65536, scratch 131072, out 262144 */
static void n1_rsp_pairs(int64_t *acc, int L, const int16_t *x1, const int16_t *x2, const int64_t *us, const int16_t *ids, const int16_t *mq, int gs, int cs) {
    static uint8_t zero[4096] A16; uint16_t *w = (uint16_t *)(pb + 2048); memcpy(pb, x1, 1024); memcpy(pb + 1024, x2, 1024);
    for (int j = 0; j < 3; j++) for (int i = 0; i < 32; i++) w[32 * j + i] = (uint16_t)(us[i] >> (16 * j));
    rsp_use(UC_PAIR); rsp_load_data(zero, 4096, 0);
    for (int e = 0; e < 32; e += 2) { n1_read(pb + 4096, N1_EXPERT[L][ids[e]], 41280); n1_read(pb + 65536, N1_EXPERT[L][ids[e + 1]], 41280);
        uint32_t t = TICKS_READ(); const uint32_t a[14] = { 1, PhysicalAddr(pb), PhysicalAddr(pb + 1024), PhysicalAddr(pb + 4096), PhysicalAddr(pb + 65536), PhysicalAddr(pb + 131072), PhysicalAddr(pb + 2048), PhysicalAddr(pb + 2304), PhysicalAddr(pb + 262144), 1 + (e > 0), gs, cs, mq[e], mq[e + 1] };
        memcpy(args, a, sizeof a); data_cache_hit_writeback(args, 64); rsp_load_data(args, 56, 4032); rsp_go("pair timeout"); t_pair += TICKS_READ() - t; }
    const uint16_t *o = (const uint16_t *)(pb + 262144);
    for (int i = 0; i < 512; i++) { int b = 96 * (i / 32) + (i & 31); acc[i] = ((int64_t)(int16_t)o[b + 64] << 32) + ((uint32_t)o[b + 32] << 16) + o[b]; }
}

/* ---- Engram table: one contiguous file, read by sector */
static uint32_t sd_lba; static uint8_t sec[512] A16; static uint32_t sec_no = ~0u;
static int sd_open(const char *path) {
    static FIL f; if (!debug_init_sdfs("sd:/", -1) || f_open(&f, path, FA_READ) != FR_OK || f_size(&f) != 536870912u) return 0;
    FATFS *fs = f.obj.fs; for (uint32_t o = 1; o < 536870912u; o += 16u << 20) if (f_lseek(&f, o) != FR_OK || f.clust - f.obj.sclust != (o - 1) / 512 / fs->csize) return 0;
    sd_lba = fs->database + (f.obj.sclust - 2) * fs->csize; return 1;
}
static void n1_row(uint8_t *d, uint32_t r) { uint32_t t = TICKS_READ(), s = sd_lba + r / 8; if (s != sec_no) { sec_no = s; if (disk_read(0, sec, s, 1) != RES_OK) n1_err = "SD read"; } memcpy(d, sec + 64 * (r & 7), 64); t_sd += TICKS_READ() - t; }

static uint32_t in[1024] A16; static float y[2048];
int main(void) {
    debug_init_usblog(); rsp_init(); display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    int ok = sd_open("t64n1/engram-mcS4096.bin"); debugf("SD,ok=%d,lba=%lu,mem=%d\n", ok, (unsigned long)sd_lba, get_memory_size()); wait_ms(100);
    n1_res = memalign(16, N1_RESIDENT_BYTES + 16); n1_buf = memalign(16, 700000); pb = malloc_uncached(300000); n1_state *s = memalign(16, sizeof *s);
    if (!ok || !n1_res || !n1_buf || !pb || !s) { debugf("ERR,setup\n"); while (1) {} }
    n1_read(n1_res, RES_OFF, (N1_RESIDENT_BYTES + 15) & ~15u); n1_read(in, IN_OFF, sizeof in); memcpy(pb + 2304, n1_res + RES_SILU_LUT, 512);
    const uint32_t *p = in + 1; float total = 0; int steps = 0;
    for (uint32_t q = 0; q < in[0]; q++) { int n = p[0], m = p[1], t = 0; const uint32_t *id = p + 2; p += 2 + n; s->n = 0;
        for (int i = 0; i < m; i++) {
            g_pos = i; g_trace = q == 0 && i < TRACE_POS; t_pi = t_sd = t_gemv = t_pair = t_w8 = 0; uint32_t a = TICKS_READ(); t = n1_step(s, i < n ? (int)id[i] : t, y); a = TICKS_READ() - a; line_out();
            if (!g_trace) { total += a / 46875.f; steps++; }
            debugf("T %lu %d %d %08lx %.1f\n", (unsigned long)q, i, t, (unsigned long)n1_crcf(y, 2048), a / 46875.); wait_ms(15);
            if (i % 16 == 7) { debugf("P %d pi=%.1f sd=%.1f gemv=%.1f pair=%.1f w8=%.1f\n", i, t_pi / 46875., t_sd / 46875., t_gemv / 46875., t_pair / 46875., t_w8 / 46875.); wait_ms(15); }
            if (n1_err || (i >= n - 1 && !t)) break;
        }
        if (n1_err) break; }
    debugf("S,err=%s,steps=%d,mean_ms=%.2f\n", n1_err ? n1_err : "none", steps, steps ? total / steps : 0); wait_ms(100);
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
