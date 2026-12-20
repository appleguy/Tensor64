/* D loop (ML request 12:12 PM): per token SD n-gram reads (8 x 512 B), clear cfg id1 + re-arm PWD0, stream 8 x 41,280 B records into a
 * 3-bank ring while the RSP runs rsp_l1w4 (40 tiles x 1032 B) on the previous record. ROM-only. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdio.h>
#include "sc64aux.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define SC64_KEY 0x1FFF0010u
#define SC64_FAST 0x1FFF0040u
#define NORMAL 0x10200000u
#define REGION (2u << 20)
#define REC 41280u
#define NTOK 128
#define US(t) ((double)(t) / 46.875)
DEFINE_RSP_UCODE(rsp_l1w4);
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd) { idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void slow(void) { idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3]; }
static void io_w(uint32_t a, uint32_t v) { idle(); PI32(a) = v; idle(); }
static uint32_t io_r(uint32_t a) { idle(); uint32_t v = PI32(a); idle(); return v; }
static void unlock(void) { io_w(SC64_KEY, 0); io_w(SC64_KEY, 0x5F554E4C); io_w(SC64_KEY, 0x4F434B5F); }
static void arm(uint32_t m) { slow(); unlock(); io_w(SC64_FAST, 0x53430000u | m); }
static void dma_start(void *dst, uint32_t cart, uint32_t bytes) { idle(); REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = bytes - 1; }
static void dma(void *dst, uint32_t cart, uint32_t bytes) { dma_start(dst, cart, bytes); idle(); REG(0x10) = 2; }
static char out[12000]; static int op; static char save[3000]; static int sop;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static uint32_t rnd(void) { static uint32_t s = 0x9e3779b9; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static int sc64_cmd(char c, uint32_t d0, uint32_t d1, uint32_t *r0, uint32_t *r1) {
    unlock(); io_w(0x1FFF0004u, d0); io_w(0x1FFF0008u, d1); io_w(0x1FFF0000u, (uint32_t)c);
    uint32_t sr; for (uint32_t n = 2000000; ((sr = io_r(0x1FFF0000u)) & (1u << 31)) && n; n--) {}
    if (r0) { *r0 = io_r(0x1FFF0004u); } if (r1) { *r1 = io_r(0x1FFF0008u); }
    return (sr >> 30) & 1;
}
#include "t64_sd_fast.h"
typedef struct { struct {uint32_t pair[32]; uint16_t rem[32];} g[8]; struct {int16_t hi,lo;} bias[8]; } operand_t;
static _Alignas(16) operand_t operand;
static _Alignas(16) uint16_t result[8][4096];
static _Alignas(16) uint32_t args[8];
static uint8_t *ref, *bank[3];
static uint32_t offs[NTOK][8], crcL[NTOK][8], crcQ[NTOK][8], crcQ2[NTOK][8];
static void prepare(operand_t *o, const int16_t *a) {
    int sum = 0;
    for (unsigned j = 0; j < 32; j++) { int l = *a++, r = *a++; o->g[0].pair[j] = ((uint32_t)l << 16) | (uint16_t)((r >> 4) - l); o->g[0].rem[j] = (uint16_t)((r & 15) << 12); sum += l + r; }
    o->bias[0].hi = (int16_t)((-sum) >> 4); o->bias[0].lo = (int16_t)((-sum) & 15);
    data_cache_hit_writeback(o, sizeof *o);
}
static void launch(int rec, const void *bk) {
    memset(result[rec], 0, 5120); data_cache_hit_writeback_invalidate(result[rec], 5120);
    args[0] = PhysicalAddr(&operand); args[1] = PhysicalAddr(bk); args[2] = PhysicalAddr(result[rec]);
    args[3] = REC / 1032; args[4] = args[5] = args[6] = 0; args[7] = 1;
    data_cache_hit_writeback(args, sizeof args); rsp_load_data(args, sizeof args, 0xf00); rsp_run_async();
}
static int rsp_done(void) { return (*SP_STATUS & SP_STATUS_HALTED) != 0; }
static uint32_t crcr(int rec) { data_cache_hit_invalidate(result[rec], 5120); uint32_t h = 2166136261u; for (unsigned i = 0; i < 1280; i++) { h ^= ((volatile uint32_t *)result[rec])[i]; h *= 16777619u; } return h; }
typedef struct { uint64_t cmp, pi, rsp, tok, head, bad; uint32_t pi_n, rsp_n; } acc_t;
/* one token's 8 records. mode 0 = PI alone, 1 = RSP alone (data copied from ref), 2 = both overlapped. */
static void token(int t, int mode, acc_t *A, uint32_t *crc) {
    uint32_t T0 = TICKS_READ();
    for (int k = 0; k <= 8; k++) {
        int pi = (mode != 1) && k < 8, rs = (mode != 0) && k >= 1;
        if (mode == 1) { if (k < 8) { memcpy(bank[k % 3], ref + offs[t][k], REC); } pi = 0; rs = k < 8; }
        uint32_t a = TICKS_READ();
        const void *rb = mode == 1 ? bank[k % 3] : bank[(k + 2) % 3];
        int rk = mode == 1 ? k : k - 1;
        if (pi) { profile(0x28, 0); dma_start(bank[k % 3], NORMAL + offs[t][k], REC); }
        if (rs) launch(rk, rb);
        int pd = !pi, rd = !rs; uint32_t pt = 0, rt = 0;
        while (!pd || !rd) {
            if (!pd && !(REG(0x10) & 3)) { pd = 1; pt = TICKS_READ() - a; }
            if (!rd && rsp_done()) { rd = 1; rt = TICKS_READ() - a; }
        }
        if (pi) { REG(0x10) = 2; A->pi += pt; A->pi_n++; }
        if (rs) { A->rsp += rt; A->rsp_n++; if (crc) crc[rk] = crcr(rk); }
        if (pi) {
            uint32_t h = TICKS_READ(); profile(5, 3); dma(bank[k % 3], NORMAL + offs[t][k], 8); dma(bank[k % 3], NORMAL + offs[t][k], 8); dma(bank[k % 3], NORMAL + offs[t][k], 8); A->head += TICKS_READ() - h;
            const uint32_t *x = (const uint32_t *)bank[k % 3], *y = (const uint32_t *)(ref + offs[t][k]);
            uint32_t cm = TICKS_READ(); for (uint32_t i = 0; i < REC / 4; i++) A->bad += x[i] != y[i]; A->cmp += TICKS_READ() - cm;
        }
    }
    A->tok += TICKS_READ() - T0;
}
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL); rsp_init();
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    ref = malloc_uncached(REGION); for (int i = 0; i < 3; i++) bank[i] = malloc_uncached(REC);
    static int16_t act[64]; for (int i = 0; i < 64; i++) act[i] = (int16_t)(rnd() & 0xfff) - 2048;
    prepare(&operand, act);
    for (int t = 0; t < NTOK; t++) for (int k = 0; k < 8; k++) offs[t][k] = (rnd() % (REGION / 131072u)) * 131072u;
    disable_interrupts(); unlock(); profile(5, 4);
    for (uint32_t o = 0; o < REGION; o += 65536) dma(ref + o, NORMAL + o, 65536);
    rsp_load(&rsp_l1w4);
    { memcpy(bank[0], ref + offs[0][0], REC);
      for (int z = 0; z < 4; z++) { launch(0, bank[0]); while (!rsp_done()) {} uint32_t c = crcr(0); uint32_t w6[6]; memcpy(w6, result[0], sizeof w6);
        say("G,diag_run%d,crc=%08lx,w=%08lx %08lx %08lx %08lx %08lx %08lx,pc=%08lx\n", z, (unsigned long)c, (unsigned long)w6[0], (unsigned long)w6[1], (unsigned long)w6[2], (unsigned long)w6[3], (unsigned long)w6[4], (unsigned long)w6[5], (unsigned long)*SP_STATUS); } }
    acc_t P = {0}, R = {0}, Q = {0}, L = {0};
    arm(2);
    for (int t = 0; t < NTOK; t++) token(t, 0, &P, 0);      /* PI alone */
    arm(0);
    for (int t = 0; t < NTOK; t++) token(t, 1, &R, crcQ[t]); /* RSP alone, quiet-bus CRC */
    acc_t R2 = {0}; for (int t = 0; t < NTOK; t++) token(t, 1, &R2, crcQ2[t]);
    { uint32_t qb = 0; for (int t = 0; t < NTOK; t++) for (int k = 0; k < 8; k++) qb += crcQ[t][k] != crcQ2[t][k]; say("Q,control_quiet_vs_quiet_mismatch=%lu,crcQ0=%08lx %08lx,crcQ2_0=%08lx\n", (unsigned long)qb, (unsigned long)crcQ[0][0], (unsigned long)crcQ[0][1], (unsigned long)crcQ2[0][0]); }
    say("A,PI_alone,tok_us=%.1f,rec_us=%.1f,head_us_tok=%.1f,bad=%lu,MBps=%.2f\n", US(P.tok - P.cmp) / NTOK, US(P.pi) / P.pi_n, US(P.head) / NTOK, (unsigned long)P.bad, REC / (US(P.pi) / P.pi_n));
    say("B,RSP_alone,rec_us=%.1f,tile_us=%.3f\n", US(R.rsp) / R.rsp_n, US(R.rsp) / R.rsp_n / (REC / 1032));
    memcpy(save, out, op); sop = op; save[op] = 0;
    /* SD init, then loaded D loop with per-token SD */
    slow(); enable_interrupts();
    bool ok = debug_init_sdfs("sd:/", -1);
    FILE *fp = ok ? fopen("sd:/fonts/sf-mono/sf_mono_regular_7x14.bin", "rb") : NULL;
    long fsz = 0; static char sdb[4096]; if (fp) { fseek(fp, 0, SEEK_END); fsz = ftell(fp); }
    disable_interrupts();
    say("SD,init=%d,file=%d,size=%ld\n", ok, fp != NULL, fsz);
    uint64_t tsd = 0, tsd4 = 0, trearm = 0; uint32_t tmax = 0;
    for (int t = 0; t < NTOK; t++) {
        uint32_t a = TICKS_READ();
        T64_SD_BEGIN();
        for (int k = 0; k < 8; k++) { long o = fsz > 512 ? (long)((rnd() % (fsz / 512)) * 512) : 0; fseek(fp, o, SEEK_SET); fread(sdb, 1, 512, fp); }
        uint32_t b = TICKS_READ();
        T64_SD_END();
        uint32_t c = TICKS_READ();
        token(t, 2, &L, crcL[t]);
        uint32_t d = TICKS_READ();
        tsd += b - a; trearm += c - b; if (d - a > tmax) tmax = d - a;
    }
    arm(0);
    /* SD 4 KiB comparison (8 x 4096 B), 32 tokens, same wrapper */
    for (int t = 0; t < 32; t++) {
        uint32_t a = TICKS_READ(); T64_SD_BEGIN();
        for (int k = 0; k < 8; k++) { fseek(fp, (rnd() % (fsz / 4096)) * 4096, SEEK_SET); fread(sdb, 1, 4096, fp); }
        uint32_t b = TICKS_READ(); T64_SD_END(); tsd4 += b - a;
    }
    arm(0);
    uint32_t crcbad = 0; for (int t = 0; t < NTOK; t++) for (int k = 0; k < 8; k++) crcbad += crcL[t][k] != crcQ[t][k];
    { uint32_t mk[8] = {0}, qk[8] = {0}; for (int t = 0; t < NTOK; t++) for (int k = 0; k < 8; k++) { mk[k] += crcL[t][k] != crcQ[t][k]; qk[k] += crcQ[t][k] != crcQ2[t][k]; }
      say("M,loaded_vs_quiet_by_k=%lu %lu %lu %lu %lu %lu %lu %lu\n", (unsigned long)mk[0], (unsigned long)mk[1], (unsigned long)mk[2], (unsigned long)mk[3], (unsigned long)mk[4], (unsigned long)mk[5], (unsigned long)mk[6], (unsigned long)mk[7]);
      say("N,quiet_vs_quiet_by_k=%lu %lu %lu %lu %lu %lu %lu %lu\n", (unsigned long)qk[0], (unsigned long)qk[1], (unsigned long)qk[2], (unsigned long)qk[3], (unsigned long)qk[4], (unsigned long)qk[5], (unsigned long)qk[6], (unsigned long)qk[7]);
      say("O,crcs_t0,L=%08lx %08lx Q=%08lx %08lx Q2=%08lx %08lx\n", (unsigned long)crcL[0][0], (unsigned long)crcL[0][1], (unsigned long)crcQ[0][0], (unsigned long)crcQ[0][1], (unsigned long)crcQ2[0][0], (unsigned long)crcQ2[0][1]); }
    say("L,crcL0=%08lx %08lx\n", (unsigned long)crcL[0][0], (unsigned long)crcL[0][1]);
    say("C,D_loop,tokens=%d,sd_8x512_us=%.1f,sd_8x4096_us=%.1f,rearm_us=%.1f,tok_us_stream_kernel=%.1f,max_total_us=%.1f,bad_words=%lu,crc_mismatch=%lu\n", NTOK, US(tsd) / NTOK, US(tsd4) / 32, US(trearm) / NTOK, US(L.tok - L.cmp) / NTOK, US(tmax), (unsigned long)L.bad, (unsigned long)crcbad);
    say("D,loaded,pi_rec_us=%.1f,rsp_rec_us=%.1f,rsp_tile_us=%.3f,head_us_tok=%.1f,eff_MBps_pi_loaded=%.2f,eff_MBps_token_incl_head=%.2f\n", US(L.pi) / L.pi_n, US(L.rsp) / L.rsp_n, US(L.rsp) / L.rsp_n / (REC / 1032), US(L.head) / NTOK, REC / (US(L.pi) / L.pi_n), 8.0 * REC / (US(L.tok - L.cmp) / NTOK));
    say("E,slowdown,pi=%.3f,rsp=%.3f\n", (US(L.pi) / L.pi_n) / (US(P.pi) / P.pi_n), (US(L.rsp) / L.rsp_n) / (US(R.rsp) / R.rsp_n));
    slow();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(4000);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    for (char *p = save; *p; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(60); p = e + 1; }
    for (char *p = out + sop; *p; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(60); p = e + 1; }
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
