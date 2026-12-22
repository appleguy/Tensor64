/* N1 on the N64: cart, SD and RSP back ends for n1.h. The includer defines N1_TRACE / N1_SITE first and may provide its own main loop.
 * Call n1_setup() once after debug, rsp_init and display setup; pi_disarm() before any USB logging. */
#include <libdragon.h>
#include <malloc.h>
#include <stdio.h>
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
#include "n64bin.h"
DEFINE_RSP_UCODE(rsp_l1w4r); DEFINE_RSP_UCODE(rsp_route); DEFINE_RSP_UCODE(rsp_attn);
#define N1_TOKEN
#define N1_RSP
static const uint8_t *n1_find(uint32_t cart);
#define N1_KEPT(c) n1_find(c)
static uint32_t t_cpu[2];
#define N1_T0 uint32_t t0_ = TICKS_READ()
#define N1_T1(k) (t_cpu[k] += TICKS_READ() - t0_)
#define N1_KVW(p) ((n1_kv *)UncachedAddr(p))
#include "n1.h"
static void pi_disarm(void);
static int heap_free(void) { heap_stats_t s; sys_get_heap_stats(&s); return s.total - s.used; }
#define RES_OFF ((N1_CART_END + 15u) & ~15u)
#define IN_OFF ((RES_OFF + N1_RESIDENT_BYTES + 15u) & ~15u)
#define A16 __attribute__((aligned(16)))
static uint32_t t_pi, t_sd, t_gemv, t_pair, t_w8;
/* ---- PI. PWD0 rules (I14/sc64/PWD0-STANDARD.md): SD use leaves ROM_WRITE_ENABLE (cfg 1) on, which closes the fast window, so clear it and check;
 * arming expires after about 1 s; the first word of a burst can be wrong, so start 8 bytes early (3 slow re-reads at a page start);
 * no burst crosses 128 KiB; under 4 KiB use slow timing; never log or touch the SD card while armed. */
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
static uint32_t boot_pi[4], arm_t; static int armed, cfg_dirty = 1;
static void pi_idle(void) { while (REG(0x10) & 3) {} }
/* latency under about 18 can return a late first word when the cart SDRAM is busy: 5 gave about one bad read per 160 tokens */
static void pi_profile(uint32_t lat, uint32_t pwd) { pi_idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void pi_boot(void) { pi_idle(); for (int i = 0; i < 4; i++) REG(0x14 + 4 * i) = boot_pi[i]; }
static void io_w(uint32_t a, uint32_t v) { pi_idle(); PI32(a) = v; pi_idle(); }
static uint32_t io_r(uint32_t a) { pi_idle(); uint32_t v = PI32(a); pi_idle(); return v; }
#ifdef N1_EMU                                  /* emulator build: no SC64 registers, Engram rows replayed from the ROM */
static int sc64_cmd(char c, uint32_t a, uint32_t b, uint32_t *r1) { if (r1) *r1 = 0; return 0; }
static void pi_arm(int m) { pi_boot(); armed = m; arm_t = TICKS_READ(); }
#else
static void sc64_unlock(void) { io_w(0x1FFF0010u, 0); io_w(0x1FFF0010u, 0x5F554E4C); io_w(0x1FFF0010u, 0x4F434B5F); }
static int sc64_cmd(char c, uint32_t a, uint32_t b, uint32_t *r1) {
    sc64_unlock(); io_w(0x1FFF0004u, a); io_w(0x1FFF0008u, b); io_w(0x1FFF0000u, (uint32_t)c); uint32_t v; int n = 2000000; while (((v = io_r(0x1FFF0000u)) >> 31) && --n) {}
    if (r1) *r1 = io_r(0x1FFF0008u); return !n || (v >> 30 & 1);
}
static void pi_arm(int m) { pi_boot(); sc64_unlock(); io_w(0x1FFF0040u, 0x53430000u | m); armed = m; arm_t = TICKS_READ(); }
#endif
static void ld_drain(void);
static void pi_disarm(void) { ld_drain(); if (armed) { disable_interrupts(); pi_arm(0); enable_interrupts(); } }
static void pi_dma(uint32_t ram, uint32_t cart, uint32_t n) { pi_idle(); REG(0x00) = ram; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = n - 1; pi_idle(); REG(0x10) = 2; }
static void pi_ready(void) {                   /* PWD0 window open; PI idle, interrupts off */
    if (cfg_dirty) { uint32_t v = 1; pi_boot(); for (int k = 0; k < 3 && v; k++) { sc64_cmd('C', 1, 0, 0); if (sc64_cmd('c', 1, 0, &v)) v = 1; } if (v) n1_err = "cfg 1 stuck"; cfg_dirty = v != 0; }
    if (!armed || TICKS_READ() - arm_t > 46875u * 300) pi_arm(2);
}
/* ---- background expert loads. Right after routing the 32 experts are queued and read one after another into a ring of slots, driven by the PI interrupt,
 * while attention and the refine steps run. Same PWD0 rules as n1_read. ld.used slots have been released by the pair kernel. */
enum { XBYTES = 41280 };
static uint8_t *slot[20]; static int nslot; static uint32_t t_load;
static struct { uint32_t off[32], cart, ram, left; int n, next, used; volatile int loaded, busy; uint32_t last; } ld;
static void pi_go(uint32_t ram, uint32_t cart, uint32_t n) { REG(0x00) = ram; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = n - 1; }
static void ld_step(void) {                    /* PI idle, interrupts off: start the next burst or stop */
    if (!ld.left) {
        if (ld.next == ld.n || ld.next == ld.used + nslot) { ld.busy = 0; pi_boot(); return; }
        ld.cart = 0x10000000u + n1_cart(ld.off[ld.next]); ld.ram = PhysicalAddr(slot[ld.next % nslot]); ld.left = XBYTES; ld.next++; ld.busy = 1;
#ifdef SLOWPI
        pi_profile(0x40, 4);
#else
        pi_ready(); pi_profile(0x28, 0);
#endif
    }
    uint32_t k = 0x20000u - (ld.cart & 0x1FFFF); if (k > ld.left) k = ld.left;
#ifndef SLOWPI
    if (ld.cart & 0x1FFFF) pi_go(ld.ram - 8, ld.cart - 8, k + 8);                 /* the 8 bytes before the data are spare, or already read: see ld_irq */
    else
#endif
    pi_go(ld.ram, ld.cart, k);
    ld.ram += k; ld.cart += k; ld.left -= k;
    ld.last = k;
}
static void ld_irq(void) {
    if (!ld.busy || (REG(0x10) & 3)) return;
#ifndef SLOWPI
    uint32_t c = ld.cart - ld.last; if (!(c & 0x1FFFF)) { pi_profile(0x40, 3); for (int j = 0; j < 3; j++) pi_dma(ld.ram - ld.last, c, 8); pi_profile(0x28, 0); }
#endif
    if (!ld.left) ld.loaded++;
    ld_step();
}
static void ld_kick(void) { disable_interrupts(); if (!ld.busy) { pi_idle(); ld_step(); } enable_interrupts(); }
static void ld_drain(void) { while (ld.busy) {} }
static int slow_read;                          /* 1: standard timing for this read */
static void n1_read(void *d, uint32_t o, uint32_t n) {
    uint32_t t = TICKS_READ(), ram = PhysicalAddr(d), cart = 0x10000000u + n1_cart(o); 
    /* one cache op per 16 bytes costs ~90 ns: nothing to flush for uncached buffers, and past the 8 KiB cache size flushing all of it is cheaper */
    if (((uint32_t)d >> 29) != 5) { if (n >= 8192) data_cache_writeback_invalidate_all(); else data_cache_hit_writeback_invalidate((uint8_t *)d - 16, n + 16); } ld_drain(); disable_interrupts();
#ifndef SLOWPI
    if (n >= 4096 && !slow_read) {
        pi_ready();
        pi_profile(0x28, 0);
        while (n) { uint32_t k = 0x20000u - (cart & 0x1FFFF); if (k > n) k = n;
            if (cart & 0x1FFFF) { volatile uint32_t *q = (volatile uint32_t *)(0xA0000000u + ram - 8); uint32_t a = q[0], b = q[1]; pi_dma(ram - 8, cart - 8, k + 8); q[0] = a; q[1] = b; }
            else { pi_dma(ram, cart, k); pi_profile(0x40, 3); for (int j = 0; j < 3; j++) pi_dma(ram, cart, 8); pi_profile(0x28, 0); }
            ram += k; cart += k; n -= k; }
    } else
#endif
    /* while armed, a burst that crosses 128 KiB wraps, whatever the timing: split here too */
    { pi_profile(0x40, 4); while (n) { uint32_t k = 0x20000u - (cart & 0x1FFFF); if (k > n) k = n; pi_dma(ram, cart, k); ram += k; cart += k; n -= k; } }
    pi_boot(); enable_interrupts(); t_pi += TICKS_READ() - t;
}

/* ---- RSP */
enum { UC_NONE, UC_GEMV, UC_PAIR, UC_ROUTE, UC_ATTN }; static int uc;
static void rsp_start(void) { *SP_PC = 0; rsp_run_async(); }
static void rsp_finish(const char *who) { uint32_t t = TICKS_READ(); while (!(*SP_STATUS & SP_STATUS_HALTED)) if (TICKS_READ() - t > 23437500u) { n1_err = who; *SP_STATUS = SP_WSTATUS_SET_HALT; uc = UC_NONE; break; } }
static void rsp_go(const char *who) { rsp_start(); rsp_finish(who); }
static void rsp_use(int want) {
    if (uc == want) return; uc = want; rsp_wait();
    if (want == UC_PAIR) rsp_load_code(n64bin, sizeof n64bin, 0);
    else { rsp_ucode_t *u = want == UC_GEMV ? &rsp_l1w4r : want == UC_ROUTE ? &rsp_route : &rsp_attn; rsp_load_code(u->code, (uint8_t *)u->code_end - (uint8_t *)u->code, 0); if ((uint8_t *)u->data_end > (uint8_t *)u->data) rsp_load_data(u->data, (uint8_t *)u->data_end - (uint8_t *)u->data, 0); }
}
/* W4 products. Up to 8 groups of 64 inputs fit one launch, which covers every row block; wider inputs take several, each packed while the one before runs. */
typedef struct { struct { uint32_t pair[32]; uint16_t rem[32]; } g[8]; struct { int16_t hi, lo; } bias[8]; } A16 n1_opnd;
_Static_assert(sizeof(n1_opnd) == 1568, "operand");
static n1_opnd opnd[2]; static uint16_t res[2][64 * 36] A16; static uint32_t args[16] A16; static uint32_t t_gwait;
static inline int32_t ri(float v) { v += 12582912.f; int32_t u; memcpy(&u, &v, 4); return u; }      /* 0x4B400000 + nearest even integer */
static void w4_pack(n1_opnd *o, const float *x, float inv, int k) {
    for (int g = 0; g < k; g++) { int sum = 0; uint32_t *pr = o->g[g].pair; uint16_t *rm = o->g[g].rem;
        for (int j = 0; j < 32; j++, x += 2) { int l = ri(x[0] * inv) - 0x4B400000, r = ri(x[1] * inv) - 0x4B400000; pr[j] = (uint32_t)l << 16 | (uint16_t)((r >> 4) - l); rm[j] = (uint16_t)(r << 12); sum += l + r; }
        o->bias[g].hi = (-sum) >> 4; o->bias[g].lo = (-sum) & 15; }
    data_cache_hit_writeback(o, sizeof *o);
}
static void w4_acc(int32_t *a, const uint16_t *p, int rows, int first) {
    int32_t bad = 0; for (int i = 0; i < rows; i += 8, p += 16) for (int j = 0; j < 8; j++) { int32_t v = (int32_t)((uint32_t)p[j + 8] << 16 | p[j]); if (first) a[i + j] = v; else { int32_t s = (int32_t)((uint32_t)a[i + j] + (uint32_t)v); bad |= (s ^ v) & (s ^ a[i + j]); a[i + j] = s; } }
    if (bad < 0) n1_err = "Q6 range";
}
static void w4_wait(void) { uint32_t t = TICKS_READ(); rsp_finish("gemv timeout"); t_gwait += TICKS_READ() - t; }
static void n1_w4(float *y, const uint8_t *t, int rows, int cols, const float *x) {
    static int32_t a[512]; uint32_t t0 = TICKS_READ(); float pk = n1_peak(x, cols); if (pk < 1e-8f) pk = 1e-8f; float s = pk / 8191.f, inv = 1.f / s, f = s / 64.f; int G = cols / 64, R = rows / 32, n = 0;
    rsp_use(UC_GEMV);
    for (int g0 = 0; g0 < G; g0 += 8, n++) { int k = G - g0 < 8 ? G - g0 : 8; n1_opnd *o = opnd + (n & 1); w4_pack(o, x + 64 * g0, inv, k);
        if (n) { w4_wait(); w4_acc(a, res[~n & 1], rows, n == 1); }
        args[0] = PhysicalAddr(o); args[1] = PhysicalAddr(t + g0 * N1_TILE); args[2] = PhysicalAddr(res[n & 1]); args[3] = R; args[4] = args[5] = 0; args[6] = (G - k) * N1_TILE; args[7] = k;
        data_cache_hit_writeback(args, 32); data_cache_hit_invalidate(res[n & 1], 128 * R); rsp_load_data(args, 32, 0xf00); rsp_start(); }
    w4_wait(); const uint16_t *p = res[~n & 1];
    if (n > 1) { w4_acc(a, p, rows, 0); for (int i = 0; i < rows; i++) y[i] = (float)a[i] * f; }
    else for (int i = 0; i < rows; i += 8, p += 16, y += 8) for (int j = 0; j < 8; j++) y[j] = (float)(int32_t)((uint32_t)p[j + 8] << 16 | p[j]) * f;
    t_gemv += TICKS_READ() - t0;
}
static void n1_rsp_gemv(int64_t *o, const uint8_t *t, int rows, int cols, const int16_t *q) {    /* integer in, integer out: only the experts' shared up projection */
    static float x[512]; if (cols > 512) { n1_err = "gemv width"; return; } for (int i = 0; i < cols; i++) x[i] = q[i];
    rsp_use(UC_GEMV); w4_pack(opnd, x, 1.f, cols / 64); args[0] = PhysicalAddr(opnd); args[1] = PhysicalAddr(t); args[2] = PhysicalAddr(res); args[3] = rows / 32; args[4] = args[5] = args[6] = 0; args[7] = cols / 64;
    data_cache_hit_writeback(args, 32); data_cache_hit_invalidate(res, 4 * rows); rsp_load_data(args, 32, 0xf00); rsp_go("gemv timeout"); const uint16_t *p = res[0];
    for (int i = 0; i < rows; i++) { int j = 2 * (i & ~7) + (i & 7); o[i] += (int32_t)((uint32_t)p[j + 8] << 16 | p[j]); }
}
static struct { uint32_t cart; int32_t sum[128]; } wsum[26]; static int nsum;   /* 10 router + 16 head blocks */
static void n1_rsp_w8(int32_t *d, const uint8_t *b, uint32_t cart, const int16_t *x) {
    static uint16_t xq[512] A16; uint32_t t0 = TICKS_READ(); int k = 0; while (k < nsum && wsum[k].cart != cart) k++;
    if (k == nsum) { if (k == 26) { n1_err = "W8 blocks"; return; } nsum++; wsum[k].cart = cart; const int8_t *w = (const int8_t *)b; for (int r = 0; r < 128; r++) { int s = 0; for (int i = 0; i < 512; i++) s += *w++; wsum[k].sum[r] = s; } }
    for (int i = 0; i < 512; i++) xq[i] = x[i] + 8192; data_cache_hit_writeback(xq, sizeof xq); data_cache_hit_invalidate(res, 6144);
    args[0] = PhysicalAddr(xq); args[1] = PhysicalAddr(b); args[2] = PhysicalAddr(res); args[3] = 64; data_cache_hit_writeback(args, 32); rsp_use(UC_ROUTE); rsp_load_data(args, 32, 0xf00); rsp_go("w8 timeout");
    for (int r = 0; r < 128; r++) { const uint16_t *p = res[0] + 24 * r; int64_t s = 0; for (int l = 0; l < 8; l++) s += ((int64_t)(int16_t)p[16 + l] << 32) + ((uint32_t)p[8 + l] << 16) + p[l]; d[r] = (int32_t)((s - ((int64_t)wsum[k].sum[r] << 21)) >> 8); }
    t_w8 += TICKS_READ() - t0;
}
static const n1_lane *attn_run(int mode, const void *cache, const int16_t *operand, uint32_t bytes, int blocks) {
    static n1_lane out[128] A16; rsp_use(UC_ATTN); args[0] = mode; args[1] = PhysicalAddr(cache); args[2] = PhysicalAddr(operand); args[3] = PhysicalAddr(out); args[4] = blocks;
    data_cache_hit_writeback(operand, bytes); data_cache_hit_writeback(args, 32); data_cache_hit_invalidate(out, sizeof out); rsp_load_data(args, 24, 0xf00); rsp_go("attention timeout"); return out;
}
static const n1_lane *n1_rsp_dots(const n1_kv *kv, const int16_t *c4, int n) { return attn_run(0, kv->k, c4, 1024, (n + 7) >> 3); }
static const n1_lane *n1_rsp_sums(const n1_kv *kv, const int16_t *w, int n) { return attn_run(1, kv->v, w, 2048, (n + 15) >> 4); }
static uint8_t *pb;                            /* uncached: x 0, y 1024, us 2048, lut 2304, scratch 4096 (832 used), out 5120 */
static void n1_prefetch(int L, const int16_t *ids) { ld_drain(); for (int e = 0; e < 32; e++) ld.off[e] = N1_EXPERT[L][ids[e]]; ld.n = 32; ld.next = ld.used = ld.loaded = 0; ld.left = 0; ld_kick(); }
static void n1_rsp_pairs(int64_t *acc, int L, const int16_t *x1, const int16_t *x2, const int64_t *us, const int16_t *ids, const int16_t *mq, int gs, int cs) {
    static uint8_t zero[4096] A16; uint16_t *w = (uint16_t *)(pb + 2048); memcpy(pb, x1, 1024); memcpy(pb + 1024, x2, 1024);
    for (int j = 0; j < 3; j++) for (int i = 0; i < 32; i++) w[32 * j + i] = (uint16_t)(us[i] >> (16 * j));
    rsp_use(UC_PAIR); rsp_load_data(zero, 4096, 0);
    for (int e = 0; e < 32; e += 2) { uint32_t t = TICKS_READ(); while (ld.loaded < e + 2) if (TICKS_READ() - t > 23437500u) { n1_err = "expert load timeout"; return; }
        t_load += TICKS_READ() - t;
        const uint32_t a[14] = { 1, PhysicalAddr(pb), PhysicalAddr(pb + 1024), PhysicalAddr(slot[e % nslot]), PhysicalAddr(slot[(e + 1) % nslot]), PhysicalAddr(pb + 4096), PhysicalAddr(pb + 2048), PhysicalAddr(pb + 2304), PhysicalAddr(pb + 5120), 1 + (e > 0), gs, cs, mq[e], mq[e + 1] };
        memcpy(args, a, sizeof a); data_cache_hit_writeback(args, 64); rsp_load_data(args, 56, 4032); rsp_start();
        t = TICKS_READ(); rsp_finish("pair timeout"); t_pair += TICKS_READ() - t; ld.used = e + 2; ld_kick(); }
    const uint16_t *o = (const uint16_t *)(pb + 5120);
    for (int i = 0; i < 512; i++) { int b = 96 * (i / 32) + (i & 31); acc[i] = ((int64_t)(int16_t)o[b + 64] << 32) + ((uint32_t)o[b + 32] << 16) + o[b]; }
}

/* ---- Engram table: file on SD, read by sector through a cluster map (the file may be fragmented) */
#ifdef N1_EMU
static uint32_t sd_csize, sd_breaks, emu_row;
static int sd_open(const char *path) { return 0; }
static void n1_row(uint8_t *d, uint32_t r) {
    static uint8_t b[96] A16; n1_read(b + 16, IN_OFF + 4096 + 72 * emu_row++, 72); uint32_t h; memcpy(&h, b + 16, 4); if (h != r) n1_err = "row replay"; memcpy(d, b + 24, 64);
}
#else
static uint32_t *sd_map, sd_csize, sd_breaks, sd_db; static uint8_t sec[512] A16; static uint32_t sec_no = ~0u;
static int sd_open(const char *path) {         /* 0 = ok, else the stage that failed */
    static FIL f; if (!debug_init_sdfs("sd:/", -1)) return 1;
    int r = f_open(&f, path, FA_READ); if (r != FR_OK) return 100 + r;
    if (f_size(&f) != 536870912u) return 2;
    FATFS *fs = f.obj.fs; sd_csize = fs->csize; sd_db = fs->database; uint32_t bytes = 512 * sd_csize, n = (536870912u + bytes - 1) / bytes;
    if (!(sd_map = malloc(4 * n))) return 3;
    for (uint32_t c = 0; c < n; c++) { uint32_t o = (c + 1) * bytes; if (o > 536870912u) o = 536870912u; if (f_lseek(&f, o) != FR_OK) return 4; sd_map[c] = f.clust; sd_breaks += c && f.clust != sd_map[c - 1] + 1; }
    return 0;
}
static void n1_row(uint8_t *d, uint32_t r) {
    uint32_t t = TICKS_READ(), s = r / 8; if (s != sec_no) { sec_no = ~0u; pi_disarm(); cfg_dirty = 1; if (disk_read(0, sec, sd_db + (LBA_t)(sd_map[s / sd_csize] - 2) * sd_csize + s % sd_csize, 1) != RES_OK) n1_err = "SD read"; else sec_no = s; }
    memcpy(d, sec + 64 * (r & 7), 64); t_sd += TICKS_READ() - t; }
#endif

/* Core weights are used three times a token: keep them in RAM, then as much of the head and adapters as fits. Each block is checked against a second read at standard timing. */
static struct { uint32_t cart; uint8_t *p; } kept[52]; static int nkept; static uint32_t kept_bytes;
static const uint8_t *n1_find(uint32_t cart) { for (int i = 0; i < nkept; i++) if (kept[i].cart == cart) return kept[i].p; return 0; }
static int n1_hold(const t64_blk *b, int one) {
    uint32_t n = 0; for (const t64_blk *q = b; q->bytes; q++) { n += q->bytes; if (one) break; }
    if (nkept == 52 || heap_free() < (int)n + 0x20000) return 0;
    uint8_t *p = memalign(16, n + 48); if (!p) return 0; p += 16; uint32_t o = 0;
    for (; o < n; o += b->bytes, b++) { int t = 0; for (; t < 3; t++) { n1_read(p + o, b->cart, b->bytes); slow_read = 1; n1_read(n1_buf, b->cart, b->bytes); slow_read = 0; if (!memcmp(p + o, n1_buf, b->bytes)) break; }
        if (t == 3) { n1_err = "weights read differently twice"; free(p - 16); return 0; } if (!o) kept[nkept].cart = b->cart; }
    kept[nkept++].p = p; kept_bytes += n; return 1;
}
static void n1_hold_all(void) {
    n1_hold(N1_REFINE[0], 0);
    for (int L = 0; L < 5 && !n1_err; L++) { n1_hold(N1_QKV[L], 0); n1_hold(N1_O[L], 0); n1_hold(N1_SHARED[L], 0); for (const t64_blk *b = N1_ROUTE[L]; b->bytes; b++) n1_hold(b, 1); }
    for (const t64_blk *b = N1_HEAD[0]; b->bytes; b++) if (!n1_hold(b, 1)) return;
    for (int L = 0; L < 5; L++) if (!n1_hold(N1_AD2[L], 0) || !n1_hold(N1_AD3[L], 0)) return;
}
static n1_state *n1_st;
/* boot_pi must be read before anything else changes the PI timing: call first in main */
static void n1_boot(void) { for (int i = 0; i < 4; i++) boot_pi[i] = REG(0x14 + 4 * i); }
static const char *n1_setup(void) {
    static const char *volatile id = N1_IMAGE; (void)id;   /* mkrom.py looks for it in the program */
    static char e[40]; int r = sd_open(N1_TABLE); if (r) { snprintf(e, sizeof e, "SD table, stage %d", r); return e; }
    n1_res = memalign(16, N1_RESIDENT_BYTES + 32); n1_buf = memalign(16, 700032); pb = malloc_uncached(0x2000); n1_st = memalign(16, sizeof *n1_st);
    if (!n1_res || !n1_buf || !pb || !n1_st) return "out of memory (needs the Expansion Pak)";
    data_cache_hit_writeback_invalidate(n1_st, sizeof *n1_st);   /* the caches in it are written uncached */
    n1_res += 16; n1_buf += 16;                /* n1_read uses the 8 bytes before a buffer */
    uint32_t rn = (N1_RESIDENT_BYTES + 15) & ~15u; int tr = 0;
    for (; tr < 3; tr++) { n1_read(n1_res, RES_OFF, rn); slow_read = 1; n1_read(n1_buf, RES_OFF, rn); slow_read = 0; if (!memcmp(n1_res, n1_buf, rn)) break; }
    if (tr == 3) return "tables read differently twice";
    memcpy(pb + 2304, n1_res + RES_SILU_LUT, 512); n1_hold_all();
    while (nslot < 20 && (nslot < 4 || heap_free() > 0x20000 + XBYTES + 48)) { uint8_t *q = memalign(16, XBYTES + 32); if (!q) break; data_cache_hit_writeback_invalidate(q, XBYTES + 32); slot[nslot++] = q + 16; }
    if (nslot < 4) return "out of memory for experts";
    register_PI_handler(ld_irq); set_PI_interrupt(1); return n1_err;
}
