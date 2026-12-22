/* N1 on the N64: cart, SD and RSP back ends for n1.h. The includer defines N1_TRACE / N1_SITE first and may provide its own main loop.
 * Call n1_setup() once after debug, rsp_init and display setup; pi_disarm() before any USB logging. */
#include <libdragon.h>
#include <malloc.h>
#include <stdio.h>
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
DEFINE_RSP_UCODE(rsp_rows); DEFINE_RSP_UCODE(rsp_w8); DEFINE_RSP_UCODE(rsp_pair); DEFINE_RSP_UCODE(rsp_attn);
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
/* -DN1_SERIAL, a timing build: the CPU waits out every launch, so each kernel is timed alone; also launches, blocks and cart bytes */
#ifdef N1_SERIAL
enum { K_ROWS, K_PAIR, K_W8, K_DOTS, K_SUMS, NK }; static uint32_t k_t[NK], k_n[NK], k_blk[NK], k_cart;
#define N1_COUNT(x) (x)
/* events of one token, for the schedule solver: COUNT ticks (46.875 MHz), code, argument. Recorded only while ev_on */
enum { EV_LAUNCH = 0x10, EV_END = 0x20,                      /* + kernel: rows, pair, w8, dots, sums; arg = blocks (pair: experts) */
    EV_BURST = 1, EV_BURST_END, EV_READ, EV_READ_END,        /* cart: background burst, foreground read; arg = bytes / 8 */
    EV_WAIT, EV_WAIT_END, EV_SD, EV_SD_END };                 /* wait on the loader (arg = item); Engram row from SD */
enum { EV_MAX = 6144 };
static struct { uint32_t t; uint16_t code, arg; } ev[EV_MAX]; static uint32_t ev_n; static volatile int ev_on;
static inline void ev_put(int code, uint32_t arg) { if (!ev_on) return; uint32_t i = __atomic_fetch_add(&ev_n, 1, __ATOMIC_RELAXED); if (i < EV_MAX) { ev[i].t = TICKS_READ(); ev[i].code = code; ev[i].arg = arg > 65535 ? 65535 : arg; } }
static uint32_t ev_blk;
#define N1_EV(c, a) ev_put(c, a)
#define N1_BLK(n) (ev_blk = (n))
#else
#define N1_COUNT(x) ((void)0)
#define N1_EV(c, a) ((void)0)
#define N1_BLK(n) ((void)0)
#endif
/* ---- PI. PWD0 rules (I14/sc64/PWD0-STANDARD.md): SD use leaves ROM_WRITE_ENABLE (cfg 1) on, which closes the fast window, so clear it and check;
 * arming expires after about 1 s; the first word of a burst can be wrong, so start 8 bytes early (3 slow re-reads at a page start);
 * no burst crosses 128 KiB; under 4 KiB use slow timing; never log or touch the SD card while armed. */
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
static uint32_t boot_pi[4], arm_t; static int armed, cfg_dirty = 1;
static void pi_idle(void) { while (REG(0x10) & 3) {} }
/* latency under about 18 can return a late first word when the cart SDRAM is busy: 5 gave about one bad read per 160 tokens */
#ifdef N1_EMU                                  /* ares charges long pages too much; 128-byte pages give 47 MB/s, near the 49 MB/s measured on the console */
#define PI_FAST() do { pi_idle(); REG(0x14) = 0; REG(0x18) = 0; REG(0x1C) = 5; REG(0x20) = 0; } while (0)
#else
#define PI_FAST() pi_profile(0x28, 0)
#endif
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
static void ld_pause(void);
/* also stops the background reads until the model needs them again */
static void pi_disarm(void) { ld_pause(); if (armed) { disable_interrupts(); pi_arm(0); enable_interrupts(); } }
static void pi_dma(uint32_t ram, uint32_t cart, uint32_t n) { pi_idle(); REG(0x00) = ram; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = n - 1; pi_idle(); REG(0x10) = 2; }
static void pi_ready(void) {                   /* PWD0 window open; PI idle, interrupts off */
    if (cfg_dirty) { uint32_t v = 1; pi_boot(); for (int k = 0; k < 3 && v; k++) { sc64_cmd('C', 1, 0, 0); if (sc64_cmd('c', 1, 0, &v)) v = 1; } if (v) n1_err = "cfg 1 stuck"; cfg_dirty = v != 0; }
    if (!armed || TICKS_READ() - arm_t > 46875u * 300) pi_arm(2);
}
/* ---- background reads, driven by the PI interrupt while the CPU and RSP compute. One queue, started in order; an item starts once its memory is free:
 * need counts dense matrices released by their readers, tick counts finished expert pairs. Same PWD0 rules as n1_read. */
enum { XBYTES = 41280, SLOT = XBYTES + 32, NQ = 128, NSLOT = 72, HELD = 1 << 30 };
static struct { uint8_t *p; int tick, need, who; } slot[NSLOT]; static int nslot; static uint32_t t_load;     /* free after pair number tick and after need dense matrices are released; who: layer * 256 + expert while held for the next pass */
typedef struct { uint32_t at, ram, step, size; int n, need, tick; } ld_item;      /* n pieces of size bytes, step bytes apart in the image, joined in RAM */
static struct { ld_item q[NQ]; uint32_t cart, ram, left, last, save[2]; int put, blk, pre; volatile int freed, tick, done, busy, hold; } ld;
static void pi_go(uint32_t ram, uint32_t cart, uint32_t n) { REG(0x00) = ram; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = n - 1; }
static uint32_t ld_n, t_rest, rest_t;          /* bytes read in the background, time without such a read */
static void ld_step(void) {                    /* PI idle, interrupts off: start the next burst or stop */
    if (ld.hold || (!ld.left && (ld.done == ld.put || ld.q[ld.done % NQ].need > ld.freed || ld.q[ld.done % NQ].tick > ld.tick))) { if (ld.busy) rest_t = TICKS_READ(); ld.busy = 0; pi_boot(); return; }
    if (!ld.left) { const ld_item *t = &ld.q[ld.done % NQ]; ld.cart = 0x10000000u + n1_cart(t->at + ld.blk * t->step); ld.ram = t->ram + ld.blk * t->size; ld.left = t->size; }
    if (!ld.busy) t_rest += TICKS_READ() - rest_t;
    ld.busy = 1;
#ifdef SLOWPI
    pi_profile(0x40, 4);
#else
    pi_ready(); PI_FAST();
#endif
    uint32_t k = 0x20000u - (ld.cart & 0x1FFFF); if (k > ld.left) k = ld.left; ld.pre = 0;
#ifndef SLOWPI
    if (ld.cart & 0x1FFFF) { volatile uint32_t *q = (volatile uint32_t *)(0xA0000000u + ld.ram - 8); ld.save[0] = q[0]; ld.save[1] = q[1]; ld.pre = 1; pi_go(ld.ram - 8, ld.cart - 8, k + 8); }
    else
#endif
    pi_go(ld.ram, ld.cart, k);
    N1_COUNT(k_cart += k); N1_EV(EV_BURST, k >> 3); ld.ram += k; ld.cart += k; ld.left -= k; ld.last = k; ld_n += k;
}
static void ld_irq(void) {
    if (!ld.busy || (REG(0x10) & 3)) return;
    N1_EV(EV_BURST_END, ld.last >> 3);
#ifndef SLOWPI
    uint32_t a = ld.ram - ld.last; if (ld.pre) { volatile uint32_t *q = (volatile uint32_t *)(0xA0000000u + a - 8); q[0] = ld.save[0]; q[1] = ld.save[1]; }
    else { pi_profile(0x40, 3); for (int j = 0; j < 3; j++) pi_dma(a, ld.cart - ld.last, 8); }
#endif
    if (!ld.left && ++ld.blk == ld.q[ld.done % NQ].n) { ld.blk = 0; ld.done++; }
    ld_step();
}
static void ld_kick(void) { disable_interrupts(); if (!ld.busy) { pi_idle(); ld_step(); } enable_interrupts(); }
static void ld_pause(void) { ld.hold = 1; while (ld.busy) {} }
static void ld_resume(void) { ld.hold = 0; ld_kick(); }
static void ld_free(int n) { if (n > ld.freed) { ld.freed = n; ld_kick(); } }
static void ld_put(uint32_t at, const void *ram, int n, uint32_t step, uint32_t size, int need, int tick) { if (ld.put - ld.done >= NQ) { n1_err = "load queue"; return; } ld.q[ld.put % NQ] = (ld_item){ at, PhysicalAddr(ram), step, size, n, need, tick }; MEMORY_BARRIER(); ld.put++; }   /* the PI interrupt may run here: the entry first, then the count */
static void ld_wait(int n, uint32_t *t) { if (ld.done >= n) return; N1_EV(EV_WAIT, n); uint32_t a = TICKS_READ(); ld_resume(); while (ld.done < n) if (TICKS_READ() - a > 23437500u) { n1_err = "cart load timeout"; return; } *t += TICKS_READ() - a; N1_EV(EV_WAIT_END, n); }
static int slow_read;                          /* 1: standard timing for this read */
static void n1_read(void *d, uint32_t o, uint32_t n) {
    uint32_t t = TICKS_READ(), ram = PhysicalAddr(d), cart = 0x10000000u + n1_cart(o); 
    N1_COUNT(k_cart += n); N1_EV(EV_READ, n >> 3);
    /* one cache op per 16 bytes costs ~90 ns: nothing to flush for uncached buffers, and past the 8 KiB cache size flushing all of it is cheaper */
    if (((uint32_t)d >> 29) != 5) { if (n >= 8192) data_cache_writeback_invalidate_all(); else data_cache_hit_writeback_invalidate((uint8_t *)d - 16, n + 16); } int hold = ld.hold; ld_pause(); disable_interrupts();
#ifndef SLOWPI
    if (n >= 4096 && !slow_read) {
        pi_ready();
        PI_FAST();
        while (n) { uint32_t k = 0x20000u - (cart & 0x1FFFF); if (k > n) k = n;
            if (cart & 0x1FFFF) { volatile uint32_t *q = (volatile uint32_t *)(0xA0000000u + ram - 8); uint32_t a = q[0], b = q[1]; pi_dma(ram - 8, cart - 8, k + 8); q[0] = a; q[1] = b; }
            else { pi_dma(ram, cart, k); pi_profile(0x40, 3); for (int j = 0; j < 3; j++) pi_dma(ram, cart, 8); PI_FAST(); }
            ram += k; cart += k; n -= k; }
    } else
#endif
    /* while armed, a burst that crosses 128 KiB wraps, whatever the timing: split here too */
    { pi_profile(0x40, 4); while (n) { uint32_t k = 0x20000u - (cart & 0x1FFFF); if (k > n) k = n; pi_dma(ram, cart, k); ram += k; cart += k; n -= k; } }
    pi_boot(); enable_interrupts(); N1_EV(EV_READ_END, 0); if (!hold) ld_resume(); t_pi += TICKS_READ() - t;
}

/* ---- RSP */
enum { UC_NONE, UC_GEMV, UC_PAIR, UC_W8, UC_ATTN }; static int uc;
/* several programs publish progress in DMEM, so wait there; every start waits for the program before it */
static void rsp_finish(const char *who) { uint32_t t = TICKS_READ(); while (!(*SP_STATUS & SP_STATUS_HALTED)) if (TICKS_READ() - t > 23437500u) { n1_err = who; *SP_STATUS = SP_WSTATUS_SET_HALT; uc = UC_NONE; break; } }
static uint32_t t_idle;                        /* CPU time spent waiting for the RSP */
static void n1_idle(void) { if (*SP_STATUS & SP_STATUS_HALTED) return; uint32_t t = TICKS_READ(); rsp_finish("RSP timeout"); t_idle += TICKS_READ() - t; }
#ifdef N1_SERIAL
static uint32_t args[16] A16;
static void rsp_start(void) { *SP_PC = 0; int k = uc == UC_GEMV ? K_ROWS : uc == UC_PAIR ? K_PAIR : uc == UC_W8 ? K_W8 : args[0] ? K_SUMS : K_DOTS;
    uint32_t blk = k == K_ROWS ? args[3] : k == K_PAIR ? 2 : k == K_W8 ? ev_blk : args[4]; N1_EV(EV_LAUNCH + k, blk); uint32_t t = TICKS_READ(); rsp_run_async(); rsp_finish("RSP timeout");
    k_t[k] += TICKS_READ() - t; k_n[k]++; N1_EV(EV_END + k, blk); }
#else
static void rsp_start(void) { *SP_PC = 0; rsp_run_async(); }
#endif
static void rsp_use(int want) {
    n1_idle(); if (uc == want) return; uc = want; rsp_wait();
    rsp_ucode_t *u = want == UC_GEMV ? &rsp_rows : want == UC_PAIR ? &rsp_pair : want == UC_W8 ? &rsp_w8 : &rsp_attn; rsp_load_code(u->code, (uint8_t *)u->code_end - (uint8_t *)u->code, 0); if ((uint8_t *)u->data_end > (uint8_t *)u->data) rsp_load_data(u->data, (uint8_t *)u->data_end - (uint8_t *)u->data, 0);
}
/* W4 products, see n1.h. Up to 8 groups of 64 inputs fit one launch, which covers every row block; the kernel publishes finished row blocks at 0xf10. */
typedef struct { int16_t x[8][64], seed[8][4]; } A16 n1_opnd;
_Static_assert(sizeof(n1_opnd) == 1088, "operand");
/* what both kernels want to know about 64 inputs with that sum */
static inline void w4_seed(int16_t *s, int sum) { int a = -sum, v = 17 * a; s[0] = a >> 4; s[1] = a & 15; s[2] = v >> 16; s[3] = v; }
static n1_opnd opnd[5]; static struct { float f; int k; } opi[5]; static uint16_t res[4][64 * 36] A16; static float resf[4]; static int res_on = -1;   /* the result being written */
#ifndef N1_SERIAL
static uint32_t args[16] A16;
#endif
#define W4_DONE (*(volatile uint32_t *)0xA4000F10u)
static void w4_pack(n1_opnd *o, const float *x, float inv, int k) {
    for (int g = 0; g < k; g++) { int sum = 0; int16_t *q = o->x[g];
        for (int j = 0; j < 64; j += 8, x += 8, q += 8) { N1_OWN1(q); for (int i = 0; i < 8; i++) { int v = n1_ri(x[i] * inv); q[i] = v; sum += v; } }
        w4_seed(o->seed[g], sum); }
    data_cache_hit_writeback(o->x, k * sizeof o->x[0]); data_cache_hit_writeback(o->seed, sizeof o->seed);
}
static void w4_run(const n1_opnd *o, const uint8_t *t, uint16_t *out, int blocks, int skip, int k) {
    rsp_use(UC_GEMV); args[0] = PhysicalAddr(o); args[1] = PhysicalAddr(t); args[2] = PhysicalAddr(out); args[3] = blocks; args[4] = args[5] = 0; args[6] = skip; args[7] = k;
    data_cache_hit_writeback(args, 32); data_cache_hit_invalidate(out, 128 * blocks); rsp_load_data(args, 32, 0xf00); N1_COUNT(k_blk[K_ROWS] += blocks); rsp_start();
}
static void n1_w4_prep(int o, const float *x, int cols, float pk) { uint32_t t0 = TICKS_READ(); if (pk < 1e-8f) pk = 1e-8f; float s = pk / 8191.f; opi[o].f = s / 64.f; opi[o].k = cols / 64; w4_pack(opnd + o, x, 1.f / s, cols / 64); t_gemv += TICKS_READ() - t0; }
static void n1_w4_go(int o, int r, const uint8_t *t, int rows) { w4_run(opnd + o, t, res[r], rows / 32, 0, opi[o].k); resf[r] = opi[o].f; res_on = r; }
static inline int32_t w4_at(const uint16_t *p, int j) { return (int32_t)((uint32_t)p[j + 8] << 16 | p[j]); }
static float n1_w4_f(int r) { return resf[r]; }
static void w4_wait(int b) { uint32_t t = TICKS_READ(); while ((int)W4_DONE <= b) { if (TICKS_READ() - t > 23437500u) { n1_err = "gemv timeout"; return; } for (int i = 0; i < 8; i++) __asm__ volatile("nop"); } t_idle += TICKS_READ() - t; }
static const n1_ua *n1_w4_at(int r, int i) { if (!(i & 31) && res_on == r && uc == UC_GEMV && (int)W4_DONE <= i / 32) w4_wait(i / 32); return (const n1_ua *)(res[r] + 2 * (i & ~7)); }
static void n1_w4_get(float *y, int r, int from, int n) { float f = resf[r]; for (int i = 0; i < n; i += 8, y += 8) { float v[8]; n1_lane8(v, n1_w4_at(r, from + i), f); N1_OWN(y); for (int j = 0; j < 8; j++) y[j] = v[j]; } }
static void w4_acc(int32_t *a, const uint16_t *p, int rows, int first) {
    int32_t bad = 0; for (int i = 0; i < rows; i += 8, p += 16) for (int j = 0; j < 8; j++) { int32_t v = w4_at(p, j); if (first) a[i + j] = v; else { int32_t s = (int32_t)((uint32_t)a[i + j] + (uint32_t)v); bad |= (s ^ v) & (s ^ a[i + j]); a[i + j] = s; } }
    if (bad < 0) n1_err = "Q6 range";
}
/* one launch per 8 groups, each packed while the one before runs; operand slots 3 and 4, result slots 0 and 3 */
static void n1_w4wide(float *y, const uint8_t *t, int rows, int cols, const float *x, float pk) {
    static int32_t a[512]; uint32_t t0 = TICKS_READ(); if (pk < 1e-8f) pk = 1e-8f; float s = pk / 8191.f, inv = 1.f / s, f = s / 64.f; int G = cols / 64, n = 0;
    for (int g0 = 0; g0 < G; g0 += 8, n++) { int k = G - g0 < 8 ? G - g0 : 8; w4_pack(opnd + 3 + (n & 1), x + 64 * g0, inv, k);
        w4_run(opnd + 3 + (n & 1), t + g0 * N1_TILE, res[n & 1 ? 3 : 0], rows / 32, (G - k) * N1_TILE, k); if (n) w4_acc(a, res[n & 1 ? 0 : 3], rows, n == 1); }
    n1_idle(); res_on = -1; w4_acc(a, res[n & 1 ? 0 : 3], rows, n == 1); for (int i = 0; i < rows; i++) y[i] = (float)a[i] * f;
    t_gemv += TICKS_READ() - t0;
}
/* 8-bit layers, see n1.h; all blocks are in RAM and went through w8_prep. One launch computes up to 16 blocks of 128 sums, in order */
static struct { int32_t d[16][128]; } w8r A16; static const float *w8s[16];
/* the head comes from the cart in every token, already in the order of the kernel (mkrom.py); the routing layers stay in RAM */
static void n1_w8_go(const t64_blk *b, const int16_t *x) {
    static uint32_t a[20] A16; uint32_t t0 = TICKS_READ(); int n = 0; const uint8_t *big = b->cart == N1_HEAD[0][0].cart ? n1_streamed(b) : 0; if (big) n1_streamed(b + 8); rsp_use(UC_W8);
    for (; b->bytes && n < 16; b++, n++) { const uint8_t *p = big ? big + 66048 * n : n1_find(b->cart); if (!p) { n1_err = "8-bit block not in memory"; return; } if (big) data_cache_hit_invalidate((void *)(p + 65536), 512); a[3 + n] = PhysicalAddr(p); w8s[n] = (const float *)(p + 65536); }
    a[0] = PhysicalAddr(x); a[1] = PhysicalAddr(w8r.d); a[2] = n; a[3 + n] = a[3]; data_cache_hit_writeback(x, 1024); data_cache_hit_writeback(a, sizeof a); data_cache_hit_invalidate(w8r.d, 512 * n);
    for (int k = 0; k < n; k++) *(volatile int32_t *)UncachedAddr(&w8r.d[k][127]) = INT32_MIN;              /* no sum can be this: 512 * 128 * 32767 < 2^31 */
    rsp_load_data(a, sizeof a, 0xf00); N1_COUNT(k_blk[K_W8] += n); N1_BLK(n); rsp_start(); t_w8 += TICKS_READ() - t0;
}
static void n1_w8_get(float *y, int i, float m) {
    volatile int32_t *u = (volatile int32_t *)UncachedAddr(&w8r.d[i][127]); uint32_t t0 = TICKS_READ();
    while (*u == INT32_MIN) if ((*SP_STATUS & SP_STATUS_HALTED) || TICKS_READ() - t0 > 23437500u) { if (*u == INT32_MIN) { n1_err = "w8 timeout"; return; } }
    t_idle += TICKS_READ() - t0; t0 = TICKS_READ(); const int32_t *d = w8r.d[i]; const float *s = w8s[i]; for (int r = 0; r < 128; r += 8, d += 8, s += 8, y += 8) { float v[8]; for (int j = 0; j < 8; j++) v[j] = (float)d[j] * s[j] * m; N1_OWN(y); for (int j = 0; j < 8; j++) y[j] = v[j]; } t_w8 += TICKS_READ() - t0;
}
static const n1_lane *attn_run(int mode, const void *cache, const int16_t *operand, uint32_t bytes, int blocks) {
    static n1_lane out[128] A16; rsp_use(UC_ATTN); args[0] = mode; args[1] = PhysicalAddr(cache); args[2] = PhysicalAddr(operand); args[3] = PhysicalAddr(out); args[4] = blocks;
    data_cache_hit_writeback(operand, bytes); data_cache_hit_writeback(args, 32); data_cache_hit_invalidate(out, sizeof out); rsp_load_data(args, 24, 0xf00); rsp_start(); n1_idle(); return out;
}
static const n1_lane *n1_rsp_dots(const n1_kv *kv, const int16_t *c4, int n) { return attn_run(0, kv->k, c4, 1024, (n + 7) >> 3); }
static const n1_lane *n1_rsp_sums(const n1_kv *kv, const int16_t *w, int n) { return attn_run(1, kv->v, w, 2048, (n + 15) >> 4); }
static uint8_t *pb;                            /* uncached: us 2048, lut 2304, scratch 4096 (832 used) */
/* One area of RAM holds everything that is read from the cart in every token: slots of one expert each, and over them the dense matrices.
 * The first slots are divided among the layers: slots from[L] to from[L+1] keep experts of layer L from one pass to the next; the rest serve reads just ahead of their use.
 * In the last pass the parts of layers 0, 1, ... become free one after another, and the coda and the head move in while the experts still compute.
 *   place 0..4: q/k/v, o, gate, up, down of stem 0 and of the coda; 5: the head. Over the head: the Engram matrix, then gate, up, down of stem 1, whose q/k/v and o go to places 0 and 1.
 * Dense matrices are numbered in the order of use, 18 per token: stem 0, Engram, stem 1, coda, two halves of the head. */
#ifndef N1_RESERVE
#define N1_RESERVE 0x29000                     /* left for everything allocated after the setup */
#endif
#ifndef GUESS
#define GUESS 8, 24, 16                       /* how many of the earlier experts to read ahead for passes 1, 2 and 3, best first */
#endif
#ifndef EARLY
#define EARLY 4                               /* pairs */
#endif
#ifndef HOLDS
#define HOLDS 5, 10, 11, 12, 10
#endif
enum { D_G = 297232, D_H = 264208 + 132112 + 3 * D_G, D_END = D_H + 1056784 };
static uint8_t *area; static int from[6];
static struct { uint32_t cart; uint8_t *p; int item; } den[32]; static int den_put, den_x, den_next = -1;   /* queued, asked for; number of the next token's first one when queued */
/* the experts of a visit in the order they are used: item is the queue number that brings each one, rank its place in the routing order. After them the queue holds guesses for the next visit, then dense matrices */
static struct { int site, t0, first, guesses, last, item[32]; uint8_t slot[32], rank[32], gslot[NSLOT], gid[NSLOT]; int gitem[NSLOT]; int16_t ids[15][32]; } ex = { .site = -1, .last = -1 };
static struct { uint32_t cart; int item, slot, tick; } ad = { .slot = -1 }, ad_now = { .slot = -1 };     /* the adapters of the next visit and of this one, in expert slots */
static void ad_put(void) { ld_put(ad.cart, slot[ad.slot].p, 1, 0, 33024, slot[ad.slot].need, ad.tick); ad.item = ld.put; }
static void den_load(uint32_t cart, int at, int n, uint32_t step, int need) {      /* n pieces from the image to area + at, after the experts there */
    int t = 0, size = n * step; for (int i = at / SLOT; i < nslot && i * SLOT < at + size; i++) if (slot[i].tick > t) t = slot[i].tick;
    if (t == HELD) { n1_err = "dense place"; t = 0; }
    ld_put(cart, area + at, n, step, step, need, t); den[den_put++ % 32] = (__typeof__(den[0])){ cart, area + at, ld.put };
}
static int den_layer(int d, int k, int at, int need) { static const uint8_t b[5] = { 0, 3, 4, 5, 6 }, n[5] = { 8, 4, 9, 9, 9 }; den_load(N1_DENSE[7 * d + b[k]][0].cart, at, n[k], 33024, need); return at + n[k] * 33024 + 16; }
/* the next token's dense matrices up to the coda; c: number of the coda's first one */
static void den_stems(int c) {
    int a = 0; for (int k = 0; k < 5; k++) a = den_layer(0, k, a, c + k + 1);
    den_load(N1_NGRAM[0][0].cart, D_H, 2, 66048, c + 7);
    a = den_layer(1, 0, 0, c + 8); den_layer(1, 1, a, c + 9); a = D_H + 132112; for (int k = 2; k < 5; k++) a = den_layer(1, k, a, c + 7);
    /* the first experts of the next token: after the last matrix over their slot */
    for (int i = 0; i < nslot; i++) { int o = i * SLOT; slot[i].need = o < 264208 + 132112 ? c + 15 : o + SLOT <= D_H ? c + 12 : o + SLOT <= D_H + 132112 ? c + 13 : o < D_END ? c + 18 : 0; }
}
/* a first token, or one after an error, starts with an empty queue */
static void n1_wake(void) {
    if (den_x != den_next) { ld_pause(); ld.put = ld.done = ld.freed = ld.tick = ld.blk = ld.left = den_put = den_x = 0; ex.site = -1; for (int i = 0; i < nslot; i++) { slot[i].tick = 0; slot[i].who = -1; } ad.slot = ad_now.slot = -1; den_stems(-7); ex.first = ld.put; ex.guesses = 0; }
    den_next = -1; ld_resume();
}
static void n1_rest(void) { ld_free(den_x); ld_pause(); }
static void n1_freed(void) { ld_free(den_x); }
static const uint8_t *n1_streamed(const t64_blk *b) {  /* next dense matrix; the RSP may still be reading the one before it */
    if (ad_now.slot >= 0 && ad_now.cart == b->cart) { ld_wait(ad_now.item, &t_pi); return slot[ad_now.slot].p; }
    int i = den_x; if (i >= den_put || den[i % 32].cart != b->cart) { n1_err = "load order"; return area; }
    den_x = i + 1; ld_free(i - 1); ld_resume(); ld_wait(den[i % 32].item, &t_pi); return den[i % 32].p;
}
/* called once per core visit when its experts are known. Queues the missing ones, then guesses for the next visit: in passes 2 and 3 the experts of that layer one pass
 * earlier, in pass 1 those of the same visit one token earlier. Guesses not yet begun are dropped here. Experts already in RAM are used first.
 * In the last pass the coda and the head follow, each as soon as its place has no more users than this visit; after the last visit also the stems of the next token */
static void n1_prefetch(int L, const int16_t *ids, int site) {
    uint8_t rank[256], idle[NSLOT]; int n = 0, f = 0, nf = 0, u = 0, lo = site < 10 ? 0 : from[5], a = from[L], b = from[L + 1], c = site < 10; memset(rank, 255, sizeof rank); for (int e = 0; e < 32; e++) rank[ids[e]] = e;
    if (ex.site != site) { for (int i = 0; i < nslot; i++) { slot[i].tick = 0; slot[i].who = -1; } ex.guesses = 0; ex.first = ld.put; }
    /* take back what has not begun; dense matrices among it are queued again below */
    disable_interrupts(); int cut = ld.done + (ld.busy || ld.left || ld.blk); if (cut < ex.first) cut = ex.first; if (ld.put > cut) ld.put = cut; enable_interrupts();
    if (site) while (den_put > den_x && den[(den_put - 1) % 32].item > ld.put) den_put--;
    int t0 = ex.t0 = ld.tick; uint32_t got = 0;
    if (site > 4) { uint32_t w = (site < 10 ? N1_AD2 : N1_AD3)[L][0].cart; if (ad.slot < 0 || ad.cart != w) { n1_err = "adapter order"; return; } if (ad.item > ld.put) ad_put(); slot[ad.slot].tick = t0 + 1; ad_now = ad; ad.slot = -1; }      /* its products end before the first pair */
    void use(int i, int item, int r, int hold) { ex.slot[n] = i; ex.item[n] = item; ex.rank[n] = r; got |= 1u << r; if (hold) { slot[i].tick = HELD; slot[i].who = L << 8 | ids[r]; } else { slot[i].tick = t0 + n / 2 + 1; slot[i].who = -1; } n++; }
    /* memory for the next read: what is idle now, then what this visit gives back, in order */
    int next(int lo) { while (f < nf) { int i = idle[f++]; if (i >= lo) return i; } for (; u < n; u++) if (ex.slot[u] >= lo && slot[ex.slot[u]].tick != HELD) return ex.slot[u++]; return -1; }
    for (int k = 0; k < ex.guesses; k++) { int i = ex.gslot[k], r = rank[ex.gid[k]]; slot[i].who = -1; if (ex.gitem[k] < cut && r < 32 && !(got >> r & 1)) use(i, ex.gitem[k] + 1, r, site < 10 && i >= a && i < b); else slot[i].tick = 0; }
    for (int i = a; i < b; i++) if (slot[i].who >= 0) { int r = slot[i].who >> 8 == L ? rank[slot[i].who & 255] : 255; if (r < 32 && got >> r & 1) continue; if (r < 32) use(i, 0, r, site < 10); else { slot[i].tick = 0; slot[i].who = -1; } }
    int h = a; for (int i = lo; i < nslot; i++) if (slot[i].tick <= t0 && !(site < 10 && i >= a && i < b)) idle[nf++] = i;
    for (int e = 0; e < 32; e++) if (!(got >> e & 1)) {
        while (site < 10 && h < b && slot[h].tick > t0) h++;
        int own = site < 10 && h < b, i = own ? h++ : next(lo); if (i < 0 || slot[i].tick > t0 + n / 2) { n1_err = "expert slots"; return; }
        ld_put(N1_EXPERT[L][ids[e]], slot[i].p, 1, 0, XBYTES, slot[i].need, slot[i].tick); use(i, ld.put, e, own); }
    memcpy(ex.ids[site], ids, 64); ex.site = site + 1; ex.guesses = 0; ex.first = ld.put;
    if (site == 14) { ex.last = site; ex.site = 0; }
    if (site >= 4 && site < 14) { int i; do i = next(site < 9 ? 0 : from[5]); while (i >= 0 && slot[i].tick == HELD); if (i < 0) { n1_err = "adapter slot"; return; } ad.cart = (site < 9 ? N1_AD2 : N1_AD3)[(L + 1) % 5][0].cart; ad.slot = i; ad.tick = slot[i].tick; ad_put(); slot[i].tick = HELD; }
    /* the coda and the head go between the guesses that can start now and those that wait for memory, so that the bus does not rest */
    int M = (site + 1) % 5, g = 0; const int16_t *q = ex.ids[site == 14 ? 0 : site >= 4 ? site - 4 : site + 1];
    static const uint8_t most[3] = { GUESS }; const int top = most[site == 14 ? 0 : (site + 1) / 5];
    void guess(int i, int e) { ex.gitem[g] = ld.put; ex.gslot[g] = i; ex.gid[g++] = q[e]; ld_put(N1_EXPERT[M][q[e]], slot[i].p, 1, 0, XBYTES, slot[i].need, slot[i].tick); slot[i].tick = HELD; slot[i].who = -1; }
    void dense(void) { static const int at[8] = { 0, 264208, 264208 + 132112, 264208 + 132112 + D_G, 264208 + 132112 + 2 * D_G, D_H, D_H + 8 * 66048, D_END };
        if (c) return; c = 1; for (int k = den_put - den_x; k < 7; k++) { if (site < 14 && at[k + 1] > SLOT * from[L + 1]) break; if (k < 5) den_layer(2, k, at[k], 0); else den_load(N1_HEAD[0][8 * (k - 5)].cart, at[k], 8, 66048, 0); } }
    if (site < 14 && (site >= 4 || ex.last == 14)) {
        memset(rank, 0, sizeof rank); for (int i = from[M]; i < from[M + 1]; i++) if (slot[i].who >= 0 && slot[i].who >> 8 == M) rank[slot[i].who & 255] = 1;
        lo = site < 9 ? 0 : from[5]; h = from[M]; for (int e = 0, i; e < top; e++) if (!rank[q[e]]) {
            if (site < 9) while (h < from[M + 1] && slot[h].tick > t0) h++;
            if (site < 9 && h < from[M + 1]) i = h++; else { do i = next(lo); while (i >= 0 && slot[i].tick == HELD); if (i < 0) break; } if (slot[i].tick > t0 + EARLY) dense(); guess(i, e); }
        ex.guesses = g; }
    dense();
    if (site == 14) { den_next = den_x + 7; den_stems(den_x); ex.first = ld.put;
        for (int k = 0, e = 0, w = den_x; k < 4; k++) for (int i = 0, v = w + (k < 1 ? 12 : k < 2 ? 13 : k < 3 ? 0 : 15); i < nslot && e < top; i++) if (slot[i].tick != HELD && slot[i].need == (k == 2 ? 0 : v)) guess(i, e++);      /* the slots that are free first */
        ex.guesses = g; }
    ld_resume();
}
/* two experts per launch, see gen_pair.py. The sums are integers, 8 rows of low halves then 8 of high halves, and stay in RAM between launches */
static struct { const int16_t *mq; int e; } pj; static n1_lane pout[64] A16;
static struct { uint32_t x1, x2, seeds, us, lut, out, down[6], up[2], pad[2]; int16_t k[16]; } pcmd A16;
_Static_assert(sizeof pcmd == 96, "pair command");
static void pairs_next(void) {
    static const uint16_t at[6] = { 0xc20, 0xca0, 0xda0, 0xe20, 0xd20, 0xea0 }; static const uint8_t stripe[6] = { 0, 1, 0, 1, 2, 2 };
    int e = pj.e, a = ex.item[e], b = ex.item[e + 1]; ld_wait(a > b ? a : b, &t_load); if (n1_err) return;
    uint32_t p[2] = { PhysicalAddr(slot[ex.slot[e]].p), PhysicalAddr(slot[ex.slot[e + 1]].p) };
    for (int i = 0; i < 6; i++) pcmd.down[i] = (p[i == 2 || i == 3 || i == 5] + 8 * N1_TILE * stripe[i]) | (uint32_t)at[i] << 20;
    for (int i = 0; i < 2; i++) { pcmd.up[i] = p[i] + 24 * N1_TILE; pcmd.k[14 + i] = pj.mq[ex.rank[e + i]]; }
    data_cache_hit_writeback(&pcmd, sizeof pcmd); rsp_load_data(&pcmd, sizeof pcmd, 0xfa0); rsp_start(); pj.e = e + 2;
}
/* inputs of the experts: x1 for the gate rows, x2 for the content rows, each with the sums of its 8 groups */
static int16_t xseed[16][4] A16;
static void n1_rsp_x1(const int16_t *x1, const int *sum) { for (int g = 0; g < 8; g++) w4_seed(xseed[g], sum[g]); data_cache_hit_writeback(x1, 1024); }
static int16_t *n1_rsp_x2(void) { return opnd[2].x[0]; }
/* the shared up projection of x2 first; then the pair kernel over the experts as they arrive */
static void n1_rsp_pairs_go(const uint8_t *up, const int16_t *x1, const int *sum, const int16_t *mq, int gs, int cs) {
    n1_opnd *o = opnd + 2; if (cs < 2) { n1_err = "content shift"; return; }
    for (int g = 0; g < 8; g++) { w4_seed(o->seed[g], sum[g]); memcpy(xseed[8 + g], o->seed[g], 8); }
    data_cache_hit_writeback(o, sizeof *o); w4_run(o, up, res[1], 1, 0, 8); res_on = 1;
    data_cache_hit_writeback(xseed, sizeof xseed); memset(pout, 0, sizeof pout); data_cache_hit_writeback_invalidate(pout, sizeof pout);
    uint32_t kg = gs > 32 ? 0 : 1u << (32 - gs), kc = cs > 32 ? 0 : 1u << (32 - cs); const int16_t k[14] = { 0x780, 1, -1, 4096, 0x4000, 0x400, 127, -128, kg, kg >> 16, kc, kc >> 16, 8191, -8191 }; memcpy(pcmd.k, k, sizeof k);
    pcmd.x1 = PhysicalAddr(x1); pcmd.x2 = PhysicalAddr(o->x); pcmd.seeds = PhysicalAddr(xseed); pcmd.us = PhysicalAddr(res[1]); pcmd.lut = PhysicalAddr(pb + 2304); pcmd.out = PhysicalAddr(pout);
    rsp_use(UC_PAIR); pj.mq = mq; pj.e = 0; pairs_next();
}
static const uint32_t *n1_rsp_pairs_get(void) {
    for (;;) { uint32_t t = TICKS_READ(); rsp_finish("pair timeout"); t_pair += TICKS_READ() - t; if (n1_err) break; ld.tick = ex.t0 + pj.e / 2; ld_kick(); if (pj.e == 32) break; pairs_next(); if (n1_err) break; }
    return (const uint32_t *)pout;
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
    N1_EV(EV_SD, r & 65535); uint32_t t = TICKS_READ(), s = r / 8; if (s != sec_no) { sec_no = ~0u; pi_disarm(); cfg_dirty = 1; if (disk_read(0, sec, sd_db + (LBA_t)(sd_map[s / sd_csize] - 2) * sd_csize + s % sd_csize, 1) != RES_OK) n1_err = "SD read"; else sec_no = s; }
    memcpy(d, sec + 64 * (r & 7), 64); t_sd += TICKS_READ() - t; N1_EV(EV_SD_END, 0); }
#endif

/* Core weights are used three times a token: keep them in RAM. Each block is checked against a second read at standard timing. */
static struct { uint32_t cart; uint8_t *p; } kept[26]; static int nkept; static uint32_t kept_bytes;
static const uint8_t *n1_find(uint32_t cart) { for (int i = 0; i < nkept; i++) if (kept[i].cart == cart) return kept[i].p; return 0; }
static uint32_t hold_sum; static int hold_dry;
static int n1_hold(const t64_blk *b, int one) {
    uint32_t n = 0; for (const t64_blk *q = b; q->bytes; q++) { n += q->bytes; if (one) break; } if (hold_dry) { hold_sum += n + 96; return 1; }
    if (nkept == 26 || heap_free() < (int)n + 0x20000) return 0;
    uint8_t *p = memalign(16, n + 48); if (!p) return 0; p += 16; uint32_t o = 0;
    for (; o < n; o += b->bytes, b++) { int t = 0; for (; t < 3; t++) { n1_read(p + o, b->cart, b->bytes); slow_read = 1; n1_read(n1_buf, b->cart, b->bytes); slow_read = 0; if (!memcmp(p + o, n1_buf, b->bytes)) break; }
        if (t == 3) { n1_err = "weights read differently twice"; free(p - 16); return 0; } if (!o) kept[nkept].cart = b->cart; }
    if (one) { w8_prep(p); data_cache_writeback_invalidate_all(); }   /* single blocks are the 8-bit layers */
    kept[nkept++].p = p; kept_bytes += n; return 1;
}
static void n1_hold_all(void) {
    n1_hold(N1_REFINE[0], 0);
    for (int L = 0; L < 5 && !n1_err; L++) { n1_hold(N1_QKV[L], 0); n1_hold(N1_O[L], 0); n1_hold(N1_SHARED[L], 0); for (const t64_blk *b = N1_ROUTE[L]; b->bytes; b++) n1_hold(b, 1); }
}
static n1_state *n1_st;
/* boot_pi must be read before anything else changes the PI timing: call first in main */
static void n1_boot(void) { for (int i = 0; i < 4; i++) boot_pi[i] = REG(0x14 + 4 * i); }
static const char *n1_setup(void) {
    static const char *volatile id = N1_IMAGE; (void)id;   /* mkrom.py looks for it in the program */
    static char e[40]; int r = sd_open(N1_TABLE); if (r) { snprintf(e, sizeof e, "SD table, stage %d", r); return e; }
    n1_res = memalign(16, N1_RESIDENT_BYTES + 32); pb = malloc_uncached(0x2000); n1_st = memalign(16, sizeof *n1_st);
    if (!n1_res || !pb || !n1_st) return "out of memory (needs the Expansion Pak)";
    data_cache_hit_writeback_invalidate(n1_st, sizeof *n1_st);   /* the caches in it are written uncached */
    n1_res += 16;                              /* n1_read uses the 8 bytes before a buffer */
    /* the area takes what the kept blocks and 128 KiB leave; during setup it serves the second reads */
    hold_dry = 1; n1_hold_all(); hold_dry = 0; uint8_t *q = 0; int room = heap_free() - N1_RESERVE - (int)hold_sum;
    for (nslot = room > 0 ? room / SLOT : 0; nslot >= 1 + D_END / SLOT && (nslot > NSLOT || !(q = memalign(16, nslot * SLOT + 16))); nslot--) {}
    if (!q) return "out of memory for experts";
    n1_buf = area = q + 16; for (int i = 0; i < nslot; i++) slot[i].p = area + i * SLOT;
    uint32_t rn = (N1_RESIDENT_BYTES + 15) & ~15u; int tr = 0;
    for (; tr < 3; tr++) { n1_read(n1_res, RES_OFF, rn); slow_read = 1; n1_read(n1_buf, RES_OFF, rn); slow_read = 0; if (!memcmp(n1_res, n1_buf, rn)) break; }
    if (tr == 3) return "tables read differently twice";
    memcpy(pb + 2304, n1_res + RES_SILU_LUT, 512); n1_hold_all();
    if (nkept != 26) return n1_err ? n1_err : "out of memory for the core";
    data_cache_hit_writeback_invalidate(area - 16, nslot * SLOT + 16);
    static const uint8_t holds[5] = { HOLDS }; for (int L = 0; L < 5; L++) from[L + 1] = from[L] + holds[L];
    if (from[5] > nslot - 12) return "too few slots";
    register_PI_handler(ld_irq); set_PI_interrupt(1); return n1_err;
}
