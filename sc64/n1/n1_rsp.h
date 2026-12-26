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
#define N1_KVW(p) ((n1_kvb *)UncachedAddr(p))
#include "n1.h"
_Static_assert(N1_WIN == 128, "the memory map below (speed patch 14) assumes 128 positions");
static void pi_disarm(void);
static int heap_free(void) { heap_stats_t s; sys_get_heap_stats(&s); return s.total - s.used; }
#define RES_OFF ((N1_CART_END + 15u) & ~15u)
#define IN_OFF ((RES_OFF + N1_RESIDENT_BYTES + 15u) & ~15u)
#define A16 __attribute__((aligned(16)))
static uint32_t t_pi, t_sd, t_gemv, t_pair, t_w8;
/* what the CPU waits for, for the lanes of n1_viz.h: 1 the RSP, 2 the cartridge or the SD card */
#if N1_VIZ == 3 || defined N1_VIEWS
static volatile int n1_waits;
#define N1_WAITS(k) (n1_waits = (k))
#else
#define N1_WAITS(k) ((void)0)
#endif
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
#ifdef N1_EMU                                  /* ares charges long pages too much; 512-byte pages give about 49.6 MB/s, the console 49.4 */
#define PI_FAST() do { pi_idle(); REG(0x14) = 0; REG(0x18) = 0; REG(0x1C) = 7; REG(0x20) = 0; } while (0)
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
#if defined(N1_SDL) && !defined(N1_EMU)     /* gateware image C: the cart reads the records itself while the PI streams (sdlist.h, used in sdf.h) */
#include "sdlist.h"
#define SL_AT 0x03FD8000u                    /* cart SDRAM: the 32 KiB the card read slots land in, just under the save area; mkrom.py keeps the ROM below this */
static int sl_have;
#else
#define sl_have 0
#endif
/* also stops the background reads until the model needs them again */
#if defined(N1_SDF) && N1_SDF
static void sf_end(void);
#else
#define sf_end() ((void)0)
#endif
static void pi_disarm(void) { ld_pause(); sf_end(); if (armed) { disable_interrupts(); pi_arm(0); enable_interrupts(); } }
static void pi_dma(uint32_t ram, uint32_t cart, uint32_t n) { pi_idle(); REG(0x00) = ram; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = n - 1; pi_idle(); REG(0x10) = 2; }
static void pi_ready(void) {                   /* PWD0 window open; PI idle, interrupts off */
    if (cfg_dirty) { uint32_t v = 1; pi_boot(); for (int k = 0; k < 3 && v; k++) { sc64_cmd('C', 1, 0, 0); if (sc64_cmd('c', 1, 0, &v)) v = 1; } if (v) n1_err = "cfg 1 stuck"; cfg_dirty = v != 0; }
    if (!armed || TICKS_READ() - arm_t > 46875u * 300) pi_arm(sl_have ? 14 : 2);   /* 14: clean first words, which ROM reads need while the cart writes SDRAM */
}
/* ---- background reads, driven by the PI interrupt while the CPU and RSP compute. One queue, started in order; an item starts once its memory is free:
 * need counts dense matrices released by their readers, tick counts finished expert pairs. Same PWD0 rules as n1_read. */
enum { XBYTES = 41280, SLOT = XBYTES + 32, NQ = 128, NSLOT = 96, HELD = 1 << 30 };
static struct { uint8_t *p; int tick, need, who; } slot[NSLOT]; static int nslot; static uint32_t t_load;     /* free after pair number tick and after need dense matrices are released; who: layer * 256 + expert while held for the next pass */
typedef struct { uint32_t at, ram, step, size; int n, need, tick; } ld_item;      /* n pieces of size bytes, step bytes apart in the image, joined in RAM */
static struct { ld_item q[NQ]; uint32_t cart, ram, left, last, save[2]; int put, blk, pre; volatile int freed, tick, done, busy, hold; } ld;
static void pi_go(uint32_t ram, uint32_t cart, uint32_t n) { REG(0x00) = ram; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = n - 1; }
static uint32_t ld_n, t_rest, rest_t;          /* bytes read in the background, time without such a read */
#if defined(N1_SDF) && N1_SDF
#include "sdf.h"
#else
#define sf_step() ((void)0)
#define sf_burst(k) (k)
#endif
static void ld_step(void) {                    /* PI idle, interrupts off: start the next burst or stop */
    sf_step();
    if (ld.hold || (!ld.left && (ld.done == ld.put || ld.q[ld.done % NQ].need > ld.freed || ld.q[ld.done % NQ].tick > ld.tick))) { if (ld.busy) rest_t = TICKS_READ(); ld.busy = 0; pi_boot(); return; }
    if (!ld.left) { const ld_item *t = &ld.q[ld.done % NQ]; ld.cart = 0x10000000u + n1_cart(t->at + ld.blk * t->step); ld.ram = t->ram + ld.blk * t->size; ld.left = t->size; }
    if (!ld.busy) t_rest += TICKS_READ() - rest_t;
    ld.busy = 1;
#ifdef SLOWPI
    pi_profile(0x40, 4);
#else
    pi_ready(); PI_FAST();
#endif
    uint32_t k = 0x20000u - (ld.cart & 0x1FFFF); if (k > ld.left) k = ld.left; k = sf_burst(k); ld.pre = 0;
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
static void ld_wait(int n, uint32_t *t) { if (ld.done >= n) return; N1_EV(EV_WAIT, n); N1_WAITS(2); uint32_t a = TICKS_READ(); ld_resume(); while (ld.done < n) if (TICKS_READ() - a > 23437500u) { n1_err = "cart load timeout"; return; } N1_WAITS(0); *t += TICKS_READ() - a; N1_EV(EV_WAIT_END, n); }
static int slow_read;                          /* 1: standard timing for this read */
static void n1_read(void *d, uint32_t o, uint32_t n) {
    uint32_t t = TICKS_READ(), ram = PhysicalAddr(d), cart = 0x10000000u + n1_cart(o); 
    N1_COUNT(k_cart += n); N1_EV(EV_READ, n >> 3);
    /* one cache op per 16 bytes costs ~90 ns: nothing to flush for uncached buffers, and past the 8 KiB cache size flushing all of it is cheaper */
    if (((uint32_t)d >> 29) != 5) { if (n >= 8192) data_cache_writeback_invalidate_all(); else data_cache_hit_writeback_invalidate((uint8_t *)d - 16, n + 16); } int hold = ld.hold; N1_WAITS(2); ld_pause(); disable_interrupts();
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
    sf_step(); pi_boot(); enable_interrupts(); N1_WAITS(0); N1_EV(EV_READ_END, 0); if (!hold) ld_resume(); t_pi += TICKS_READ() - t;
}

/* ---- RSP */
enum { UC_NONE, UC_GEMV, UC_PAIR, UC_W8, UC_ATTN }; static int uc;
/* several programs publish progress in DMEM, so wait there; every start waits for the program before it */
static void rsp_finish(const char *who) { uint32_t t = TICKS_READ(); while (!(*SP_STATUS & SP_STATUS_HALTED)) if (TICKS_READ() - t > 23437500u) { n1_err = who; *SP_STATUS = SP_WSTATUS_SET_HALT; uc = UC_NONE; break; } }
static uint32_t t_idle;                        /* CPU time spent waiting for the RSP */
static void n1_idle(void) { if (*SP_STATUS & SP_STATUS_HALTED) return; uint32_t t = TICKS_READ(); N1_WAITS(1); rsp_finish("RSP timeout"); N1_WAITS(0); t_idle += TICKS_READ() - t; }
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
static n1_opnd opnd[5]; static struct { float f; int k; } opi[5]; 
#define res ((uint16_t (*)[4096])(n1_m + 0x1800))      /* 64 * 36 used of each, see n1_m */
 static float resf[4]; static int res_on = -1;   /* the result being written */
#ifndef N1_SERIAL
static uint32_t args[16] A16;
#endif
#define W4_DONE (*(volatile uint32_t *)0xA4000F10u)
static void w4_pack(n1_opnd *o, const float *x, float inv, int k) {
    for (int g = 0; g < k; g++) { int sum = 0; int16_t *q = o->x[g];
        for (int j = 0; j < 64; j += 8, x += 8, q += 8) { uint32_t u[8]; n1_round4(u, x, inv); n1_round4(u + 4, x + 4, inv); N1_OWN1(q); N1_8(q[j] = u[j]; sum += u[j];); }
        w4_seed(o->seed[g], sum - 64 * 0x4B400000u); }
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
static void w4_wait(int b) { uint32_t t = TICKS_READ(); N1_WAITS(1); while ((int)W4_DONE <= b) { if (TICKS_READ() - t > 23437500u) { n1_err = "gemv timeout"; return; } for (int i = 0; i < 8; i++) __asm__ volatile("nop"); } N1_WAITS(0); t_idle += TICKS_READ() - t; }
static const n1_ua *n1_w4_at(int r, int i) { if (!(i & 31) && res_on == r && uc == UC_GEMV && (int)W4_DONE <= i / 32) w4_wait(i / 32); return (const n1_ua *)(res[r] + 2 * (i & ~7)); }
static void n1_w4_get(float *y, int r, int from, int n) { float f = resf[r]; for (int i = 0; i < n; i += 8, y += 8) { float v[8]; n1_lane8(v, n1_w4_at(r, from + i), f); N1_OWN(y); N1_8(y[j] = v[j];); } }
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
    static uint32_t a[24] A16; uint32_t t0 = TICKS_READ(); int n = 0; const uint8_t *big = b->cart == N1_HEAD[0][0].cart ? n1_streamed(b) : 0, *big2 = big ? n1_streamed(b + 10) - 10 * 66048 : 0; rsp_use(UC_W8);
    for (; b->bytes && n < 16; b++, n++) { const uint8_t *p = big ? (n < 10 ? big : big2) + 66048 * n : n1_find(b->cart); if (!p) { n1_err = "8-bit block not in memory"; return; } if (big) data_cache_hit_invalidate((void *)(p + 65536), 512); a[3 + n] = PhysicalAddr(p); w8s[n] = (const float *)(p + 65536); }
    a[0] = PhysicalAddr(x); a[1] = PhysicalAddr(w8r.d); a[2] = n; a[3 + n] = a[3]; a[20] = 16; data_cache_hit_writeback(x, 1024); data_cache_hit_writeback(a, sizeof a); data_cache_hit_invalidate(w8r.d, 512 * n);
    for (int k = 0; k < n; k++) *(volatile int32_t *)UncachedAddr(&w8r.d[k][127]) = INT32_MIN;              /* no sum can be this: 512 * 128 * 32767 < 2^31 */
    rsp_load_data(a, sizeof a, 0xf00); N1_COUNT(k_blk[K_W8] += n); N1_BLK(n); rsp_start(); t_w8 += TICKS_READ() - t0;
}
#ifdef RES_ATTENTION_GATE_W8
/* one row group of rsp_w8: the attention gate's 8 rows of 512 weights (resident, in the kernel's lane order) times x */
static void n1_head_gate_run(const uint8_t *w, const int16_t *x, int32_t *out) {
    static uint32_t a[24] A16; static int32_t d[128] A16; rsp_use(UC_W8); rsp_wait(); uint32_t t0 = TICKS_READ();
    a[0] = PhysicalAddr(x); a[1] = PhysicalAddr(d); a[2] = 1; a[3] = a[4] = PhysicalAddr(w); a[20] = 1;
    data_cache_hit_writeback(w, 4096); data_cache_hit_writeback(x, 1024); data_cache_hit_writeback(a, sizeof a); data_cache_hit_invalidate(d, sizeof d);
    volatile int32_t *u = (volatile int32_t *)UncachedAddr(d); u[7] = INT32_MIN;              /* rows 0-7 arrive in order; no sum can be this */
    rsp_load_data(a, sizeof a, 0xf00); rsp_start();
    while (u[7] == INT32_MIN) if ((*SP_STATUS & SP_STATUS_HALTED) || TICKS_READ() - t0 > 23437500u) { if (u[7] == INT32_MIN) { n1_err = "gate timeout"; break; } }
    for (int r = 0; r < 8; r++) out[r] = u[r]; t_w8 += TICKS_READ() - t0;
}
#endif
static void n1_w8_get(float *y, int i, float m) {
    volatile int32_t *u = (volatile int32_t *)UncachedAddr(&w8r.d[i][127]); uint32_t t0 = TICKS_READ(); N1_WAITS(1);
    while (*u == INT32_MIN) if ((*SP_STATUS & SP_STATUS_HALTED) || TICKS_READ() - t0 > 23437500u) { if (*u == INT32_MIN) { n1_err = "w8 timeout"; return; } }
    N1_WAITS(0); t_idle += TICKS_READ() - t0; t0 = TICKS_READ(); const int32_t *d = w8r.d[i]; const float *s = w8s[i]; for (int r = 0; r < 128; r += 8, d += 8, s += 8, y += 8) { float v[8]; N1_8(v[j] = (float)d[j];); N1_8(v[j] = v[j] * s[j] * m;); N1_OWN(y); N1_8(y[j] = v[j];); } t_w8 += TICKS_READ() - t0;
}
#define dots ((n1_lane *)(n1_m + 0xb000))
#define sums ((n1_lane *)(n1_m + 0x9000))

static void attn_run(int mode, const void *cache, const int16_t *operand, uint32_t bytes, n1_lane *out, uint32_t size, int blocks, int heads) {
    data_cache_hit_writeback(operand, bytes); data_cache_hit_invalidate(out, size); rsp_use(UC_ATTN); args[0] = mode; args[1] = PhysicalAddr(cache); args[2] = PhysicalAddr(operand); args[3] = PhysicalAddr(out); args[4] = blocks; args[5] = N1_KVN * sizeof(n1_kvb); args[6] = heads;
    data_cache_hit_writeback(args, 32); rsp_load_data(args, 32, 0xf00); rsp_start();
}
static void n1_rsp_dots_go(const n1_kv *kv, const int16_t *c4, int n) { attn_run(0, kv->b->k, c4, 1024, dots, 4096, (n + 7) >> 3, 4); }
static const n1_lane *n1_rsp_dots_get(void) { n1_idle(); return dots; }
static void n1_rsp_sums_go(const n1_kv *kv, const int16_t *w, int n, int h) { attn_run(1, kv->b->v[h], w, 512, sums + 16 * h, 16 * sizeof *sums, (n + 15) >> 4, 1); }
static const n1_lane *n1_rsp_sums_get(void) { return sums; }
static uint8_t *pb;                            /* uncached: us 2048, lut 2304, scratch 4096 (832 used) */
/* One area of RAM holds everything that is read from the cart in every token: slots of one expert each, and over them the dense matrices.
 * The first slots are divided among the layers: slots from[L] to from[L+1] keep experts of layer L from one pass to the next; the rest serve reads just ahead of their use.
 * In the last pass the parts of layers 0, 1, ... become free one after another, and the coda and the head move in while the experts still compute.
 *   q/k/v and o at 0, gate, up, down behind them, then blocks 0 to 9 of the head; blocks 10 to 15 go over q/k/v and o of the coda. Stem 0 has q/k/v and o at D_T, behind the head.
 *   Over the head: the Engram matrix, then gate, up, down of stem 1, whose q/k/v and o go to 0.
 * Dense matrices are numbered in the order of use, 18 per token: stem 0, Engram, stem 1, coda, two parts of the head. */
#ifndef N1_RESERVE
#ifndef N1_RESERVE
#define N1_RESERVE 0x9000                      /* left free: nothing big is allocated after the setup. The stack has its own 64 KiB */
#endif
#endif
#ifndef LOOK
#define LOOK 20                                /* slots for reading ahead; the others hold experts: HOLDS, which add up to 48, and equal shares of the rest */
#endif
#ifndef AHEAD
#define AHEAD (N1_TOPK / 2)                    /* how many experts of the forecast to read; held experts outside them give up their slots. Half was 3.5 ms a token faster than all (emulator, 256- and 128-wide) */
#endif
#ifndef GUESS
#if N1_PASSES == 4
#define GUESS 8, 12, 8, 8
#else
#define GUESS 8, 12, 8                         /* how many of the earlier experts to read ahead for passes 1, 2 and 3 until the forecast is there, best first */
#endif
#endif
#ifndef EARLY
#define EARLY 4                               /* pairs */
#endif
#ifndef HOLDS
#if N1_PASSES == 4 && N1_ROW_W != 32          /* 64-wide rows keep their matrices in RAM: 57 slots, one less held */
#define HOLDS 5, 10, 11, 12, 7
#define HELD_SUM 45
#elif N1_PASSES == 4                           /* the longer KV cache leaves fewer slots: 46 held instead of 48 */
#define HOLDS 5, 10, 11, 12, 8
#define HELD_SUM 46
#else
#define HOLDS 5, 10, 11, 12, 10
#endif
#endif
#ifndef HELD_SUM
#define HELD_SUM 48
#endif
enum { LAST = N1_SITES - 1, KEPT_END = 5 * (N1_PASSES - 1) };      /* the last core visit; the first one of the last pass, from which experts are not held */
/* The loader starts a burst 8 bytes early and puts those 8 back when the burst ends, so whatever it loads keeps 16 bytes free in front. Without them a load at
 * D_T overwrote, for the length of the burst, the scales of pieces 1278 and 1279 at the end of the head's tenth block while they could still be read */
enum { D_G = 297232, D_H = 264208 + 132112 + 3 * D_G, D_T = D_H + 10 * 66048 + 16, D_END = D_T + 264208 + 132112 };
static n1_state *n1_st; static uint8_t *area; static int from[6], nbase; static n1_kvb *kvm;
static struct { uint32_t cart; uint8_t *p; int item; } den[32]; static int den_put, den_x, den_next = -1;   /* queued, asked for; number of the next token's first one when queued */
#if N1_TOPK > 32                               /* one bit per expert of a visit */
typedef uint64_t n1_mask;
#else
typedef uint32_t n1_mask;
#endif
/* the experts of a visit in the order they are used: item is the queue number that brings each one, rank its place in the routing order. After them the queue holds guesses for the next visit, then dense matrices */
static struct { int site, t0, first, guesses, last, item[N1_TOPK]; uint8_t slot[N1_TOPK], rank[N1_TOPK], gslot[NSLOT], gid[NSLOT]; int gitem[NSLOT], gtick[NSLOT]; int16_t ids[N1_SITES][N1_TOPK]; } ex = { .site = -1, .last = -1 };
#ifdef N1_VIZ
static int ex_cut;
#endif
static struct { uint32_t cart; int item, slot, tick; } ad = { .slot = -1 }, ad_now = { .slot = -1 };     /* the adapters of the next visit and of this one, in expert slots */
#if N1_ROW_W != 32
/* 64-wide rows: the table's K and V matrices are twice as wide (four blocks). They are read once and stay in RAM; the queue keeps their place
 * with an 8-byte read, so that the numbering of the matrices does not change */
static uint8_t wide_m[16 + 4 * 66048 + 16] A16, wide_stub[48] A16;
#define WIDE (wide_m + 16)
#if N1_SITE2
/* a second 64-wide pair does not fit beside the expert slots: it takes WIDE for its one product, then the first pair comes back. Two 264 KB cart reads a token */
static const uint8_t *n1_second(void) { n1_idle(); n1_read(WIDE, N1_NGRAM2[0][0].cart, 4 * 66048); return WIDE; }
static void n1_second_done(void) { n1_idle(); n1_read(WIDE, N1_NGRAM[0][0].cart, 4 * 66048); }
#endif
static void den_wide(int need) { ld_put(N1_NGRAM[0][0].cart, wide_stub + 16, 1, 0, 8, need, 0); den[den_put++ % 32] = (__typeof__(den[0])){ N1_NGRAM[0][0].cart, WIDE, ld.put }; }
#endif
static void ad_put(void) { ld_put(ad.cart, slot[ad.slot].p, 1, 0, 33024, slot[ad.slot].need, ad.tick); ad.item = ld.put; }
static void den_load(uint32_t cart, int at, int n, uint32_t step, int need) {      /* n pieces from the image to area + at, after the experts there */
    int t = 0, size = n * step; for (int i = at / SLOT; i < nslot && i * SLOT < at + size; i++) if (slot[i].tick > t) t = slot[i].tick;
    if (t == HELD) { n1_err = "dense place"; t = 0; }
    ld_put(cart, area + at, 1, 0, size, need, t);       /* the pieces follow each other in the image: one load, so the bus does not stop between them */
    den[den_put++ % 32] = (__typeof__(den[0])){ cart, area + at, ld.put };
}
static int den_layer(int d, int k, int at, int need) { static const uint8_t b[5] = { 0, 3, 4, 5, 6 }, n[5] = { 8, 4, 9, 9, 9 }; den_load(N1_DENSE[7 * d + b[k]][0].cart, at, n[k], 33024, need); return at + n[k] * 33024 + 16; }
/* the next token's dense matrices up to the coda; c: number of the coda's first one */
static void den_stems(int c) {
    int a = den_layer(0, 0, D_T, 0); den_layer(0, 1, a, 0); a = 264208 + 132112; for (int k = 2; k < 5; k++) a = den_layer(0, k, a, c + k + 1);
#if N1_ROW_W == 32
    den_load(N1_NGRAM[0][0].cart, D_H, 2, 66048, c + 7);
#else
    den_wide(c + 7);
#endif
    a = den_layer(1, 0, 0, c + 8); den_layer(1, 1, a, c + 9); a = D_H + 132112; for (int k = 2; k < 5; k++) a = den_layer(1, k, a, k == 2 ? c + 7 : c + 9);
    /* the first experts of the next token: after the last matrix over their slot */
    for (int i = 0; i < nslot; i++) { int o = i * SLOT; slot[i].need = o < 264208 + 132112 ? c + 15 : o + SLOT <= D_H ? c + 12 : o + SLOT <= D_H + 132112 ? c + 13 : o < D_END ? c + 18 : 0; }
}
#ifdef N1_QUIET
/* A quiet piece (n1_quiet) reads neither the rest of the coda nor the head, so the area is free for the next piece's stems as soon as the last pass lets go of it.
 * Matrix k after the last visit: 0 the coda's k and v, 1 to 5 stem 0, 6 Engram, 7 to 11 stem 1, whose gate, up and down go over what stem 0 has finished with */
enum { T1 = 132112, T2 = T1 + 264208, T3 = T2 + 132112, T4 = T3 + D_G, T5 = T4 + D_G, T6 = T5 + D_G, T7 = T6 + 132112, T8 = T7 + 264208, T9 = T8 + 132112, TAILS = 12 };
_Static_assert((int)T9 <= (int)D_END, "stems after a quiet piece");
static int tail_put(int k, int lim) {          /* 0: its place is not free yet */
    static const int at[TAILS] = { 0, T1, T2, T3, T4, T5, T6, T7, T8, 0, D_G, 2 * D_G }, end[TAILS] = { T1, T2, T3, T4, T5, T6, T7, T8, T9, D_G, 2 * D_G, 3 * D_G }; static const uint8_t over[TAILS] = { [9] = 2, [10] = 4, [11] = 5 };
    if (end[k] > lim) return 0; const int need = over[k] ? den_x + over[k] : 0;
    if (!k) den_load(N1_DENSE[15][0].cart, 0, 4, 33024, 0);
    else if (k < 6) den_layer(0, k - 1, at[k], need);
#if N1_ROW_W == 32
    else if (k == 6) den_load(N1_NGRAM[0][0].cart, at[k], 2, 66048, need);
#else
    else if (k == 6) den_wide(need);
#endif
    else den_layer(1, k - 7, at[k], need);
    return 1;
}
/* the first experts of the next token: after the last matrix over their slot */
static void tail_slots(int c) {
    static const struct { int end; uint8_t k; } last[] = { { D_G, 10 }, { 2 * D_G, 11 }, { 3 * D_G, 12 }, { T5, 5 }, { T6, 6 }, { T7, 7 }, { T8, 8 }, { T9, 9 } };
    for (int i = 0; i < nslot; i++) { int o = i * SLOT, n = 0; for (int j = 0, a = 0; j < 8; a = last[j++].end) if (o < last[j].end && o + SLOT > a && last[j].k > n) n = last[j].k; slot[i].need = n ? c + n : 0; }
}
#endif
/* The slots after the first nbase lie in the part of the key and value cache that position p does not need yet, from its end downwards. They go to the held experts */
enum { KVB = N1_WIN / 16 * N1_KVN * sizeof(n1_kvb) };
static int slots_at(int p) { int n = (KVB - 16 - (p / 16 + 1) * (KVB / (N1_WIN / 16))) / SLOT; return nbase + (n < 0 ? 0 : n > NSLOT - nbase ? NSLOT - nbase : n); }
static void slots_for(int p) {
    static const uint8_t holds[5] = { HOLDS }; int n = slots_at(p), e = n - LOOK - HELD_SUM; for (int i = nslot; i < n; i++) { slot[i].tick = slot[i].need = 0; slot[i].who = -1; } nslot = n;
    int short_ = HELD_SUM + 12 - n;               /* slots missing for the holds and the 12 that read ahead: taken off the holds */
    for (int L = 0; L < 5; L++) from[L + 1] = from[L] + holds[L] - (short_ > 0 ? (short_ + 4 - L) / 5 : 0) + (e < 0 ? 0 : (e + 4 - L) / 5);
}
/* a first token, or one after an error, starts with an empty queue */
static void n1_wake(int p) {
    if (den_x != den_next || nslot > slots_at(p)) { slots_for(p); ld_pause(); ld.put = ld.done = ld.freed = ld.tick = ld.blk = ld.left = den_put = den_x = 0; ex.site = -1; for (int i = 0; i < nslot; i++) { slot[i].tick = 0; slot[i].who = -1; } ad.slot = ad_now.slot = -1; den_stems(-7); ex.first = ld.put; ex.guesses = 0; }
    den_next = -1; ld_resume();
}
static void n1_rest(void) { ld_free(den_x); ld_pause(); }
/* after a token: lets the background reads for the next one run until pi_disarm. No other use of the PI in between */
static void n1_go_on(void) { if (!n1_err) ld_resume(); }
static void n1_freed(void) { ld_free(den_x); }
static const uint8_t *n1_streamed(const t64_blk *b) {  /* next dense matrix; the RSP may still be reading the one before it */
    if (ad_now.slot >= 0 && ad_now.cart == b->cart) { ld_wait(ad_now.item, &t_pi); return slot[ad_now.slot].p; }
    int i = den_x; if (i >= den_put || den[i % 32].cart != b->cart) { n1_err = "load order"; return area; }
    den_x = i + 1; ld_free(i - 1); ld_resume(); ld_wait(den[i % 32].item, &t_pi); return den[i % 32].p;
}
static void ld_cut(void) {      /* takes back what has not begun behind the needs of this visit */
    disable_interrupts(); int cut = ld.done + (ld.busy || ld.left || ld.blk); if (cut < ex.first) cut = ex.first; if (ld.put > cut) ld.put = cut; enable_interrupts();
    while (den_put > den_x && den[(den_put - 1) % 32].item > ld.put) den_put--;
}
/* reads ahead for the visit after site: the first top experts of q, best first. Called with the experts of an earlier pass when site begins, and again with a forecast made from its values.
 * sure: held experts that are not in q give up their slots. In the last pass the coda and the head go between the reads that can start now and those that wait for memory, so that the bus does not rest */
static void ex_plan(int site, const int16_t *q, int top, int sure) {
    uint8_t rank[256], order[NSLOT]; int L = site % 5, M = (site + 1) % 5, own = site < KEPT_END - 1, lo = own ? 0 : from[5], a = from[M], b = from[M + 1], g = 0, c = site < KEPT_END, f = 0, no = 0, now = ld.tick; n1_mask got = 0;
    memset(rank, 255, sizeof rank); for (int e = 0; e < top; e++) rank[q[e]] = e; ld_cut();
    for (int k = 0; k < ex.guesses; k++) { int i = ex.gslot[k], r = rank[ex.gid[k]];
        if (ex.gitem[k] >= ld.put) slot[i].tick = ex.gtick[k]; else if (r < N1_TOPK && !(got >> r & 1)) { got |= (n1_mask)1 << r; ex.gslot[g] = i; ex.gid[g] = ex.gid[k]; ex.gtick[g] = ex.gtick[k]; ex.gitem[g++] = ex.gitem[k]; } else slot[i].tick = 0; }
    for (int i = a; i < b; i++) if (slot[i].who >= 0 && slot[i].who >> 8 == M) { int r = rank[slot[i].who & 255]; if (r < N1_TOPK) got |= (n1_mask)1 << r; else if (sure && own) { slot[i].tick = 0; slot[i].who = -1; } }
    /* memory: free slots of the next layer's part first, then the others in the order in which they become free */
    if (own) for (int i = a; i < b; i++) if (slot[i].tick <= now) order[no++] = i;
    for (int w = 0; w <= 16; w++) for (int i = lo; i < nslot; i++) { int t = slot[i].tick - now; if ((w ? t == w : t <= 0) && !(own && !w && i >= a && i < b)) order[no++] = i; }
    void dense(void) { static const int at[7] = { 0, 264208, 264208 + 132112, 264208 + 132112 + D_G, 264208 + 132112 + 2 * D_G, D_H, D_T };
        if (c) return; c = 1;
#ifdef N1_QUIET
        if (n1_quiet) { for (int k = den_put - den_x, n = site < LAST && N1_QUIET < 2 ? 1 : TAILS; k < n && tail_put(k, site < LAST ? SLOT * from[L + 1] : 1 << 30); k++) {} return; }
#endif
        for (int k = den_put - den_x; k < 7; k++) { if (k < 6 && site < LAST && at[k + 1] > SLOT * from[L + 1]) break; if (k < 5) den_layer(2, k, at[k], 0); else if (k == 5) den_load(N1_HEAD[0][0].cart, D_H, 10, 66048, 0); else den_load(N1_HEAD[0][10].cart, 0, 6, 66048, den_x + 2); } }
    for (int e = 0; e < top && f < no; e++) if (!(got >> e & 1)) { int i = order[f++]; if (slot[i].tick > now + EARLY) dense();
        ex.gitem[g] = ld.put; ex.gslot[g] = i; ex.gtick[g] = slot[i].tick; ex.gid[g++] = q[e]; ld_put(N1_EXPERT[M][q[e]], slot[i].p, 1, 0, XBYTES, slot[i].need, slot[i].tick); slot[i].tick = HELD; slot[i].who = -1; }
    dense(); ex.guesses = g; ld_resume();
}
/* called once per core visit when its experts are known. Queues the missing ones, then guesses for the next visit: in passes 2 and 3 the experts of that layer one pass
 * earlier, in pass 1 those of the same visit one token earlier. Guesses not yet begun are dropped here. Experts already in RAM are used first.
 * After the last visit the stems of the next token follow */
static void n1_prefetch(int L, const int16_t *ids, int site) {
    uint8_t rank[256], idle[NSLOT]; int n = 0, f = 0, nf = 0, u = 0, lo = site < KEPT_END ? 0 : from[5], a = from[L], b = from[L + 1]; memset(rank, 255, sizeof rank); for (int e = 0; e < N1_TOPK; e++) rank[ids[e]] = e;
    if (ex.site != site) { for (int i = 0; i < nslot; i++) { slot[i].tick = 0; slot[i].who = -1; } ex.guesses = 0; ex.first = ld.put; }
    ld_cut(); const int cut = ld.put;
#ifdef N1_VIZ
    ex_cut = cut;                              /* what the queue brings after it was not foreseen */
#endif
    int t0 = ex.t0 = ld.tick; n1_mask got = 0;
    if (site > 4) { uint32_t w = N1_AD(site / 5, L)[0].cart; if (ad.slot < 0 || ad.cart != w) { n1_err = "adapter order"; return; } if (ad.item > ld.put) ad_put(); slot[ad.slot].tick = t0 + 1; ad_now = ad; ad.slot = -1; }      /* its products end before the first pair */
    void use(int i, int item, int r, int hold) { ex.slot[n] = i; ex.item[n] = item; ex.rank[n] = r; got |= (n1_mask)1 << r; if (hold) { slot[i].tick = HELD; slot[i].who = L << 8 | ids[r]; } else { slot[i].tick = t0 + n / 2 + 1; slot[i].who = -1; } n++; }
    /* memory for the next read: what is idle now, then what this visit gives back, in order */
    int next(int lo) { while (f < nf) { int i = idle[f++]; if (i >= lo) return i; } for (; u < n; u++) if (ex.slot[u] >= lo && slot[ex.slot[u]].tick != HELD) return ex.slot[u++]; return -1; }
    for (int k = 0; k < ex.guesses; k++) { int i = ex.gslot[k], r = rank[ex.gid[k]]; slot[i].who = -1; if (ex.gitem[k] < cut && r < N1_TOPK && !(got >> r & 1)) use(i, ex.gitem[k] + 1, r, site < KEPT_END && i >= a && i < b); else slot[i].tick = 0; }
    for (int i = a; i < b; i++) if (slot[i].who >= 0) { int r = slot[i].who >> 8 == L ? rank[slot[i].who & 255] : 255; if (r < N1_TOPK && got >> r & 1) continue; if (r < N1_TOPK) use(i, 0, r, site < KEPT_END); else { slot[i].tick = 0; slot[i].who = -1; } }
    int h = a; for (int i = lo; i < nslot; i++) if (slot[i].tick <= t0 && !(site < KEPT_END && i >= a && i < b)) idle[nf++] = i;
    for (int e = 0; e < N1_TOPK; e++) if (!(got >> e & 1)) {
        while (site < KEPT_END && h < b && slot[h].tick > t0) h++;
        int own = site < KEPT_END && h < b, i = own ? h++ : next(lo); if (i < 0 || slot[i].tick > t0 + n / 2) { n1_err = "expert slots"; return; }
        ld_put(N1_EXPERT[L][ids[e]], slot[i].p, 1, 0, XBYTES, slot[i].need, slot[i].tick); use(i, ld.put, e, own); }
    memcpy(ex.ids[site], ids, N1_TOPK * sizeof *ids); ex.site = site + 1; ex.guesses = 0; ex.first = ld.put;
    if (site == LAST) { ex.last = site; ex.site = 0; }
    if (site >= 4 && site < LAST) { int i; do i = next(site < KEPT_END - 1 ? 0 : from[5]); while (i >= 0 && slot[i].tick == HELD); if (i < 0) { n1_err = "adapter slot"; return; } ad.cart = N1_AD((site + 1) / 5, (L + 1) % 5)[0].cart; ad.slot = i; ad.tick = slot[i].tick; ad_put(); slot[i].tick = HELD; ex.first = ld.put; }
    static const uint8_t most[N1_PASSES] = { GUESS }; const int top = most[site == LAST ? 0 : (site + 1) / 5];
    ex_plan(site, ex.ids[site == LAST ? 0 : site >= 4 ? site - 4 : site + 1], site == LAST || (site < 4 && ex.last != LAST) ? 0 : top, 0);
    if (site == LAST) { const int16_t *q = ex.ids[0]; int g = 0; slots_for(n1_st->n);
#ifdef N1_QUIET
        if (n1_quiet) { den_next = den_x + 1; tail_slots(den_x); ex.first = ld.put;      /* ex_plan has queued the stems; the slots that are free first */
            for (int e = 0, k = 0; k <= TAILS; k++) for (int i = 0, v = k ? den_x + k : 0; i < nslot && e < top; i++) if (slot[i].tick != HELD && slot[i].need == v) {
                ex.gitem[g] = ld.put; ex.gslot[g] = i; ex.gtick[g] = slot[i].tick; ex.gid[g++] = q[e]; ld_put(N1_EXPERT[0][q[e++]], slot[i].p, 1, 0, XBYTES, slot[i].need, slot[i].tick); slot[i].tick = HELD; slot[i].who = -1; }
            ex.guesses = g; ld_resume(); return; }
#endif
        den_next = den_x + 7; den_stems(den_x); ex.first = ld.put;
        for (int k = 0, e = 0, w = den_x; k < 4; k++) for (int i = 0, v = w + (k < 1 ? 12 : k < 2 ? 13 : k < 3 ? 0 : 15); i < nslot && e < top; i++) if (slot[i].tick != HELD && slot[i].need == (k == 2 ? 0 : v)) {      /* the slots that are free first */
            ex.gitem[g] = ld.put; ex.gslot[g] = i; ex.gtick[g] = slot[i].tick; ex.gid[g++] = q[e]; ld_put(N1_EXPERT[0][q[e++]], slot[i].p, 1, 0, XBYTES, slot[i].need, slot[i].tick); slot[i].tick = HELD; slot[i].who = -1; }
        ex.guesses = g; ld_resume(); }
}
/* two experts per launch, see gen_pair.py. The sums are integers, 8 rows of low halves then 8 of high halves, and stay in RAM between launches */
static struct { const int16_t *mq, *ids; int L, e, run; } pj; 
#define pout ((n1_lane *)(n1_m + 0x9800))

static struct { uint32_t x1, x2, seeds, us, lut, out, down[6], up[2]; int16_t us_at[2], step, us_len; int16_t k[16]; } pcmd A16;
_Static_assert(sizeof pcmd == 96, "pair command");
#ifdef N1_RESIDUAL
/* An expert with a residual block (n1.h) runs alone, the block as the second: its gate and content tiles add into the expert's sums, from which it takes the same
 * hidden values (step -384), and its output tiles add to the output. Pairs stay on even positions, so that the loader's order holds (an odd pair could wait for a
 * slot that only its own end frees): if one of two has a block, both run alone, one without a block twice, the second time with mix 0 */
static const uint8_t *resid_p[N1_RESIDUAL];
static int pairs_resid(int e) { return n1_resid(pj.L, pj.ids[ex.rank[e]]); }
static int pairs_other(int e) { return pairs_resid(e & ~1) >= 0 || pairs_resid(e | 1) >= 0 ? e : e + 1; }   /* the second expert of the launch at e */
#else
#define pairs_other(e) ((e) + 1)
#endif
static void pairs_next(void) {
    static const uint16_t at[6] = { 0xc20, 0xca0, 0xda0, 0xe20, 0xd20, 0xea0 }; static const uint8_t stripe[6] = { 0, 1, 0, 1, 2, 2 };
    int e = pj.e, f = pairs_other(e), a = ex.item[e], b = ex.item[f]; ld_wait(a > b ? a : b, &t_load); if (n1_err) return;
    uint32_t p[2] = { PhysicalAddr(slot[ex.slot[e]].p), PhysicalAddr(slot[ex.slot[f]].p) }; const uint16_t *to = at;
#ifdef N1_RESIDUAL
    static const uint16_t into[6] = { 0xc20, 0xca0, 0xc20, 0xca0, 0xd20, 0xd20 }; const int r = f == e ? pairs_resid(e) : -1;
    if (r >= 0) { p[1] = PhysicalAddr(resid_p[r]); to = into; }
#endif
    for (int i = 0; i < 6; i++) pcmd.down[i] = (p[i == 2 || i == 3 || i == 5] + 8 * N1_TILE * stripe[i]) | (uint32_t)to[i] << 20;
    for (int i = 0; i < 2; i++) { const int k = ex.rank[i ? f : e]; pcmd.up[i] = p[i] + 24 * N1_TILE; pcmd.k[14 + i] = pj.mq[k]; pcmd.us_at[i] = 0x200 + 128 * (k % N1_PER); }   /* which shared rows: the half's */
#ifdef N1_RESIDUAL
    pcmd.step = r >= 0 ? -384 : 0; if (f == e && r < 0) pcmd.k[15] = 0;
#endif
    data_cache_hit_writeback(&pcmd, sizeof pcmd); rsp_load_data(&pcmd, sizeof pcmd, 0xfa0); rsp_start(); pj.e = f == e ? e + 1 : e + 2; pj.run = 1;
}
/* keeps the pairs going without waiting for anything; 1 when all are done */
static int pairs_ended(void) { if (!(*SP_STATUS & SP_STATUS_HALTED)) return 0; if (pj.run) { pj.run = 0; ld.tick = ex.t0 + pj.e / 2; ld_kick(); } return 1; }
static int pairs_poll(void) {
    if (!pairs_ended()) return 0; if (pj.e == N1_TOPK) return 1;
    if (ld.done >= ex.item[pj.e] && ld.done >= ex.item[pairs_other(pj.e)]) { rsp_use(UC_PAIR); pairs_next(); } return 0;
}
/* inputs of the experts: x1 for the gate rows, x2 for the content rows, each with the sums of its 8 groups */
static int16_t xseed[16][4] A16;
static void n1_rsp_x1(const int16_t *x1, const int *sum) { for (int g = 0; g < 8; g++) w4_seed(xseed[g], sum[g]); data_cache_hit_writeback(x1, 1024); }
static int16_t *n1_rsp_x2(void) { return opnd[2].x[0]; }
/* the shared up projection of x2 first; then the pair kernel over the experts as they arrive */
static void n1_rsp_pairs_go(int L, const int16_t *ids, const uint8_t *up, const int16_t *x1, const int *sum, const int16_t *mq, int gs, int cs) {
    n1_opnd *o = opnd + 2; if (cs < 2) { n1_err = "content shift"; return; }
    for (int g = 0; g < 8; g++) { w4_seed(o->seed[g], sum[g]); memcpy(xseed[8 + g], o->seed[g], 8); }
    data_cache_hit_writeback(o, sizeof *o); w4_run(o, up, res[1], N1_PER, 0, 8); res_on = 1;
    data_cache_hit_writeback(xseed, sizeof xseed); memset(pout, 0, 2048); data_cache_hit_writeback_invalidate(pout, 2048);
    uint32_t kg = gs > 32 ? 0 : 1u << (32 - gs), kc = cs > 32 ? 0 : 1u << (32 - cs); const int16_t k[14] = { 0x780, 1, -1, 4096, 0x4000, 0x400, 127, -128, kg, kg >> 16, kc, kc >> 16, 32767, -32767 }; memcpy(pcmd.k, k, sizeof k);
    pcmd.x1 = PhysicalAddr(x1); pcmd.x2 = PhysicalAddr(o->x); pcmd.seeds = PhysicalAddr(xseed); pcmd.us = PhysicalAddr(res[1]); pcmd.lut = PhysicalAddr(pb + 2304); pcmd.out = PhysicalAddr(pout); pcmd.us_len = 128 * N1_PER - 1;
    rsp_use(UC_PAIR); pj.mq = mq; pj.ids = ids; pj.L = L; pj.e = 0; pairs_next();
}
static const uint32_t *n1_rsp_pairs_get(void) {
    uint32_t t0 = TICKS_READ(), t = t0; N1_WAITS(1); while (!n1_err && !pairs_poll()) { uint32_t u = TICKS_READ(); if (*SP_STATUS & SP_STATUS_HALTED) t_load += u - t; else t_pair += u - t; t = u; if (t - t0 > 23437500u) { n1_err = "pair timeout"; *SP_STATUS = SP_WSTATUS_SET_HALT; uc = UC_NONE; } }
    N1_WAITS(0); return (const uint32_t *)pout;
}
/* While the pairs run: a forecast of the next visit's experts. Its routing layer sees x + a + b, which is what this visit leaves except for the experts' own sum; on the demo prompts 29 of 32 are right.
 * Only the order of the reads depends on it, so rounding does not matter. inv: 1 / rms of x */
static void n1_rsp_ahead(const float *x, const float *a, const float *b, float inv, int site) {
    static int16_t q[512] A16; int16_t *pick = n1_like, ids[N1_TOPK]; static float s[256] A16; if (site >= LAST || n1_err) return; const int M = (site + 1) % 5; const n1_fa *gain = (const n1_fa *)(n1_res + RES_ATTENTION_GAIN + 2048 * (site + 3)), *off = (const n1_fa *)(n1_res + RES_ROUTE_OFFSET + 4 * N1_ROUTES * (site + 1));
    inv *= 256.f; for (int i = 0; i < 512; i += 64) { for (int k = i; k < i + 64; k += 8) { float v[8]; N1_8(v[j] = x[k + j];); N1_8(v[j] += a[k + j];); N1_8(v[j] += b[k + j];); N1_8(v[j] *= inv * gain[k + j];); for (int j = 0; j < 8; j++) q[k + j] = v[j] > 32767.f ? 32767 : v[j] < -32767.f ? -32767 : (int)v[j]; } pairs_poll(); }
    uint32_t t = TICKS_READ(); N1_WAITS(1); while (!pairs_ended()) if (TICKS_READ() - t > 23437500u) { n1_err = "pair timeout"; return; }
    N1_WAITS(0); t_pair += TICKS_READ() - t; n1_w8_go(N1_ROUTE[M], q); n1_idle(); pairs_poll(); n1_w8_get(s, 0, 1.f / 256.f); if (N1_ROUTES > 128) n1_w8_get(s + 128, 1, 1.f / 256.f); pairs_poll();
    float top[N1_PICKS + 1]; int m = 0; for (int i = 0; i < N1_ROUTES; i++) { float v = n1_sigq(s[i]) + off[i]; if (!(i & 63)) pairs_poll();
        if (m == N1_PICKS && !(v > top[N1_PICKS - 1])) continue; int j = m < N1_PICKS ? m++ : N1_PICKS - 1; for (; j && v > top[j - 1]; j--) { top[j] = top[j - 1]; pick[j] = pick[j - 1]; } top[j] = v; pick[j] = i; }
    for (int e = 0; e < N1_TOPK; e++) ids[e] = N1_PER * pick[e / N1_PER] + e % N1_PER;
    pairs_poll(); ex_plan(site, ids, AHEAD, 1);
}

/* ---- Engram table: file on SD, read by sector through a cluster map (the file may be fragmented) */
#ifdef N1_EMU
static uint32_t sd_csize, sd_breaks;
#if !defined(N1_SDF) || !N1_SDF
static uint32_t emu_row;
#endif
static int n1_sd_bad;
static int sd_open(const char *path) { return 0; }
static void n1_row(uint8_t *d, uint32_t r) {
    static uint8_t b[N1_ROW_LOG + 24] A16; n1_read(b + 16, IN_OFF + 4096 + N1_ROW_LOG * emu_row++, N1_ROW_LOG); uint32_t h; memcpy(&h, b + 16, 4); if (h != r) n1_err = "row replay"; memcpy(d, b + 24, N1_ROW_BYTES);
}
#else
static int n1_sd_bad;          /* a row could not be read: zeros stood in, the caller raises the error after the token. n1_err in mid-token
                               * would end the waits for the RSP and compute on unfinished data (FPU trap, found by tensor64-fpga) */
static uint32_t sd_csize, sd_breaks, sd_db; static uint8_t sec[512] A16; static uint32_t sec_no = ~0u;
/* where the table file lies, as runs of consecutive clusters (a fresh copy is one run): first cluster of the file in the run, its cluster on the card.
 * One entry a cluster took 39,792 bytes for a 1.3 GB table */
enum { SD_RUNS = 64 };
static struct { uint32_t first, clust; } sd_run[SD_RUNS]; static int sd_nrun;
static uint32_t sd_cluster(uint32_t c) { int i = sd_nrun - 1; while (sd_run[i].first > c) i--; return sd_run[i].clust + (c - sd_run[i].first); }
static int sd_open(const char *path) {         /* 0 = ok, else the stage that failed */
    static FIL f; if (!debug_init_sdfs("sd:/", -1)) return 1;
    int r = f_open(&f, path, FA_READ); if (r != FR_OK) return 100 + r;
    if (f_size(&f) != N1_TABLE_BYTES) return 2;
    FATFS *fs = f.obj.fs; sd_csize = fs->csize; sd_db = fs->database; uint32_t bytes = 512 * sd_csize, n = (N1_TABLE_BYTES + bytes - 1) / bytes;
    for (uint32_t c = 0, last = 0; c < n; c++) { uint32_t o = (c + 1) * bytes; if (o > N1_TABLE_BYTES) o = N1_TABLE_BYTES; if (f_lseek(&f, o) != FR_OK) return 4;
        if (!c || f.clust != last + 1) { if (sd_nrun == SD_RUNS) return 3; sd_run[sd_nrun].first = c; sd_run[sd_nrun++].clust = f.clust; } last = f.clust; }
    sd_breaks = sd_nrun - 1;
    return 0;
}
static void n1_row(uint8_t *d, uint32_t r) {
    N1_EV(EV_SD, r & 65535); uint32_t t = TICKS_READ(), s = r / N1_ROWS_PER_SECTOR; if (s != sec_no) { sec_no = ~0u; pi_disarm(); cfg_dirty = 1; LBA_t at = sd_db + (LBA_t)(sd_cluster(s / sd_csize) - 2) * sd_csize + s % sd_csize;
        if (disk_read(0, sec, at, 1) != RES_OK && disk_read(0, sec, at, 1) != RES_OK) { n1_sd_bad = 1; memset(d, 0, N1_ROW_BYTES); return; } sec_no = s; }
    memcpy(d, sec + N1_ROW_BYTES * (r % N1_ROWS_PER_SECTOR), N1_ROW_BYTES); t_sd += TICKS_READ() - t; N1_EV(EV_SD_END, 0); }
#endif

#ifdef N1_SDF
static uint32_t sd_tok;                        /* tokens counted for the SD line of the self-tests */
#if N1_SDF
#ifndef N1_EMU
static uint32_t n1_lba(uint32_t r) { uint32_t s = r / N1_ROWS_PER_SECTOR; return sd_db + (sd_cluster(s / sd_csize) - 2) * sd_csize + s % sd_csize; }
#endif
/* start of a token, before its first cart read. The stock SD driver leaves ROM writes enabled (USB logging puts back what it found), so that setting is cleared and checked here every token */
static void n1_ask(const uint32_t *row, int n) {
    uint32_t t = TICKS_READ(); sd_tok++; int hold = ld.hold; ld_pause(); sf_drain(); disable_interrupts(); pi_boot();
    if (n && !(sf.state == SF_HUNG && sf_r(0x1FFF0000u) >> 31)) { sf.state = SF_IDLE; cfg_dirty = 1; pi_ready(); pi_boot(); for (int j = 0; j < n; j++) { sf.row[j] = row[j]; sf.lba[j] = n1_lba(row[j]); } sf.n = n; sf.j = sf.sub = 0; sf.lists++; sf.t = sf.t0 = t; sf.state = SF_RUN; sl_start(); sf_step(); }
    enable_interrupts(); if (!hold) ld_resume(); sf.t_ask += TICKS_READ() - t; t_sd += TICKS_READ() - t;
}
/* the rows, SF_ROW bytes apart in the order asked, or 0: read them with n1_row() */
static const uint8_t *n1_asked(int n) {
    if (!n) return 0; uint32_t t = TICKS_READ(); N1_WAITS(2); int ok = sf_wait(); N1_WAITS(0); t_sd += TICKS_READ() - t;
#ifdef N1_EMU
    if (ok) emu_row += n;
#endif
    return ok ? sf_out : 0;
}
static int n1_stuck(void) { if (sf.state != SF_HUNG) return 0; n1_sd_bad = 1; return 1; }   /* zeros stand in: the step failed, even if the command ends later */
#else
static void n1_ask(const uint32_t *row, int n) { sd_tok++; }
static const uint8_t *n1_asked(int n) { return 0; }
static int n1_stuck(void) { return 0; }
#endif
#endif

/* Core weights are used three times a token: keep them in RAM. Each block is checked against a second read at standard timing. */
#ifdef N1_RESIDUAL
#define N1_NRESID N1_RESIDUAL
#else
#define N1_NRESID 0
#endif
static struct { uint32_t cart; uint8_t *p; } kept[27 + N1_NRESID]; static int nkept; static uint32_t kept_bytes;
static const uint8_t *n1_find(uint32_t cart) { for (int i = 0; i < nkept; i++) if (kept[i].cart == cart) return kept[i].p; return 0; }
static uint32_t hold_sum; static int hold_dry;
static uint8_t *hold_next;   /* the kept blocks lie behind the experts, in the same allocation (n1_setup) */
static int n1_hold(const t64_blk *b, int one) {
    uint32_t n = 0; for (const t64_blk *q = b; q->bytes; q++) { n += q->bytes; if (one) break; } uint32_t room = (n + 63) & ~15u; if (hold_dry) { hold_sum += room; return 1; }   /* 16 bytes free in front, 32 or more behind */
    if (nkept == 27 + N1_NRESID) return 0;
    uint8_t *p = hold_next + 16; hold_next += room; uint32_t o = 0;
    for (; o < n; o += b->bytes, b++) { int t = 0; for (; t < 3; t++) { n1_read(p + o, b->cart, b->bytes); slow_read = 1; n1_read(n1_buf, b->cart, b->bytes); slow_read = 0; if (!memcmp(p + o, n1_buf, b->bytes)) break; }
        if (t == 3) { n1_err = "weights read differently twice"; return 0; } if (!o) kept[nkept].cart = b->cart; }
    if (one) { w8_prep(p); data_cache_writeback_invalidate_all(); }   /* single blocks are the 8-bit layers */
    kept[nkept++].p = p; kept_bytes += n; return 1;
}
static void n1_hold_all(void) {
    n1_hold(N1_REFINE[0], 0);
#if N1_SITE2 && N1_ROW_W == 32
    n1_hold(N1_NGRAM2[0], 0);                  /* the second read's matrices: n1_load() finds them here */
#endif
    for (int L = 0; L < 5 && !n1_err; L++) { n1_hold(N1_QKV[L], 0); n1_hold(N1_O[L], 0); n1_hold(N1_SHARED[L], 0); for (const t64_blk *b = N1_ROUTE[L]; b->bytes; b++) n1_hold(b, 1); }
#ifdef N1_RESIDUAL
    for (int i = 0; i < N1_RESIDUAL && !n1_err; i++) { const t64_blk b[2] = { { N1_RESID[i].cart, XBYTES }, { 0, 0 } }; n1_hold(b, 0); resid_p[i] = n1_find(b->cart); }   /* 41 KB each, in RAM: one expert slot fewer */
#endif
}
/* boot_pi must be read before anything else changes the PI timing: call first in main */
static void n1_boot(void) { for (int i = 0; i < 4; i++) boot_pi[i] = REG(0x14 + 4 * i); }
static const char *n1_setup(void) {
    static const char *volatile id = N1_IMAGE; (void)id;   /* mkrom.py looks for it in the program */
    static char e[40]; int r = sd_open(N1_TABLE); if (r) { snprintf(e, sizeof e, "SD table, stage %d", r); return e; }
    n1_res = memalign(16, N1_RESIDENT_BYTES + 32); pb = malloc_uncached(0x2000); n1_st = memalign(16, sizeof *n1_st); kvm = memalign(16, KVB);
    if (!n1_res || !pb || !n1_st || !kvm) return "out of memory (needs the Expansion Pak)";
    data_cache_hit_writeback_invalidate(kvm, KVB); n1_kv_init(n1_st->kv, N1_KVN, kvm); n1_st->n = 0;   /* written uncached */
    n1_res += 16;                              /* n1_read uses the 8 bytes before a buffer */
    /* the area takes what the kept blocks and 128 KiB leave; during setup it serves the second reads */
    hold_dry = 1; n1_hold_all(); hold_dry = 0; uint8_t *q = 0; int room = heap_free() - N1_RESERVE - (int)hold_sum;
    /* one allocation for the experts and the kept blocks. Block by block the console refused one with twice its size free: newlib asks sbrk for the whole
     * request, not for what its top chunk is short of, so free memory split between the two serves neither */
    for (nslot = room > 0 ? room / SLOT : 0; nslot >= 1 + D_END / SLOT && (nslot > NSLOT || !(q = memalign(16, nslot * SLOT + 16 + hold_sum))); nslot--) {}
    if (!q) return "out of memory for experts";
    n1_buf = area = q + 16; hold_next = area + nslot * SLOT; for (int i = 0; i < NSLOT; i++) slot[i].p = i < nslot ? area + i * SLOT : (uint8_t *)kvm + KVB - (i - nslot + 1) * SLOT;
    uint32_t rn = (N1_RESIDENT_BYTES + 15) & ~15u; int tr = 0;
    for (; tr < 3; tr++) { n1_read(n1_res, RES_OFF, rn); slow_read = 1; n1_read(n1_buf, RES_OFF, rn); slow_read = 0; if (!memcmp(n1_res, n1_buf, rn)) break; }
    if (tr == 3) return "tables read differently twice";
    if (n1_res[RES_SILU_LUT + 256] || n1_res[RES_SILU_LUT + 257] != 72) return "image has the older gate table";
    memcpy(pb + 2304, n1_res + RES_SILU_LUT, 512); n1_hold_all();
#if N1_ROW_W != 32
    for (tr = 0; tr < 3; tr++) { n1_read(WIDE, N1_NGRAM[0][0].cart, 4 * 66048); slow_read = 1; n1_read(n1_buf, N1_NGRAM[0][0].cart, 4 * 66048); slow_read = 0; if (!memcmp(WIDE, n1_buf, 4 * 66048)) break; }
    if (tr == 3) return "tables read differently twice";
#endif
    if (nkept != 16 + 5 * ((N1_ROUTES + 127) / 128) + (N1_SITE2 && N1_ROW_W == 32) + N1_NRESID) return n1_err ? n1_err : "out of memory for the core";
    data_cache_hit_writeback_invalidate(area - 16, nslot * SLOT + 16);
    nbase = nslot; slots_for(N1_WIN); if (from[5] > nslot - 12) return "too few slots";
#if defined(N1_SDF) && N1_SDF
    if (!(sf_out = malloc_uncached_aligned(16, 8 * SF_ROW))) return "out of memory for the rows";
#ifdef N1_EMU
    if (!(sf_tmp = malloc_uncached_aligned(16, N1_ROW_LOG))) return "out of memory for the rows";
#endif
#if defined(N1_SDL) && !defined(N1_EMU)
    disable_interrupts(); sl_have = sl_open(SL_AT); pi_boot(); enable_interrupts(); debugf("SDL,list=%d\n", sl_have);
#endif
#endif
    register_PI_handler(ld_irq); set_PI_interrupt(1); return n1_err;
}
