/* N1 on the N64: cart, SD and RSP back ends for n1.h. The includer defines N1_TRACE / N1_SITE first and may provide its own main loop.
 * Call n1_setup() once after debug, rsp_init and display setup; pi_disarm() before any USB logging. */
#include <libdragon.h>
#include <malloc.h>
#include <stdio.h>
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
DEFINE_RSP_UCODE(rsp_l1w4r); DEFINE_RSP_UCODE(rsp_w8); DEFINE_RSP_UCODE(rsp_pair); DEFINE_RSP_UCODE(rsp_attn);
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
/* ---- background reads, driven by the PI interrupt while the CPU and RSP compute. One queue in the order of use: per token stem 0, Engram matrix, stem 1,
 * 15 x 32 experts, coda. The last core visit queues the coda and the next token's stems, so they load behind the last experts, the coda and the head.
 * An item starts once its memory is free: need counts dense matrices released by their readers, tick counts finished expert pairs. Same PWD0 rules as n1_read. */
#ifndef KEEP
#define KEEP 2                                 /* experts per layer that stay in RAM for its next pass */
#endif
enum { XBYTES = 41280, NQ = 128, NSLOT = 36, HELD = 1 << 30 };
static struct { uint8_t *p; int tick, who; } slot[NSLOT]; static int nslot; static uint32_t t_load;     /* free after pair number tick; who: layer * 256 + expert while held for the next pass */
typedef struct { uint32_t at, ram, step, size; int n, need, tick; } ld_item;      /* n pieces of size bytes, step bytes apart in the image, joined in RAM */
static struct { ld_item q[NQ]; uint32_t cart, ram, left, last, save[2]; int put, blk, pre; volatile int freed, tick, done, busy, hold; } ld;
static void pi_go(uint32_t ram, uint32_t cart, uint32_t n) { REG(0x00) = ram; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = n - 1; }
static void ld_step(void) {                    /* PI idle, interrupts off: start the next burst or stop */
    if (ld.hold || (!ld.left && (ld.done == ld.put || ld.q[ld.done % NQ].need > ld.freed || ld.q[ld.done % NQ].tick > ld.tick))) { ld.busy = 0; pi_boot(); return; }
    if (!ld.left) { const ld_item *t = &ld.q[ld.done % NQ]; ld.cart = 0x10000000u + n1_cart(t->at + ld.blk * t->step); ld.ram = t->ram + ld.blk * t->size; ld.left = t->size; }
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
    N1_COUNT(k_cart += k); N1_EV(EV_BURST, k >> 3); ld.ram += k; ld.cart += k; ld.left -= k; ld.last = k;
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
static void ld_put(uint32_t at, const void *ram, int n, uint32_t step, uint32_t size, int need, int tick) { if (ld.put - ld.freed >= NQ) { n1_err = "load queue"; return; } ld.q[ld.put % NQ] = (ld_item){ at, PhysicalAddr(ram), step, size, n, need, tick }; MEMORY_BARRIER(); ld.put++; }   /* the PI interrupt may run here: the entry first, then the count */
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
    rsp_ucode_t *u = want == UC_GEMV ? &rsp_l1w4r : want == UC_PAIR ? &rsp_pair : want == UC_W8 ? &rsp_w8 : &rsp_attn; rsp_load_code(u->code, (uint8_t *)u->code_end - (uint8_t *)u->code, 0); if ((uint8_t *)u->data_end > (uint8_t *)u->data) rsp_load_data(u->data, (uint8_t *)u->data_end - (uint8_t *)u->data, 0);
}
/* W4 products, see n1.h. Up to 8 groups of 64 inputs fit one launch, which covers every row block; the kernel publishes finished row blocks at 0xf10. */
typedef struct { struct { uint32_t pair[32]; uint16_t rem[32]; } g[8]; struct { int16_t hi, lo; } bias[8]; } A16 n1_opnd;
_Static_assert(sizeof(n1_opnd) == 1568, "operand");
static n1_opnd opnd[5]; static struct { float f; int k; } opi[5]; static uint16_t res[4][64 * 36] A16; static float resf[4]; static int res_on = -1;   /* the result being written */
#ifndef N1_SERIAL
static uint32_t args[16] A16;
#endif
#define W4_DONE (*(volatile uint32_t *)0xA4000F10u)
static void w4_pack(n1_opnd *o, const float *x, float inv, int k) {
    for (int g = 0; g < k; g++) { int sum = 0; uint32_t *pr = o->g[g].pair; uint16_t *rm = o->g[g].rem;
        for (int j = 0; j < 32; j++, x += 2) { int l = n1_ri(x[0] * inv), r = n1_ri(x[1] * inv); if (!(j & 7)) { N1_OWN(pr + j); __asm__ volatile("cache 0xd,0(%0)" :: "r"(rm + j) : "memory"); } pr[j] = (uint32_t)l << 16 | (uint16_t)((r >> 4) - l); rm[j] = (uint16_t)(r << 12); sum += l + r; }
        o->bias[g].hi = (-sum) >> 4; o->bias[g].lo = (-sum) & 15; }
    data_cache_hit_writeback(o, k * sizeof o->g[0]); data_cache_hit_writeback(o->bias, sizeof o->bias);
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
static void n1_w8_go(const t64_blk *b, const int16_t *x) {
    static uint32_t a[20] A16; uint32_t t0 = TICKS_READ(); int n = 0; rsp_use(UC_W8);
    for (; b->bytes && n < 16; b++, n++) { const uint8_t *p = n1_find(b->cart); if (!p) { n1_err = "8-bit block not in memory"; return; } a[3 + n] = PhysicalAddr(p); w8s[n] = (const float *)(p + 65536); }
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
/* dense matrices have fixed places: q/k/v, o, gate in n1_buf; up in the expert slots; down over q/k/v and o; the Engram matrix over gate */
/* the experts of a visit in the order they are used: item is the queue number that brings each one, rank its place in the routing order. After them the queue holds guesses for the next visit */
static struct { int site, t0, first, last, item[32]; uint8_t slot[32], rank[32], gslot[NSLOT], gid[NSLOT]; int16_t ids[15][32]; } ex = { .site = -1, .last = -1 };
static int ld_x, ld_stems = -1;                /* the next item to use, or the first expert of this visit; first item of the next token's stems when queued */
static uint8_t *dplace[5];
static int busy_until(const uint8_t *p, int n) { int t = 0; for (int i = 0; i < nslot; i++) if (slot[i].p < p + n && p < slot[i].p + XBYTES && slot[i].tick > t) t = slot[i].tick; return t; }
static int ld_dense(int d, int qo, int g, int u) {      /* arguments: when the places of q/k/v and o, gate, up are free. Returns the first item */
    static const uint8_t b[5] = { 0, 3, 4, 5, 6 }, n[5] = { 8, 4, 9, 9, 9 }; int f = ld.put; const int need[5] = { qo, qo, g, u, f + 2 };
    for (int i = 0; i < 5; i++) ld_put(N1_DENSE[7 * d + b[i]][0].cart, dplace[i], n[i], 33024, 33024, need[i], d == 2 ? busy_until(dplace[i], n[i] * 33024) : 0);
    return f;
}
static void ld_stem(int c) {                   /* both stems and the Engram matrix between them; c: first item of the dense layer before */
    int a = ld_dense(0, c + 5, c + 3, c + 4), e = ld.put; ld_put(N1_NGRAM[0][0].cart, dplace[2], 2, 66048, 66048, a + 3, 0); ld_dense(1, a + 5, e + 1, a + 4);
}
/* a first token, or one after an error, starts with an empty queue */
static void n1_wake(void) { if (ld_x != ld_stems) { ld_pause(); ld.put = ld.done = ld.freed = ld.tick = ld.blk = ld.left = ld_x = 0; ex.site = -1; ld_stem(-5); } ld_stems = -1; ld_resume(); }
static void n1_rest(void) { ld_pause(); }
static void n1_freed(void) { ld_free(ld_x); }
static const uint8_t *n1_streamed(const t64_blk *b) {  /* next queued matrix; the RSP may still be reading the one before it */
    int i = ld_x; if (i >= ld.put || ld.q[i % NQ].at != b->cart) { n1_err = "load order"; return n1_buf; }
    ld_x = i + 1; ld_free(i - 1); ld_resume(); ld_wait(i + 1, &t_pi); return (const uint8_t *)(0x80000000u + ld.q[i % NQ].ram);
}
/* 21 to 25 of a layer's 32 experts come back in its next pass, nearly always the highest ranked. So the two highest stay in RAM, and while the
 * bus would be idle the next visit's experts are read by guess: its layer's choice one pass earlier, or in pass 0 the token before */
static void n1_prefetch(int L, const int16_t *ids, int site) {
    uint8_t rank[256], idle[NSLOT]; int n = 0, f = 0, nf = 0, u = 0, keep = site < 10 && nslot >= 30 ? KEEP : 0; memset(rank, 255, sizeof rank); for (int e = 0; e < 32; e++) rank[ids[e]] = e;
    if (ex.site != site) { for (int i = 0; i < nslot; i++) { slot[i].tick = 0; slot[i].who = -1; } ex.first = ld.put; }
    disable_interrupts(); int cut = ld.done + (ld.busy || ld.left || ld.blk), end = ld.put; if (cut < ex.first) cut = ex.first; if (end > cut) ld.put = cut; enable_interrupts();   /* drop the guesses not yet begun */
    int t0 = ex.t0 = ld.tick; uint32_t got = 0;
    void use(int i, int item, int r) { ex.slot[n] = i; ex.item[n] = item; ex.rank[n] = r; got |= 1u << r; if (r < keep) { slot[i].tick = HELD; slot[i].who = L << 8 | ids[r]; } else { slot[i].tick = t0 + n / 2 + 1; slot[i].who = -1; } n++; }
    /* memory for the next read: what is idle now, then what this visit gives back, in order */
    int next(void) { if (f < nf) return idle[f++]; while (u < n && slot[ex.slot[u]].tick == HELD) u++; return u < n ? ex.slot[u++] : -1; }
    for (int k = ex.first; k < end; k++) { int i = ex.gslot[k - ex.first], r = rank[ex.gid[k - ex.first]]; if (k < ld.put && r < 32) use(i, k + 1, r); else slot[i].tick = 0; }
    for (int i = 0; i < nslot; i++) { int w = slot[i].who; if (slot[i].tick == HELD && w >= 0 && w >> 8 == L && !(rank[w & 255] < 32 && got >> rank[w & 255] & 1)) { if (rank[w & 255] < 32) use(i, 0, rank[w & 255]); else { slot[i].tick = 0; slot[i].who = -1; } }
        if (slot[i].tick <= t0) { slot[i].tick = 0; idle[nf++] = i; } }
    for (int e = 0; e < 32; e++) if (!(got >> e & 1)) { int i = next(); if (i < 0 || slot[i].tick > t0 + n / 2) { n1_err = "expert slots"; return; }
        ld_put(N1_EXPERT[L][ids[e]], slot[i].p, 1, 0, XBYTES, 0, slot[i].tick); use(i, ld.put, e); }
    memcpy(ex.ids[site], ids, 64); ex.first = ld.put; ex.site = site + 1;
    if (site == 14) { ex.last = site; int c = ld_dense(2, 0, 0, 0); ld_stems = c + 5; ld_stem(c); }
    else if (site >= 4 || ex.last == 14) { int M = (site + 1) % 5, g = 0; const int16_t *q = ex.ids[site >= 4 ? site - 4 : site + 1];
        memset(rank, 0, sizeof rank); for (int i = 0; i < nslot; i++) if (slot[i].who >= 0 && slot[i].who >> 8 == M) rank[slot[i].who & 255] = 1;
        for (int e = 0, i; e < 32; e++) if (!rank[q[e]]) { if ((i = next()) < 0) break; ex.gslot[g] = i; ex.gid[g++] = q[e]; ld_put(N1_EXPERT[M][q[e]], slot[i].p, 1, 0, XBYTES, 0, slot[i].tick); slot[i].tick = HELD; } }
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
/* the shared up projection of x2 first; then the pair kernel over the experts as they arrive */
static void n1_rsp_pairs_go(const uint8_t *up, const int16_t *x1, const int16_t *x2, const int16_t *mq, int gs, int cs) {
    static int16_t seed[16][4] A16; n1_opnd *o = opnd + 2; const int16_t *x = x2; if (cs < 2) { n1_err = "content shift"; return; }
    for (int g = 0; g < 8; g++) { int sum = 0; for (int j = 0; j < 32; j++, x += 2) { int l = x[0], r = x[1]; o->g[g].pair[j] = (uint32_t)l << 16 | (uint16_t)((r >> 4) - l); o->g[g].rem[j] = (uint16_t)(r << 12); sum += l + r; } o->bias[g].hi = (-sum) >> 4; o->bias[g].lo = (-sum) & 15; }
    data_cache_hit_writeback(o, sizeof *o); w4_run(o, up, res[1], 1, 0, 8); res_on = 1; data_cache_hit_writeback(x1, 1024); data_cache_hit_writeback(x2, 1024);
    for (int g = 0; g < 16; g++) { int a = 0; const int16_t *v = (g < 8 ? x1 : x2 - 512) + 64 * g; for (int j = 0; j < 64; j++) a -= v[j]; seed[g][0] = a >> 4; seed[g][1] = a & 15; a *= 17; seed[g][2] = a >> 16; seed[g][3] = a; }
    data_cache_hit_writeback(seed, sizeof seed); memset(pout, 0, sizeof pout); data_cache_hit_writeback_invalidate(pout, sizeof pout);
    uint32_t kg = gs > 32 ? 0 : 1u << (32 - gs), kc = cs > 32 ? 0 : 1u << (32 - cs); const int16_t k[14] = { 0x780, 1, -1, 4096, 0x4000, 0x400, 127, -128, kg, kg >> 16, kc, kc >> 16, 8191, -8191 }; memcpy(pcmd.k, k, sizeof k);
    pcmd.x1 = PhysicalAddr(x1); pcmd.x2 = PhysicalAddr(x2); pcmd.seeds = PhysicalAddr(seed); pcmd.us = PhysicalAddr(res[1]); pcmd.lut = PhysicalAddr(pb + 2304); pcmd.out = PhysicalAddr(pout);
    rsp_use(UC_PAIR); pj.mq = mq; pj.e = 0; pairs_next();
}
static const uint32_t *n1_rsp_pairs_get(void) {
    for (;;) { uint32_t t = TICKS_READ(); rsp_finish("pair timeout"); t_pair += TICKS_READ() - t; if (n1_err) break; ld.tick = ex.t0 + pj.e / 2; ld_kick(); if (pj.e == 32) { ld_x = ex.first; ld_free(ld_x); break; } pairs_next(); if (n1_err) break; }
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

/* Core weights are used three times a token: keep them in RAM, then as much of the head and adapters as fits. Each block is checked against a second read at standard timing. */
static struct { uint32_t cart; uint8_t *p; } kept[52]; static int nkept; static uint32_t kept_bytes;
static const uint8_t *n1_find(uint32_t cart) { for (int i = 0; i < nkept; i++) if (kept[i].cart == cart) return kept[i].p; return 0; }
static int n1_hold(const t64_blk *b, int one) {
    uint32_t n = 0; for (const t64_blk *q = b; q->bytes; q++) { n += q->bytes; if (one) break; }
    if (nkept == 52 || heap_free() < (int)n + 0x20000) return 0;
    uint8_t *p = memalign(16, n + 48); if (!p) return 0; p += 16; uint32_t o = 0;
    for (; o < n; o += b->bytes, b++) { int t = 0; for (; t < 3; t++) { n1_read(p + o, b->cart, b->bytes); slow_read = 1; n1_read(n1_buf, b->cart, b->bytes); slow_read = 0; if (!memcmp(p + o, n1_buf, b->bytes)) break; }
        if (t == 3) { n1_err = "weights read differently twice"; free(p - 16); return 0; } if (!o) kept[nkept].cart = b->cart; }
    if (one) { w8_prep(p); data_cache_writeback_invalidate_all(); }   /* single blocks are the 8-bit layers */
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
    enum { SLOT = XBYTES + 32 }; uint8_t *q = 0; for (nslot = (heap_free() - 0x20000) / SLOT; nslot > 20 || (nslot >= 8 && !(q = memalign(16, nslot * SLOT + 16))); nslot--) {}
    if (!q) return "out of memory for experts";
    data_cache_hit_writeback_invalidate(q, nslot * SLOT);
    /* the core visits do not use n1_buf when every block of theirs is kept: 16 more slots, first in line so that the coda can load early */
    int nb = nkept == 52 ? 16 : 0; _Static_assert(16 * SLOT <= 700016, "slots in n1_buf");
    for (int i = 0; i < nslot; i++) slot[nb + i].p = q + 16 + i * SLOT; for (int i = 0; i < nb; i++) slot[i].p = n1_buf + i * SLOT; nslot += nb;
    dplace[0] = dplace[4] = n1_buf; dplace[1] = n1_buf + 264208; dplace[2] = dplace[1] + 132112; dplace[3] = q + 16;
    _Static_assert(264208 + 132112 + 297216 + 32 <= 700032 && 297216 <= 8 * SLOT - 32, "dense places"); data_cache_hit_writeback_invalidate(n1_buf, 700016);
    register_PI_handler(ld_irq); set_PI_interrupt(1); return n1_err;
}
