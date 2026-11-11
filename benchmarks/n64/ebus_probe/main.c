/*
 * A-P1: MI EBUS test-mode (RDRAM 9th bit) functional probe.
 *
 * Every EBUS window is a register-only assembly routine (ebus_win.S).  This file never touches RDRAM through
 * a cached address while EBUS is on: it sets up the parameter block and the test buffer with EBUS off, warms the
 * routine in the I-cache with two dry calls (same instruction path, EBUS command bits not written, different
 * scratch address), then makes the real call with interrupts disabled.  One PRE line before and one WIN line
 * after every window, so a hang shows where.  No display / rspq / audio init; VI is blanked once, RSP halted.
 */
#include <libdragon.h>

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "cases_gen.h"
#include "../common/t64_status.h"

#ifndef T64_EBUS_BUILD_ID
#define T64_EBUS_BUILD_ID "unbuilt"
#endif
#define ROM_ID "t64_ebus_ap1_probe_v1"
#define AUX_REBOOT_ALT UINT32_C(0x54365242)
#define COUNT_HZ 46875000u

#define KSEG1(phys) ((uintptr_t)(0xA0000000u | (uint32_t)(phys)))
#define KSEG0(phys) ((uintptr_t)(0x80000000u | (uint32_t)(phys)))
#define V32(a) (*(volatile uint32_t *)(uintptr_t)(a))
#define V64(a) (*(volatile uint64_t *)(uintptr_t)(a))

#define SP_STATUS_REG V32(0xA4040010u)
#define MI_MODE_REG V32(0xA4300000u)
#define MI_VERSION_REG V32(0xA4300004u)
#define AI_CONTROL_REG V32(0xA4500008u)
#define AI_STATUS_REG V32(0xA450000Cu)
#define VI_CONTROL_REG V32(0xA4400000u)
#define VI_V_CURRENT_REG V32(0xA4400010u)
#define PI_STATUS_REG V32(0xA4600010u)

extern void ebus_toggle(volatile uint64_t *);
extern void ebus_rd_w(volatile uint64_t *);
extern void ebus_rd_h(volatile uint64_t *);
extern void ebus_rd_b(volatile uint64_t *);
extern void ebus_rd_d(volatile uint64_t *);
extern void ebus_wr_w(volatile uint64_t *);
extern void ebus_wr_h(volatile uint64_t *);
extern void ebus_wr_b(volatile uint64_t *);
extern void ebus_wr_d(volatile uint64_t *);
extern void ebus_time_lw(volatile uint64_t *);
extern void ebus_time_ld(volatile uint64_t *);
extern void ebus_time_sw(volatile uint64_t *);

typedef void (*win_fn)(volatile uint64_t *);
static const win_fn g_fn[] = {
    ebus_toggle, ebus_rd_w, ebus_rd_h, ebus_rd_b, ebus_rd_d, ebus_wr_w, ebus_wr_h, ebus_wr_b, ebus_wr_d,
    ebus_time_lw, ebus_time_ld, ebus_time_sw,
};

/* parameter/result block (see ebus_win.S); own cache lines, only ever accessed through KSEG1 */
static uint64_t g_blk_storage[16] __attribute__((aligned(128)));
#define BLK ((volatile uint64_t *)KSEG1((uintptr_t)g_blk_storage & 0x1FFFFFFFu))
#define BUF(off) (KSEG1(EBUS_BUF_PHYS) + (off))

static uint32_t g_crc_table[256];
static uint32_t g_out_crc;
static uint32_t g_mi_low7;
static unsigned g_invalid;

static void crc_init(void)
{
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (unsigned b = 0; b < 8; ++b)
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(c & 1u));
        g_crc_table[i] = c;
    }
}

static uint32_t crc_update(uint32_t crc, const uint8_t *p, size_t n)
{
    crc = ~crc;
    for (size_t i = 0; i < n; ++i)
        crc = (crc >> 8) ^ g_crc_table[(crc ^ p[i]) & 0xFFu];
    return ~crc;
}

static void emit_line(const char *line, bool in_crc)
{
    debugf("%s", line);
    fflush(stderr);
    if (in_crc)
        g_out_crc = crc_update(g_out_crc, (const uint8_t *)line, strlen(line));
}

static void __attribute__((noreturn)) wait_for_host_reboot(void)
{
    debugf("T64EBUS,AUX_IDLE,ready=%u,waiting_for_host_reboot=1\n", sc64aux_ready() ? 1u : 0u);
    fflush(stderr);
    for (;;) {
        uint32_t m = sc64aux_poll();
        if (m == AUX_REBOOT_ALT || m == SC64_AUX_REBOOT) {
            wait_ms(200);
            sc64aux_reboot();
        }
        wait_ms(5);
    }
}

static void __attribute__((noreturn)) fail_and_idle(const char *why)
{
    debugf("T64EBUS,ERROR,%s\n", why);
    debugf("T64EBUS,END,status=failed,windows=0,crc32=%08" PRIx32 "\n", g_out_crc);
    debugf("T64EBUS,DONE,status=failed\n");
    fflush(stderr);
    wait_for_host_reboot();
}

/* normal (EBUS off) uncached accesses to the test buffer */
static void normal_store(unsigned kind, uint32_t off, uint64_t v)
{
    uintptr_t a = BUF(off);
    if (kind == EPRE_SW) V32(a) = (uint32_t)v;
    else if (kind == EPRE_SD) V64(a) = v;
    else if (kind == EPRE_SB) *(volatile uint8_t *)a = (uint8_t)v;
}

static uint64_t dword_at(uint32_t off)
{
    return V64(BUF(off & ~7u));
}

/* Windows are made from here: the code between the last dry call and the real call is only this function body. */
static void __attribute__((noinline)) run_window(win_fn fn, uint64_t addr, uint64_t wval, uint64_t iters,
                                                  uint64_t dry_addr)
{
    volatile uint64_t *b = BLK;
    disable_interrupts();
    for (unsigned i = 0; i < 2; ++i) {   /* dry: EBUS command bits not written, scratch address, 2 timing iterations */
        b[0] = dry_addr; b[1] = g_mi_low7; b[2] = g_mi_low7; b[3] = wval; b[4] = 2;
        fn(b);
    }
    b[0] = addr; b[1] = 0x400u | g_mi_low7; b[2] = 0x200u | g_mi_low7; b[3] = wval; b[4] = iters;
    fn(b);
    enable_interrupts();
}

static void force_ebus_off(void)
{
    volatile uint64_t *b = BLK;
    disable_interrupts();
    b[0] = BUF(EBUS_DRY_OFF); b[1] = 0x200u | g_mi_low7; b[2] = 0x200u | g_mi_low7; b[3] = 0; b[4] = 2;
    ebus_toggle(b);
    enable_interrupts();
}

static void do_window(unsigned seq)
{
    const ebus_win_t *w = &g_win[seq];
    char line[420];
    uintptr_t addr = BUF(w->off);
    bool timing = w->op >= EOP_T_LW;
    if (w->width && (w->off & (w->width - 1u))) fail_and_idle("unaligned_window_offset");
    if (w->off >= EBUS_DRY_OFF || w->pre_off >= EBUS_DRY_OFF) fail_and_idle("offset_outside_slots");
    if (w->pre_kind != EPRE_NONE) normal_store(w->pre_kind, w->pre_off, w->pre_val);
    uint64_t pre = dword_at(w->off);
    if (MI_MODE_REG & 0x100u) fail_and_idle("ebus_on_before_window");

    snprintf(line, sizeof(line), "T64EBUS,PRE,seq=%u,case=%s,sub=%s,rep=%u\n", seq, w->cs, w->sub, (unsigned)w->rep);
    emit_line(line, true);

    uintptr_t dry = timing ? KSEG1(EBUS_BUF_PHYS) : BUF(EBUS_DRY_OFF | (w->off & 7u));
    run_window(g_fn[w->op], (uint64_t)(int64_t)(int32_t)addr, w->wval, timing ? EBUS_TIMING_ITERS : 0,
               (uint64_t)(int64_t)(int32_t)dry);

    volatile uint64_t *b = BLK;
    uint32_t mi_set = (uint32_t)b[5], mi_clr = (uint32_t)b[6];
    uint64_t r = b[7];
    uint32_t ticks = (uint32_t)b[8];
    uint64_t acc = b[9];
    if (mi_clr & 0x100u) {      /* EBUS still on: try once more to clear it, then stop */
        force_ebus_off();
        if (MI_MODE_REG & 0x100u) fail_and_idle("ebus_stuck_on");
    }
    if (!(mi_set & 0x100u)) ++g_invalid;
    uint64_t post = dword_at(w->off);
    snprintf(line, sizeof(line),
             "T64EBUS,WIN,seq=%u,case=%s,sub=%s,rep=%u,op=%u,addr=%08" PRIx32 ",w=%u,wval=%016" PRIx64
             ",pre=%016" PRIx64 ",post=%016" PRIx64 ",mi_set=%08" PRIx32 ",mi_clr=%08" PRIx32 ",r=%016" PRIx64
             ",ticks=%" PRIu32 ",acc=%016" PRIx64 "\n",
             seq, w->cs, w->sub, (unsigned)w->rep, (unsigned)w->op, (uint32_t)(addr & 0xFFFFFFFFu),
             (unsigned)w->width, w->wval, pre, post, mi_set, mi_clr, r, ticks, acc);
    emit_line(line, true);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("ebus_probe", T64_BUILD_SHA);
    bool usb = debug_init_usblog();
    sc64aux_init(NULL);
    wait_ms(3000);
    crc_init();

    uint32_t mem = (uint32_t)get_memory_size();
    bool expanded = is_memory_expanded();
    uint32_t mi_mode_boot = MI_MODE_REG;
    g_mi_low7 = mi_mode_boot & 0x7Fu;
    debugf("T64EBUS,START,rom=%s,usb_log=%u\n", ROM_ID, usb ? 1u : 0u);
    debugf("T64EBUS,META,schema=t64_ebus_ap1_v1,build_id=%s,rom_id=%s,count_hz=%u,memory_size=%" PRIu32
           ",expanded=%u,mi_version=%08" PRIx32 ",mi_mode_boot=%08" PRIx32 ",reps=%u,windows=%u"
           ",buf_phys=%08x,dry_off=%03x,timing_iters=%u\n",
           T64_EBUS_BUILD_ID, ROM_ID, COUNT_HZ, mem, expanded ? 1u : 0u, (uint32_t)MI_VERSION_REG, mi_mode_boot,
           (unsigned)EBUS_REPS, (unsigned)EBUS_WIN_COUNT, (unsigned)EBUS_BUF_PHYS, (unsigned)EBUS_DRY_OFF,
           (unsigned)EBUS_TIMING_ITERS);
    fflush(stderr);
    if (mem != 8u * 1024 * 1024) fail_and_idle("expansion_pak_required");
    if (mi_mode_boot & 0x100u) fail_and_idle("ebus_on_at_boot");

    uintptr_t heap_end = (uintptr_t)sbrk(0);
    uintptr_t sp_now = (uintptr_t)__builtin_frame_address(0);
    debugf("T64EBUS,ADDR,name=heap_end,phys=%08" PRIx32 "\n", (uint32_t)(heap_end & 0x1FFFFFFFu));
    debugf("T64EBUS,ADDR,name=stack_frame,phys=%08" PRIx32 "\n", (uint32_t)(sp_now & 0x1FFFFFFFu));
    debugf("T64EBUS,ADDR,name=param_block,phys=%08" PRIx32 ",bytes=128\n", (uint32_t)((uintptr_t)g_blk_storage & 0x1FFFFFFFu));
    debugf("T64EBUS,ADDR,name=test_buffer,phys=%08x,bytes=4096\n", (unsigned)EBUS_BUF_PHYS);
    fflush(stderr);
    if ((heap_end & 0x1FFFFFFFu) >= EBUS_BUF_PHYS - 0x100000u || (sp_now & 0x1FFFFFFFu) < 0x7E0000u ||
        EBUS_BUF_PHYS % 4096u)
        fail_and_idle("heap_or_stack_overlaps_test_buffer");

    /* test buffer and parameter block live in uncached space only: drop any stale cache lines for them first */
    data_cache_hit_invalidate((void *)KSEG0(EBUS_BUF_PHYS), 4096);
    data_cache_hit_writeback_invalidate(g_blk_storage, sizeof(g_blk_storage));
    for (uint32_t o = 0; o < 4096; o += 8) V64(BUF(o)) = 0;
    for (unsigned i = 0; i < 16; ++i) BLK[i] = 0;

    /* safety state: RSP halted and idle, PI idle, AI off, VI blanked (single write, as in B-P2 v2) */
    if (!(SP_STATUS_REG & 1u)) SP_STATUS_REG = 2u;
    for (unsigned i = 0; i < 1000 && ((SP_STATUS_REG & 1u) == 0 || (SP_STATUS_REG & 0xCu)); ++i) wait_ms(1);
    AI_CONTROL_REG = 0;
    uint32_t vi_before = VI_CONTROL_REG;
    VI_CONTROL_REG = 0;
    wait_ms(50);
    uint32_t vi_after = VI_CONTROL_REG, vc0 = VI_V_CURRENT_REG;
    wait_ms(1);
    uint32_t vc1 = VI_V_CURRENT_REG;
    for (unsigned i = 0; i < 1000 && (PI_STATUS_REG & 3u); ++i) wait_ms(1);
    char line[420];
    snprintf(line, sizeof(line), "T64EBUS,SAFE,sp_status=%08" PRIx32 ",pi_status=%08" PRIx32 ",ai_control=%08" PRIx32
             ",ai_status=%08" PRIx32 ",vi_before=%08" PRIx32 ",vi_after=%08" PRIx32 ",v_current=%08" PRIx32 "/%08" PRIx32 "\n",
             (uint32_t)SP_STATUS_REG, (uint32_t)PI_STATUS_REG, (uint32_t)AI_CONTROL_REG, (uint32_t)AI_STATUS_REG,
             vi_before, vi_after, vc0, vc1);
    emit_line(line, true);
    if (!(SP_STATUS_REG & 1u) || (SP_STATUS_REG & 0xCu)) fail_and_idle("rsp_not_halted_and_idle");
    if (PI_STATUS_REG & 3u) fail_and_idle("pi_not_idle");

    for (unsigned i = 0; i < EBUS_WIN_COUNT; ++i)
        do_window(i);

    uint32_t mi_end = MI_MODE_REG;
    uint32_t vi_end = VI_CONTROL_REG;
    snprintf(line, sizeof(line), "T64EBUS,FINAL,mi_mode=%08" PRIx32 ",vi_control=%08" PRIx32 ",invalid_windows=%u\n",
             mi_end, vi_end, g_invalid);
    emit_line(line, true);
    bool passed = !(mi_end & 0x100u) && vi_end == 0;
    debugf("T64EBUS,END,status=%s,windows=%u,crc32=%08" PRIx32 "\n", passed ? "passed" : "failed",
           (unsigned)EBUS_WIN_COUNT, g_out_crc);
    debugf("T64EBUS,DONE,status=%s\n", passed ? "passed" : "failed");
    fflush(stderr);
    wait_for_host_reboot();
    return 0;
}
