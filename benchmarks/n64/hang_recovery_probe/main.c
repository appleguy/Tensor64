/*
 * Hang-recovery acceptance probe: which silent hangs does a host-sent AUX
 * REBOOT recover? One ROM per kind (HANG_KIND_ID). Every hang is bounded by a
 * CP0 Count deadline so a failed recovery still ends on its own (via abort(),
 * which enters crash_recovery.c's bounded AUX poll + self-reboot).
 *
 * Second boot: sc64aux_reboot() jumps to IPL3 with reset_type=NMI. libdragon's
 * IPL3 zeroes RDRAM from 0x400 up on warm boots too (boot/ipl3.c:332), so the
 * marker lives at physical 0x330 (inside the osAppNMIBuffer 0x31C-0x35B, which
 * IPL3 preserves; outside the 0x300-0x31F lines IPL3 writes back). Marker
 * states: ARMED (set before the hang) -> next warm boot prints REBOOTED and
 * sets DONE; EXPIRED (set before the bounded self-reboot) or DONE -> next warm
 * boot prints IDLE and clears the marker. Every non-hang boot idles with
 * interrupts enabled, so a teardown reboot never re-enters a hang.
 *
 * Kinds 5-7 are pi_dma_loop variants (hang_recovery v2): pi_dma_wait builds
 * sc64aux.c with only SC64AUX_IRQ_DMA_WAIT_MS (ISR lets the DMA finish before
 * its PI reset), pi_dma_poll masks the CART IRQ and polls AUX between DMAs, pi_dma_gap
 * leaves the PI idle 1 ms after each DMA. Before the bounded self-reboot every
 * kind stores the CART IRQ count, last AUX message and SC64 SCR in marker
 * words 2-4; the next boot prints them on its IDLE,after=expired line.
 * v3: pi_dma_idcheck (kind 8) builds sc64aux.c with only
 * SC64AUX_IRQ_ID_HANDSHAKE_MS (no DMA wait: after the PI reset the ISR re-reads
 * SC64's ID until it answers). v4: sc64aux.c defaults to both guards, so
 * pi_dma_loop and pi_dma_gap now run the fixed ISR. A reboot hook stores the IRQ count, last message and handshake
 * read count (word 5) so the REBOOTED line reports them too.
 */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"

#ifndef HANG_KIND_ID
#define HANG_KIND_ID 0
#endif
#define HANG_BUILD "hang_recovery_v4"

#define HANG_BOUND_MS 12000u
#define HANG_IRQ_OFF_MS 8000u
#define START_DELAY_MS 3000u
#define MARKER_PHYS 0x00000330u
#define MARKER_MAGIC 0x48414E47u /* "HANG" */
#define MARKER_ARMED 1u
#define MARKER_DONE 2u
#define MARKER_EXPIRED 3u

#define HANG_PI_DRAM (*(volatile uint32_t *)0xA4600000u)
#define HANG_PI_CART (*(volatile uint32_t *)0xA4600004u)
#define HANG_PI_WR    (*(volatile uint32_t *)0xA460000Cu)
#define HANG_PI_STATUS  (*(volatile uint32_t *)0xA4600010u)
#define PI_DMA_BYTES 65536u
#define PI_CART_SRC  0x10001000u

DEFINE_RSP_UCODE(rsp_hang_spin);
DEFINE_RSP_UCODE(rsp_hang_dma);

static const char *const kind_names[] = {
    "spin_irq", "rsp_spin", "rsp_dma_spin", "pi_dma_loop", "spin_irq_off",
    "pi_dma_wait", "pi_dma_poll", "pi_dma_gap", "pi_dma_idcheck",
};
#define PI_DMA_KIND (HANG_KIND_ID == 3 || HANG_KIND_ID >= 5)
#define SC64_SCR_PI 0x1FFF0000u
#define KIND (kind_names[HANG_KIND_ID])

static volatile uint32_t *marker(void)
{
    return (volatile uint32_t *)(0xA0000000u | MARKER_PHYS);
}

static uint32_t marker_word(void)
{
    return MARKER_MAGIC ^ (uint32_t)HANG_KIND_ID;
}

/* 0 = no marker for this kind; else MARKER_ARMED/DONE/EXPIRED. */
static uint32_t marker_state(void)
{
    volatile uint32_t *m = marker();
    if (m[0] != marker_word())
        return 0;
    uint32_t st = m[1] ^ ~marker_word();
    return (st >= MARKER_ARMED && st <= MARKER_EXPIRED) ? st : 0;
}

static void marker_set(uint32_t state)
{
    volatile uint32_t *m = marker();
    m[0] = marker_word();
    m[1] = ~marker_word() ^ state;
}

static void marker_clear(void)
{
    volatile uint32_t *m = marker();
    for (int i = 0; i < 6; ++i)
        m[i] = 0;
}

/* Runs inside sc64aux_reboot() (ISR context) on a host-requested reboot. */
static void save_reboot_diag(void)
{
    volatile uint32_t *m = marker();
    m[2] = sc64aux_irq_count();
    m[3] = sc64aux_last_message();
    m[5] = sc64aux_handshake_reads();
}

/* Words 2-4 (0x338-0x343, still inside osAppNMIBuffer): expiry diagnostics. */
static void __attribute__((unused)) marker_save_diag(void)
{
    volatile uint32_t *m = marker();
    m[2] = sc64aux_irq_count();
    m[3] = sc64aux_last_message();
    m[4] = io_read(SC64_SCR_PI);
    m[5] = sc64aux_handshake_reads();
}

static uint32_t ms_to_ticks(uint32_t ms)
{
    return (uint32_t)(((uint64_t)TICKS_PER_SECOND * ms) / 1000u);
}

static uint32_t elapsed_ms(uint32_t start)
{
    return (uint32_t)(((uint64_t)(uint32_t)(TICKS_READ() - start) * 1000u) /
        TICKS_PER_SECOND);
}

static void line(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void line(const char *fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fflush(stderr);
}

static void idle_forever(void) __attribute__((noreturn));
static void idle_forever(void)
{
    for (;;)
        sc64aux_poll(); /* interrupts enabled: the CART IRQ also serves AUX */
}

static void expired(uint32_t start)
{
    line("T64HANG,EXPIRED,kind=%s,elapsed_ms=%" PRIu32 "\n", KIND,
        elapsed_ms(start));
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("hang_recovery_probe", T64_BUILD_SHA);
    debug_init_usblog();

    bool warm = sys_reset_type() == RESET_WARM;
    uint32_t prev = marker_state();
    uint32_t diag[4] = { marker()[2], marker()[3], marker()[4], marker()[5] };
    if (!warm || prev == MARKER_DONE || prev == MARKER_EXPIRED)
        marker_clear();
    else if (prev == MARKER_ARMED)
        marker_set(MARKER_DONE);

    wait_ms(START_DELAY_MS); /* USB reader attach race (B-P1 f2068e7) */

    if (warm && prev == MARKER_ARMED) {
        line("T64HANG,REBOOTED,kind=%s,build=%s,warm=1,irq_count=%" PRIu32
            ",last_msg=0x%08" PRIx32 ",hs_reads=%" PRIu32 "\n", KIND,
            HANG_BUILD, diag[0], diag[1], diag[3]);
        idle_forever();
    }
    if (warm && prev == MARKER_EXPIRED) {
        line("T64HANG,IDLE,kind=%s,after=expired,irq_count=%" PRIu32
            ",last_msg=0x%08" PRIx32 ",scr=0x%08" PRIx32 ",hs_reads=%" PRIu32
            "\n", KIND, diag[0], diag[1], diag[2], diag[3]);
        idle_forever();
    }
    if (warm && prev != 0) {
        line("T64HANG,IDLE,kind=%s,after=rebooted\n", KIND);
        idle_forever();
    }

    line("T64HANG,ARMED,kind=%s,build=%s,warm=%d,stale_marker=%d\n", KIND,
        HANG_BUILD, warm ? 1 : 0, (!warm && prev != 0) ? 1 : 0);
    for (int i = 2; i < 6; ++i)
        marker()[i] = 0;
    marker_set(MARKER_ARMED);
    sc64aux_set_reboot_hook(save_reboot_diag);
    line("T64HANG,ENTER,kind=%s,count=%" PRIu32 "\n", KIND,
        (uint32_t)TICKS_READ());

    uint32_t start = TICKS_READ();
    uint32_t bound __attribute__((unused)) = ms_to_ticks(HANG_BOUND_MS);

#if HANG_KIND_ID == 0
    while ((uint32_t)(TICKS_READ() - start) < bound) { }
#elif HANG_KIND_ID == 1 || HANG_KIND_ID == 2
    rsp_load(
#if HANG_KIND_ID == 1
        &rsp_hang_spin
#else
        &rsp_hang_dma
#endif
    );
    rsp_run_async();
    while (!(*SP_STATUS & SP_STATUS_HALTED) &&
            (uint32_t)(TICKS_READ() - start) < bound) { }
#elif PI_DMA_KIND
    static uint8_t buf[PI_DMA_BYTES] __attribute__((aligned(16)));
    data_cache_hit_invalidate(buf, sizeof(buf));
#if HANG_KIND_ID == 6
    set_CART_interrupt(0); /* AUX only via the poll between DMAs */
#endif
    while ((uint32_t)(TICKS_READ() - start) < bound) {
        HANG_PI_DRAM = (uint32_t)(uintptr_t)buf & 0x1FFFFFFFu;
        HANG_PI_CART = PI_CART_SRC;
        HANG_PI_WR = PI_DMA_BYTES - 1u; /* cart -> RDRAM */
        while (HANG_PI_STATUS & 3u) {
            if ((uint32_t)(TICKS_READ() - start) >= bound)
                break;
        }
#if HANG_KIND_ID == 6
        sc64aux_poll(); /* REBOOT does not return */
#elif HANG_KIND_ID == 7
        uint32_t gap = TICKS_READ();
        while ((uint32_t)(TICKS_READ() - gap) < ms_to_ticks(1u)) { }
#endif
    }
#elif HANG_KIND_ID == 4
    uint32_t off_bound = ms_to_ticks(HANG_IRQ_OFF_MS);
    disable_interrupts();
    while ((uint32_t)(TICKS_READ() - start) < off_bound) { }
    /* Printed while still disabled; the pending CART IRQ fires at enable. */
    expired(start);
    enable_interrupts();
    /* If we get here the host never sent REBOOT (or it was not delivered). */
    start = TICKS_READ();
    while ((uint32_t)(TICKS_READ() - start) < ms_to_ticks(1000u)) { }
    marker_set(MARKER_EXPIRED);
    abort();
#else
#error unsupported HANG_KIND_ID
#endif

#if HANG_KIND_ID != 4
    expired(start);
    marker_save_diag();
    marker_set(MARKER_EXPIRED);
    abort(); /* crash_recovery.c: bounded AUX poll, then self-reboot */
#endif
    return 0;
}
