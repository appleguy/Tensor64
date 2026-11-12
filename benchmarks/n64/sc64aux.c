/*
 * SummerCart64 AUX channel support.
 *
 * Adapted from rgloria/n64net n64/sc64aux.c, Copyright (c) 2026 Rodrigo Gloria.
 * Source: https://github.com/rgloria/n64net
 *
 * MIT License
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <libdragon.h>

#include "sc64aux.h"

#define SC64_SCR  0x1FFF0000u
#define SC64_ID   0x1FFF000Cu
#define SC64_KEY  0x1FFF0010u
#define SC64_IRQ  0x1FFF0014u
#define SC64_AUX  0x1FFF0018u

#define SC64_ID_SCV2 0x53437632u
#define SC64_KEY_UNL 0x5F554E4Cu
#define SC64_KEY_OCK 0x4F434B5Fu

#define SCR_AUX_IRQ_PENDING (1u << 23)
#define IRQ_AUX_CLEAR       (1u << 28)
#define IRQ_AUX_IRQ_ENABLE  (1u << 8)

#define AUX_SP_STATUS   ((volatile uint32_t *)0xA4040010u)
#define AUX_SP_DMA_BUSY ((volatile uint32_t *)0xA4040018u)
#define AUX_SP_SET_HALT 0x00000002u

#define AUX_PI_STATUS   ((volatile uint32_t *)0xA4600010u)
#define AUX_PI_DOM1_LAT ((volatile uint32_t *)0xA4600014u)
#define AUX_PI_DOM1_PWD ((volatile uint32_t *)0xA4600018u)
#define AUX_PI_DOM1_PGS ((volatile uint32_t *)0xA460001Cu)
#define AUX_PI_DOM1_RLS ((volatile uint32_t *)0xA4600020u)
#define AUX_PI_RESET    0x00000001u
#define AUX_PI_CLR_INTR 0x00000002u

#define AUX_VI_CTRL   ((volatile uint32_t *)0xA4400000u)
#define AUX_VI_V_INTR ((volatile uint32_t *)0xA440000Cu)
#define AUX_VI_V_CURRENT ((volatile uint32_t *)0xA4400010u)
#define AUX_AI_LEN    ((volatile uint32_t *)0xA4500004u)

#define SP_DMEM_BASE 0xA4000000u
#define ROM_BASE     0x10000000u

#define IPL3_ENTRY    0xA4000040u
#define IPL3_RA_NTSC  0xA4001550u
#define IPL3_RA_PAL   0xA4001554u
#define IPL3_COPY_START_WORD 16
#define IPL3_COPY_END_WORD   1024
#define BOOT_RESET_TYPE_NMI  1

static sc64aux_halt_fn halt_cb;
static sc64aux_reboot_hook_fn reboot_hook;
static int halted;
static int ready;
static uint8_t cic_seed = 0x3Fu;
static volatile uint32_t aux_irq_count;
static volatile uint32_t aux_last_message;
static volatile uint32_t aux_handshake_reads;
static volatile uint32_t aux_pi_reset_count;
static uint32_t aux_progress_sequence;
static uint32_t safe_pi_lat;
static uint32_t safe_pi_pwd;
static uint32_t safe_pi_pgs;
static uint32_t safe_pi_rls;
static uint32_t boot_pi_config;

void sc64aux_prepare_recovery_io(void)
{
    aux_pi_reset_count++;
    *AUX_PI_STATUS = AUX_PI_RESET | AUX_PI_CLR_INTR;
    *AUX_PI_DOM1_LAT = safe_pi_lat;
    *AUX_PI_DOM1_PWD = safe_pi_pwd;
    *AUX_PI_DOM1_PGS = safe_pi_pgs;
    *AUX_PI_DOM1_RLS = safe_pi_rls;
}

/*
 * Blank VI only in vertical blank. Writing VI_CTRL mid-frame can leave the
 * console's video output stuck (solid red, or black with sync) across later
 * resets until a power cycle; libdragon likewise waits for vblank before
 * touching VI registers (display.c). Bounded so a dead VI cannot stall a reboot.
 */
static void sc64aux_vi_blank(void)
{
    if (*AUX_VI_CTRL & 3u) {
        uint32_t start = TICKS_READ();
        while (*AUX_VI_V_CURRENT != 2u && TICKS_READ() - start < TICKS_FROM_MS(50))
            ;
    }
    *AUX_VI_CTRL = 0;
}

static void sc64aux_quiesce_for_halt(void)
{
    /*
     * A deployer HALT is a contract: after we echo it, the host is allowed to
     * reset SC64 state and overwrite cartridge SDRAM.  Stop every local engine
     * that could still issue cart traffic before acknowledging.
     */
    *AUX_SP_STATUS = AUX_SP_SET_HALT;
    while (*AUX_SP_DMA_BUSY)
        ;
    /* Blank scanout: a display ROM leaves VI reading its framebuffer, which the next ROM would overwrite (garbage) and which steals RDRAM bandwidth. */
    sc64aux_vi_blank();
    *AUX_VI_V_INTR = 0x3FFu;
    *AUX_AI_LEN = 0;
    sc64aux_prepare_recovery_io();
}

static void sc64aux_halted_control_loop(void) __attribute__((noreturn));
static void sc64aux_halted_control_loop(void)
{
    /*
     * Do not return to the application after HALT.  Only touch SC64 control
     * registers while waiting for the host's REBOOT/PING.  This remains usable
     * while ROM SDRAM is being replaced.
     */
    for (;;) {
        if (!(io_read(SC64_SCR) & SCR_AUX_IRQ_PENDING))
            continue;
        uint32_t message = io_read(SC64_AUX);
        io_write(SC64_IRQ, IRQ_AUX_CLEAR);
        aux_last_message = message;
        ++aux_irq_count;
        if (message == SC64_AUX_COUNT)
            io_write(SC64_AUX, TICKS_READ());
        else
            io_write(SC64_AUX, message);
        if (message == SC64_AUX_REBOOT || message == T64_AUX_REBOOT_ALT)
            sc64aux_reboot();
    }
}

static void sc64aux_handle_message(uint32_t message, int from_interrupt)
{
    aux_last_message = message;
    if (from_interrupt)
        ++aux_irq_count;

    switch (message) {
    case SC64_AUX_HALT:
        halted = 1;
        if (!from_interrupt && halt_cb)
            halt_cb();
        if (from_interrupt) {
            sc64aux_quiesce_for_halt();
            io_write(SC64_AUX, message);
            sc64aux_halted_control_loop();
        }
        io_write(SC64_AUX, message);
        break;
    case SC64_AUX_REBOOT:
    case T64_AUX_REBOOT_ALT:
        io_write(SC64_AUX, message);
        sc64aux_reboot();
        break;
    case SC64_AUX_COUNT:
        io_write(SC64_AUX, TICKS_READ());
        break;
    case SC64_AUX_PING:
    default:
        io_write(SC64_AUX, message);
        break;
    }
}

/*
 * A CART IRQ that lands while the CPU streams from the cart with PI DMA used to
 * lose host messages: the PI reset below cuts the DMA, and the first PIO read
 * after it comes back wrong (open bus 0x00180018 or 0), so the REBOOT was
 * echoed as garbage and dropped (3 of 4 runs, MEASURED-PHYS, captures
 * hang_recovery_v1 20261020-070318, hang_recovery_v2 20261020-071258 and
 * 20261020-071621). Both guards below fixed it on the console (3/3 each);
 * the default uses both. 0 disables either (hang probe variants).
 */
#ifndef SC64AUX_IRQ_DMA_WAIT_MS
#define SC64AUX_IRQ_DMA_WAIT_MS 50
#endif
#ifndef SC64AUX_IRQ_ID_HANDSHAKE_MS
#define SC64AUX_IRQ_ID_HANDSHAKE_MS 10
#endif

static void sc64aux_cart_interrupt(void)
{
    if (!ready)
        return;

#if SC64AUX_IRQ_DMA_WAIT_MS > 0
    /* Let an in-flight PI DMA finish, bounded, before the PI reset below. */
    uint32_t wait_start = TICKS_READ();
    while ((*AUX_PI_STATUS & 3u) &&
            (uint32_t)(TICKS_READ() - wait_start) <
            (uint32_t)TICKS_FROM_MS(SC64AUX_IRQ_DMA_WAIT_MS))
        ;
#endif

    /*
     * A hard PI transaction can prevent even a PIO read of SC64's register
     * window. CART IRQ is reserved for SC64 AUX in this ROM, so abort PI first
     * to make the control plane reachable. Host-side PING is therefore a
     * deliberate rescue probe and must not be sent during timed measurements.
     */
    sc64aux_prepare_recovery_io();

#if SC64AUX_IRQ_ID_HANDSHAKE_MS > 0
    /*
     * DMA longer than the wait: the reset cut it, and the first PIO read after
     * that is wrong (hs_reads was 2 in 3/3 runs). Re-read SC64's ID, bounded,
     * until the cart answers again.
     */
    uint32_t hs_start = TICKS_READ();
    uint32_t hs_reads = 0;
    do {
        ++hs_reads;
    } while (io_read(SC64_ID) != SC64_ID_SCV2 &&
            (uint32_t)(TICKS_READ() - hs_start) <
            (uint32_t)TICKS_FROM_MS(SC64AUX_IRQ_ID_HANDSHAKE_MS));
    aux_handshake_reads = hs_reads;
#endif

    uint32_t message = io_read(SC64_AUX);
    io_write(SC64_IRQ, IRQ_AUX_CLEAR);
    sc64aux_handle_message(message, 1);
}

void sc64aux_init(sc64aux_halt_fn on_halt)
{
    halt_cb = on_halt;
    if (ready)
        return;
    halted = 0;
    ready = 0;

    /*
     * Cache the conservative profile and ROM PI word before any benchmark is
     * allowed to tighten timings. Recovery must never depend on successfully
     * reading the cart while the marginal profile that caused a stall is still
     * active.
     */
    safe_pi_lat = *AUX_PI_DOM1_LAT;
    safe_pi_pwd = *AUX_PI_DOM1_PWD;
    safe_pi_pgs = *AUX_PI_DOM1_PGS;
    safe_pi_rls = *AUX_PI_DOM1_RLS;
    boot_pi_config = io_read(ROM_BASE);

    /*
     * SC64's cartridge register window is protected by an unlock sequencer.
     * Without this sequence SCR/AUX reads can silently hit ordinary ROM space,
     * which makes deployer's Halt/Reboot messages look as if they never arrive.
     * Sequence and ID check match SummerCart64/N64Tests hardware practice.
     */
    io_write(SC64_KEY, 0u);
    io_write(SC64_KEY, SC64_KEY_UNL);
    io_write(SC64_KEY, SC64_KEY_OCK);
    ready = io_read(SC64_ID) == SC64_ID_SCV2;
    aux_irq_count = 0;
    aux_last_message = 0;
    aux_progress_sequence = 0;
    if (ready) {
        register_CART_handler(sc64aux_cart_interrupt);
        set_CART_interrupt(1);
        io_write(SC64_IRQ, IRQ_AUX_IRQ_ENABLE);
    }
}

void sc64aux_set_reboot_hook(sc64aux_reboot_hook_fn before_reboot)
{
    reboot_hook = before_reboot;
}

void sc64aux_set_cic_seed(uint8_t seed)
{
    cic_seed = seed;
}

int sc64aux_halted(void)
{
    return halted;
}

int sc64aux_ready(void)
{
    return ready;
}

uint32_t sc64aux_irq_count(void)
{
    return aux_irq_count;
}

uint32_t sc64aux_last_message(void)
{
    return aux_last_message;
}

uint32_t sc64aux_handshake_reads(void)
{
    return aux_handshake_reads;
}

uint32_t sc64aux_pi_reset_count(void)
{
    return aux_pi_reset_count;
}

void sc64aux_progress(void)
{
    if (!ready)
        return;

    /*
     * Unsolicited AUX writes surface as PKTX packets on the SC64 USB link.
     * Keep this breadcrumb deliberately tiny: one register write at logical
     * progress boundaries, never from a periodic timer interrupt.  That way a
     * deadlocked benchmark cannot keep its host watchdog lease alive.
     */
    uint32_t sequence = ++aux_progress_sequence & SC64_AUX_PROGRESS_SEQ_MASK;
    io_write(SC64_AUX, SC64_AUX_PROGRESS_BASE | sequence);
}

void sc64aux_finish(int complete)
{
    if (!ready)
        return;
    io_write(SC64_AUX, complete ? SC64_AUX_PROGRESS_DONE :
        SC64_AUX_PROGRESS_INCOMPLETE);
}

uint32_t sc64aux_poll(void)
{
    if (!ready)
        return 0;
    if (!(io_read(SC64_SCR) & SCR_AUX_IRQ_PENDING))
        return 0;

    uint32_t message = io_read(SC64_AUX);
    io_write(SC64_IRQ, IRQ_AUX_CLEAR);
    sc64aux_handle_message(message, 0);
    return message;
}

void sc64aux_reboot(void)
{
    if (reboot_hook) {
        sc64aux_reboot_hook_fn hook = reboot_hook;
        reboot_hook = NULL;
        hook();
    }
    disable_interrupts();

    *AUX_SP_STATUS = AUX_SP_SET_HALT;
    while (*AUX_SP_DMA_BUSY)
        ;

    /* Blank scanout: a display ROM leaves VI reading its framebuffer, which the next ROM would overwrite (garbage) and which steals RDRAM bandwidth. */
    sc64aux_vi_blank();
    *AUX_VI_V_INTR = 0x3FFu;
    *AUX_AI_LEN = 0;

    sc64aux_prepare_recovery_io();

    uint32_t pi_config = boot_pi_config;
    *AUX_PI_DOM1_LAT = pi_config & 0xFFu;
    *AUX_PI_DOM1_PWD = (pi_config >> 8) & 0xFFu;
    *AUX_PI_DOM1_PGS = (pi_config >> 16) & 0x0Fu;
    *AUX_PI_DOM1_RLS = (pi_config >> 20) & 0x03u;

    volatile uint32_t *dmem = (volatile uint32_t *)SP_DMEM_BASE;
    for (int i = IPL3_COPY_START_WORD; i < IPL3_COPY_END_WORD; ++i)
        dmem[i] = io_read(ROM_BASE + (uint32_t)i * 4u);

    register uint32_t boot_device asm("s3") = 0;
    register uint32_t tv_type asm("s4") =
        (get_tv_type() == TV_PAL) ? 0u : (get_tv_type() == TV_MPAL) ? 2u : 1u;
    register uint32_t reset_type asm("s5") = BOOT_RESET_TYPE_NMI;
    register uint32_t seed asm("s6") = cic_seed;
    register uint32_t version asm("s7") =
        (get_tv_type() == TV_PAL) ? 6u : (get_tv_type() == TV_MPAL) ? 4u : 1u;
    uint32_t ra = (get_tv_type() == TV_PAL) ? IPL3_RA_PAL : IPL3_RA_NTSC;

    asm volatile(
        "move  $t1, $zero      \n"
        "li    $t2, 0x40       \n"
        "move  $ra, %[ra]      \n"
        "li    $t3, %[entry]   \n"
        "jr    $t3             \n"
        "nop                   \n"
        :
        : [ra] "r"(ra), [entry] "i"(IPL3_ENTRY),
          "r"(boot_device), "r"(tv_type), "r"(reset_type),
          "r"(seed), "r"(version)
        : "t1", "t2", "t3", "ra", "memory");

    __builtin_unreachable();
}
