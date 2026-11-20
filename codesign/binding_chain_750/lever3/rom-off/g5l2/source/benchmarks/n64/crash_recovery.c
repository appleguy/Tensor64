#include <inttypes.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <libdragon.h>

#include "crash_recovery.h"
#include "hardware_telemetry.h"
#include "sc64aux.h"

/* libdragon 1.6+ exposes the assert callback through this internal hook. */
typedef void (*t64_assert_func_t)(const char *, int, const char *, const char *);
extern t64_assert_func_t __assert_func_ptr;

/* rspq's ucode is exported by libdragon even though it is not in rspq.h.
 * Keep this weak so builds without rspq still use abort/assert recovery. */
extern rsp_ucode_t rsp_queue __attribute__((weak));
extern void t64_status_crash(const char *, int, uint32_t) __attribute__((weak));

static void status_crash(const char *kind, int code, uint32_t epc)
{
    if (t64_status_crash) t64_status_crash(kind, code, epc);
}

/* With -Wl,--wrap=debug_assert_func_f the linker resolves this to libdragon's
 * original; without the flag it stays a null weak reference. */
extern void __real_debug_assert_func_f(const char *file, int line,
    const char *func, const char *failedexpr, const char *msg, ...)
    __attribute__((weak));

#define SC64_SCR 0x1FFF0000u
#define SC64_IRQ 0x1FFF0014u
#define SC64_AUX 0x1FFF0018u
#define SCR_AUX_IRQ_PENDING (1u << 23)
#define IRQ_AUX_CLEAR (1u << 28)
#define IRQ_AUX_IRQ_ENABLE (1u << 8)
#define SRAM_BASE 0x08000000u
#define HW_DONE_MARKER 0x444F4E45u
#define HW_RUN_MARKER  0x52554E21u
#define HW_PART_MARKER 0x50415254u
#define RECOVERY_WINDOW_MS 10000u
#define N64_PI_DRAM_ADDR (*(volatile uint32_t *)0xA4600000u)
#define N64_PI_CART_ADDR (*(volatile uint32_t *)0xA4600004u)
#define N64_PI_RD_LEN    (*(volatile uint32_t *)0xA4600008u)
#define N64_PI_WR_LEN    (*(volatile uint32_t *)0xA460000Cu)
#define N64_PI_STATUS    (*(volatile uint32_t *)0xA4600010u)
#define N64_PI_RESET 0x00000001u
#define N64_PI_CLR_INTR 0x00000002u
#define RECOVERY_PI_TIMEOUT_TICKS ((uint32_t)TICKS_PER_SECOND / 4u)

__attribute__((weak)) bool t64_hwtelemetry_crash_record(const exception_t *ex)
{
    (void)ex;
    return false;
}

static volatile uint32_t crash_depth;
static volatile uint32_t rspq_crash_pending;
static uint32_t startup_recovery_kind;
static uint32_t startup_recovery_held;
static uint32_t startup_recovery_fingerprint;
static volatile uint32_t startup_recovery_ack_pending;
static t64_crash_cleanup_fn pre_crash_cleanup;

static void (*rspq_crash_handler_original)(rsp_snapshot_t *state);

void t64_crash_recovery_set_pre_crash_hook(t64_crash_cleanup_fn cleanup)
{
    pre_crash_cleanup = cleanup;
}

static void run_pre_crash_cleanup(void)
{
    t64_crash_cleanup_fn cleanup = pre_crash_cleanup;
    if (cleanup)
        cleanup();
}

static bool recovery_pi_wait_idle_bounded(void)
{
    uint32_t start = TICKS_READ();
    while (N64_PI_STATUS & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > RECOVERY_PI_TIMEOUT_TICKS)
            return false;
    }
    return true;
}

static bool recovery_sram_read_bounded(void *dst, uint32_t cart_addr,
    uint32_t bytes)
{
    if (!dst || !bytes || ((uintptr_t)dst & 7u) || (cart_addr & 1u) ||
        (bytes & 1u))
        return false;

    N64_PI_STATUS = N64_PI_RESET | N64_PI_CLR_INTR;
    if (!recovery_pi_wait_idle_bounded())
        return false;

    data_cache_hit_invalidate(dst, bytes);
    N64_PI_DRAM_ADDR = (uint32_t)(uintptr_t)dst & 0x1FFFFFFFu;
    N64_PI_CART_ADDR = cart_addr;
    /* Cartridge -> RDRAM uses PI_WR_LEN. */
    N64_PI_WR_LEN = bytes - 1u;

    if (!recovery_pi_wait_idle_bounded()) {
        N64_PI_STATUS = N64_PI_RESET | N64_PI_CLR_INTR;
        return false;
    }
    data_cache_hit_invalidate(dst, bytes);
    return true;
}

static bool recovery_sram_write_bounded(const void *src, uint32_t cart_addr,
    uint32_t bytes)
{
    if (!src || !bytes || ((uintptr_t)src & 7u) || (cart_addr & 1u) ||
        (bytes & 1u))
        return false;

    N64_PI_STATUS = N64_PI_RESET | N64_PI_CLR_INTR;
    if (!recovery_pi_wait_idle_bounded())
        return false;

    data_cache_hit_writeback((void *)src, bytes);
    N64_PI_DRAM_ADDR = (uint32_t)(uintptr_t)src & 0x1FFFFFFFu;
    N64_PI_CART_ADDR = cart_addr;
    /* RDRAM -> cartridge uses PI_RD_LEN. */
    N64_PI_RD_LEN = bytes - 1u;

    if (!recovery_pi_wait_idle_bounded()) {
        N64_PI_STATUS = N64_PI_RESET | N64_PI_CLR_INTR;
        return false;
    }
    return true;
}

static void recovery_wait_for_host_read_failure(void)
{
    startup_recovery_kind = 5u;
    fprintf(stderr,
        "T64LIVE,RECOVERY_WAIT,kind=5,window_ms=%u,aux_ready=%d,"
        "reason=sram_read_failed\n",
        RECOVERY_WINDOW_MS, sc64aux_ready());
    fflush(stderr);

    for (uint32_t elapsed = 0; elapsed < RECOVERY_WINDOW_MS; elapsed += 10u) {
        sc64aux_poll();
        wait_ms(10);
    }
    startup_recovery_held = 1u;

    /*
     * Do not auto-reboot here: without a readable fingerprint/ack, rebooting
     * could loop forever. The host has had its capture window; continue into a
     * fresh telemetry run instead.
     */
    fprintf(stderr,
        "T64LIVE,RECOVERY_CONTINUE_READ_FAILED,kind=5\n");
    fflush(stderr);
}

static uint32_t be32(const uint8_t *p)
{
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 |
        (uint32_t)p[2] << 8 | (uint32_t)p[3];
}

static void put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static uint32_t crc32_bytes(const uint8_t *p, uint32_t n)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (uint32_t b = 0; b < 8; ++b)
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
    }
    return ~crc;
}

static uint32_t fnv1a(uint32_t h, const uint8_t *p, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

static bool live_valid(const uint8_t *live)
{
    return memcmp(live, "T64LIVE1", 8) == 0 &&
        crc32_bytes(live, 40) == be32(live + 40);
}

static bool crash2_valid(const uint8_t *crash)
{
    return memcmp(crash, "T64CRSH2", 8) == 0 &&
        be32(crash + 56) == sizeof(reg_block_t) &&
        crc32_bytes(crash, 604) == be32(crash + 604);
}

static bool crash1_valid(const uint8_t *live)
{
    return memcmp(live, "T64CRSH1", 8) == 0 &&
        crc32_bytes(live, 60) == be32(live + 60);
}

static bool recovery_ack_valid(const uint8_t *ctl, uint32_t fingerprint)
{
    return memcmp(ctl, "T64RCV1", 7) == 0 &&
        be32(ctl + 8) == 1u &&
        be32(ctl + 12) == 1u &&
        be32(ctl + 16) == fingerprint &&
        crc32_bytes(ctl, 60) == be32(ctl + 60);
}

static bool recovery_ack_write(uint32_t fingerprint, uint32_t kind)
{
    uint8_t ctl[T64_HW_RECOVERY_BYTES] __attribute__((aligned(16)));
    memset(ctl, 0, sizeof(ctl));
    memcpy(ctl, "T64RCV1", 7);
    put_be32(ctl + 8, 1u);
    put_be32(ctl + 12, 1u);
    put_be32(ctl + 16, fingerprint);
    put_be32(ctl + 20, kind);
    put_be32(ctl + 24, TICKS_READ());
    put_be32(ctl + 60, crc32_bytes(ctl, 60));
    return recovery_sram_write_bounded(
        ctl, SRAM_BASE + T64_HW_RECOVERY_OFFSET, sizeof(ctl));
}

static void recovery_ack_before_reboot(void)
{
    if (!startup_recovery_ack_pending)
        return;
    if (recovery_ack_write(startup_recovery_fingerprint,
            startup_recovery_kind))
        startup_recovery_ack_pending = 0;
}

uint32_t t64_crash_recovery_previous_kind(void)
{
    return startup_recovery_kind;
}

uint32_t t64_crash_recovery_previous_held(void)
{
    return startup_recovery_held;
}

void t64_crash_recovery_startup_gate(void)
{
    uint8_t head[32] __attribute__((aligned(16)));
    uint8_t ctl[T64_HW_RECOVERY_BYTES] __attribute__((aligned(16)));
    uint8_t crash[T64_HW_CRASH_BYTES] __attribute__((aligned(16)));
    uint8_t live[T64_HW_LIVE_BYTES] __attribute__((aligned(16)));

    startup_recovery_kind = 0;
    startup_recovery_held = 0;
    startup_recovery_fingerprint = 0;
    startup_recovery_ack_pending = 0;
    sc64aux_set_reboot_hook(NULL);

    /* A reset may have left a marginal PI profile latched. Restore the ROM's
     * cached conservative profile before even the first evidence read. */
    sc64aux_prepare_recovery_io();

    /*
     * A previous run may have died with PI BUSY asserted. Never use libdragon's
     * blocking dma_read() in the recovery path: its pre-issue and completion
     * waits are unbounded.
     */
    if (!recovery_sram_read_bounded(head, SRAM_BASE, sizeof(head)) ||
        !recovery_sram_read_bounded(ctl,
            SRAM_BASE + T64_HW_RECOVERY_OFFSET, sizeof(ctl)) ||
        !recovery_sram_read_bounded(crash,
            SRAM_BASE + T64_HW_CRASH_OFFSET, sizeof(crash)) ||
        !recovery_sram_read_bounded(live,
            SRAM_BASE + T64_HW_LIVE_OFFSET, sizeof(live))) {
        recovery_wait_for_host_read_failure();
        return;
    }

    uint32_t marker = 0;
    bool hw_header = memcmp(head, "T64HW02", 7) == 0;
    if (hw_header)
        marker = be32(head + 16);

    bool c2 = crash2_valid(crash);
    bool c1 = crash1_valid(live);
    bool lv = live_valid(live);
    bool legacy_journal = memcmp(head, "T6RJ", 4) == 0;
    bool incomplete = hw_header &&
        (marker == HW_RUN_MARKER || marker == HW_PART_MARKER);

    uint32_t kind = c2 ? 3u : c1 ? 2u : legacy_journal ? 4u :
        (incomplete && lv) ? 1u : 0u;
    startup_recovery_kind = kind;
    bool already_acknowledged = false;
    if (kind) {
        uint32_t fingerprint = 2166136261u;
        fingerprint = fnv1a(fingerprint, head, sizeof(head));
        fingerprint = fnv1a(fingerprint, crash, sizeof(crash));
        fingerprint = fnv1a(fingerprint, live, sizeof(live));
        already_acknowledged = recovery_ack_valid(ctl, fingerprint);
    }
    fprintf(stderr,
        "T64LIVE,RECOVERY_SCAN,head=%02x%02x%02x%02x%02x%02x%02x%02x,"
        "header=%u,marker=%08" PRIx32 ",crash2=%u,crash1=%u,"
        "legacy_journal=%u,live=%u,kind=%" PRIu32 ",ack=%u\n",
        (unsigned)head[0], (unsigned)head[1], (unsigned)head[2],
        (unsigned)head[3], (unsigned)head[4], (unsigned)head[5],
        (unsigned)head[6], (unsigned)head[7],
        (unsigned)hw_header, marker, (unsigned)c2, (unsigned)c1,
        (unsigned)legacy_journal, (unsigned)lv, kind,
        (unsigned)already_acknowledged);
    fflush(stderr);
    if (!kind || (hw_header && marker == HW_DONE_MARKER) || already_acknowledged)
        return;

    uint32_t fingerprint = 2166136261u;
    fingerprint = fnv1a(fingerprint, head, sizeof(head));
    fingerprint = fnv1a(fingerprint, crash, sizeof(crash));
    fingerprint = fnv1a(fingerprint, live, sizeof(live));

    startup_recovery_fingerprint = fingerprint;
    startup_recovery_ack_pending = 1;
    sc64aux_set_reboot_hook(recovery_ack_before_reboot);

    fprintf(stderr,
        "T64LIVE,RECOVERY_WAIT,kind=%" PRIu32 ",window_ms=%u,aux_ready=%d\n",
        kind, RECOVERY_WINDOW_MS, sc64aux_ready());
    fflush(stderr);

    console_clear();
    printf("Tensor64 recovery boot\n\n");
    printf("Prior incomplete/crash SRAM detected (kind=%" PRIu32 ").\n", kind);
    printf("Holding evidence for host capture for %u seconds.\n", RECOVERY_WINDOW_MS / 1000u);
    printf("SC64 AUX ready: %d\n\n", sc64aux_ready());
    printf("After the window Tensor64 will warm-relaunch automatically.\n");
    console_render();

    for (uint32_t elapsed = 0; elapsed < RECOVERY_WINDOW_MS; elapsed += 10u) {
        sc64aux_poll();
        wait_ms(10);
    }
    startup_recovery_held = 1u;

    if (!recovery_ack_write(fingerprint, kind)) {
        fprintf(stderr,
            "T64LIVE,RECOVERY_ACK_WRITE_FAILED,kind=%" PRIu32 "\n", kind);
        fflush(stderr);
        return;
    }
    startup_recovery_ack_pending = 0;
    sc64aux_set_reboot_hook(NULL);
    if (sc64aux_ready()) {
        fprintf(stderr,
            "T64LIVE,RECOVERY_AUTO_REBOOT,kind=%" PRIu32 "\n", kind);
        fflush(stderr);
        sc64aux_reboot();
    }
    fprintf(stderr,
        "T64LIVE,RECOVERY_CONTINUE_NO_AUX,kind=%" PRIu32 "\n", kind);
    fflush(stderr);
}

#ifndef CRASH_POLL_WINDOW_MS
#define CRASH_POLL_WINDOW_MS 8000u
#endif

static void crash_poll_sc64_bounded(uint32_t window_ms) __attribute__((noreturn));
static void crash_poll_sc64_bounded(uint32_t window_ms)
{
    io_write(SC64_IRQ, IRQ_AUX_IRQ_ENABLE);
    uint32_t start = TICKS_READ();
    uint32_t ticks_window = (uint32_t)(((uint64_t)TICKS_PER_SECOND * window_ms) / 1000u);

    while ((uint32_t)(TICKS_READ() - start) < ticks_window) {
        if (io_read(SC64_SCR) & SCR_AUX_IRQ_PENDING) {
            uint32_t message = io_read(SC64_AUX);
            io_write(SC64_IRQ, IRQ_AUX_CLEAR);
            io_write(SC64_AUX, message);
            if (message == SC64_AUX_REBOOT || message == T64_AUX_REBOOT_ALT)
                sc64aux_reboot();
        }
    }

    debugf("T64BENCH,CRASH_AUTO_REBOOT,window_ms=%" PRIu32 "\n", window_ms);
    fflush(stderr);
    sc64aux_reboot();
}

static void t64_rspq_crash_handler(rsp_snapshot_t *state)
{
    /* Preserve libdragon's queue dump. __rsp_crash calls abort() only after
     * the rest of its own diagnostics have completed. */
    run_pre_crash_cleanup();
    rspq_crash_pending = 1u;
    if (rspq_crash_handler_original)
        rspq_crash_handler_original(state);
}

static void t64_assert_failure(const char *file, int line, const char *func,
    const char *failedexpr)
{
    /* libdragon's default callback enters the inspector's non-returning
     * assertion screen. Emit the useful assertion location ourselves, then
     * use the same interrupt-independent AUX polling path as CPU exceptions. */
    disable_interrupts();
    run_pre_crash_cleanup();
    status_crash("ASSERT", line, 0);
    debugf("T64BENCH,CRASH,kind=assert,file=%s,line=%d,func=%s,expr=%s\n",
        file ? file : "?", line, func ? func : "?",
        failedexpr ? failedexpr : "?");
    fflush(stderr);
    crash_poll_sc64_bounded(CRASH_POLL_WINDOW_MS);
}

/* libdragon assertf() calls debug_assert_func_f, which raises syscall 0x1 into
 * the inspector; the inspector then waits for controller input forever and
 * never polls AUX. ROMs that link with --wrap=debug_assert_func_f land here. */
void __wrap_debug_assert_func_f(const char *file, int line, const char *func,
    const char *failedexpr, const char *msg, ...)
    __attribute__((noreturn, format(printf, 5, 6)));
void __wrap_debug_assert_func_f(const char *file, int line, const char *func,
    const char *failedexpr, const char *msg, ...)
{
    disable_interrupts();
    run_pre_crash_cleanup();
    status_crash("ASSERT", line, 0);
    debugf("T64BENCH,CRASH,kind=assertf,file=%s,line=%d,func=%s,expr=%s\n",
        file ? file : "?", line, func ? func : "?",
        failedexpr ? failedexpr : "?");
    if (msg) {
        va_list args;
        va_start(args, msg);
        vfprintf(stderr, msg, args);
        va_end(args);
        fprintf(stderr, "\n");
    }
    fflush(stderr);
    crash_poll_sc64_bounded(CRASH_POLL_WINDOW_MS);
}

bool t64_crash_recovery_assertf_wrapped(void)
{
    return __real_debug_assert_func_f != NULL;
}

static void t64_abort_recovery(void) __attribute__((noreturn));
static void t64_abort_recovery(void)
{
    run_pre_crash_cleanup();
    ++crash_depth;
    if (crash_depth == 1u) {
        status_crash(rspq_crash_pending ? "RSP" : "ABORT", 0, 0);
        debugf("T64BENCH,CRASH,kind=%s\n",
            rspq_crash_pending ? "rsp" : "abort");
    } else {
        debugf("T64BENCH,CRASH,kind=recursive_abort,depth=%" PRIu32 "\n",
            crash_depth);
    }
    fflush(stderr);
    crash_poll_sc64_bounded(CRASH_POLL_WINDOW_MS);
}

/* Interpose newlib abort so libdragon's __rsp_crash can finish its own dump,
 * then enter the bounded recovery window instead of the default dead spin. */
void abort(void) __attribute__((noreturn));
void abort(void)
{
    t64_abort_recovery();
}

static void t64_reset_handler(void)
{
    /*
     * RESET handlers run under interrupt and may have well under 500 ms on
     * some consoles. Do only the operation that matters for Tensor64's failure
     * mode: abort/ack PI so a marginal cartridge transaction cannot survive
     * into NMI reset and strand the RCP.
     */
    N64_PI_STATUS = N64_PI_RESET | N64_PI_CLR_INTR;
}

static void t64_exception_handler(exception_t *ex)
{
    run_pre_crash_cleanup();
    ++crash_depth;
    if (crash_depth == 1u) {
        /*
         * Persist the complete register frame to SRAM first before any
         * debug output.
         */
        bool capsule_saved = t64_hwtelemetry_crash_record(ex);
        status_crash("CPU", ex ? (int)ex->code : -1,
            ex && ex->regs ? ex->regs->epc : 0);
        debugf("CRASH: CPU Exception: type=%ld, code=%d (%s), epc=0x%08lx, badvaddr=0x%08lx\n",
            (long)(ex ? ex->type : -1),
            (int)(ex ? ex->code : -1),
            (ex && ex->info) ? ex->info : "unknown",
            (unsigned long)(ex && ex->regs ? ex->regs->epc : 0),
            (unsigned long)C0_BADVADDR());
        debugf("T64BENCH,CRASH,kind=cpu,type=%ld,code=%d,epc=0x%08lx,capsule_saved=%u\n",
            (long)(ex ? ex->type : -1),
            (int)(ex ? ex->code : -1),
            (unsigned long)(ex && ex->regs ? ex->regs->epc : 0),
            (unsigned)capsule_saved);
        fflush(stderr);
    } else {
        debugf("CRASH: Recursive exception depth=%" PRIu32 "\n", crash_depth);
        fflush(stderr);
    }

    /*
     * Hold bounded polling window for host capture, then auto-reboot
     * if no host command arrives.
     */
    crash_poll_sc64_bounded(CRASH_POLL_WINDOW_MS);
}

void t64_crash_recovery_install(void)
{
    sc64aux_init(NULL);
    rspq_crash_pending = 0u;
    __assert_func_ptr = t64_assert_failure;
    if ((uintptr_t)&rsp_queue != 0u &&
        rsp_queue.crash_handler != t64_rspq_crash_handler) {
        rspq_crash_handler_original = rsp_queue.crash_handler;
        rsp_queue.crash_handler = t64_rspq_crash_handler;
    }
    register_exception_handler(t64_exception_handler);
    register_RESET_handler(t64_reset_handler);
    set_RESET_interrupt(1);
}
