/* One-field HOST-built timing-ladder probes. Shared v6 helpers are included so
 * stack placement, code/data isolation, RAS register access, Count timing and
 * crash recovery stay on the existing probe path. */
#include <stdlib.h>
#define main t64_ras_original_readonly_main
#include "main.c"
#include "../common/t64_status.h"
#undef main

#ifndef T64_LADDER_KIND
#define T64_LADDER_KIND 0
#endif
#ifndef T64_RI_REFRESH_FIELD
#define T64_RI_REFRESH_FIELD 0 /* 0=clean, 1=dirty */
#endif
#ifndef T64_RI_REFRESH_VALUE
#define T64_RI_REFRESH_VALUE 51
#endif

#define LADDER_MARKER "t64_rdram_timing_ladder_probe_v1"
#define LADDER_PREFIX "T64LADDER"
#define LADDER_REFRESH_MASK UINT32_C(0x00010000)
#define LADDER_REFRESH_CLEAN_MASK UINT32_C(0x000000FF)
#define LADDER_REFRESH_DIRTY_MASK UINT32_C(0x0000FF00)
#define LADDER_REFRESH_COUNT_MASK UINT32_C(0x0000FFFF)
#define LADDER_CHECK_TIMEOUT_TICKS (COUNT_HZ * 1u)
#define LADDER_TIMING_TIMEOUT_TICKS (COUNT_HZ * 30u)
#define LADDER_CHECK_WORDS 131072u
#define LADDER_STACK_CANARY_WORDS 64u
/* Refresh-tail panel: repeated 8 KiB PI reads, each timed issue-to-done.
 * 128 transfers x 7 windows = 896 samples per condition; the natural phase
 * drift across ~1.4 s samples every refresh phase without a phase register. */
#define LADDER_TAIL_TRANSFERS 128u
#define LADDER_TAIL_BYTES 8192u
#define LADDER_PAK_SLOW 1
#define LADDER_RI_REFRESH 2
#define LADDER_CHIP2_TIGHT 3

enum { LM_HIT = 0, LM_MISS, LM_FILL_SEQ, LM_PI64K, LM_SP64K, LM_PI_SP, LM_COUNT };
static const char *const ladder_metric_name[LM_COUNT] = {
    "row_hit", "row_miss", "sequential_fill", "pi64k", "sp64k", "pi_sp_concurrent"
};
static volatile bool ladder_write_started;
static volatile bool ladder_refresh_known;
static volatile bool ladder_check_timeout;
#if T64_LADDER_KIND == LADDER_RI_REFRESH
static uint32_t ladder_refresh_boot;
#endif
static uint32_t ladder_code_crc;
static unsigned ladder_out_lines;
static uint32_t ladder_out_crc;

#if T64_LADDER_KIND == LADDER_RI_REFRESH
#if T64_RI_REFRESH_FIELD == 0
#if T64_RI_REFRESH_VALUE < 48 || T64_RI_REFRESH_VALUE > 51
#error "clean-delay rung must be 52 to 51, 52 to 50, 52 to 49, or 52 to 48"
#endif
#elif T64_RI_REFRESH_FIELD == 1
#if T64_RI_REFRESH_VALUE < 50 || T64_RI_REFRESH_VALUE > 53
#error "dirty-delay rung must be 54 to 53, 54 to 52, 54 to 51, or 54 to 50"
#endif
#else
#error "RI_REFRESH field must be 0 (clean) or 1 (dirty)"
#endif
#endif

extern char __text_start[];

static bool ladder_emit(const char *fmt, ...)
{
    char line[T64_RAS_RECORD_BUFFER_SIZE];
    size_t length = 0;
    va_list ap;
    va_start(ap, fmt);
    t64_ras_record_status status = t64_ras_vformat_record(line, sizeof(line), &length, fmt, ap);
    va_end(ap);
    if (status != T64_RAS_RECORD_OK || length < 2 || line[length - 1] != '\n' ||
        line[length - 2] == '\n')
        return false;
    debugf("%s", line);
    ladder_out_crc = crc_update(ladder_out_crc, (const uint8_t *)line, length);
    ++ladder_out_lines;
    return true;
}

static void ladder_done(const char *status)
{
    debugf(LADDER_PREFIX ",DONE,status=%s,lines=%u,crc32=%08" PRIx32 "\n",
           status, ladder_out_lines, ladder_out_crc);
    fflush(stderr);
}

static void __attribute__((noreturn)) ladder_wait_for_host(void)
{
    debugf(LADDER_PREFIX ",AUX_IDLE,ready=%u,waiting_for_host_reboot=1\n", sc64aux_ready() ? 1u : 0u);
    fflush(stderr);
    for (;;) {
        uint32_t message = sc64aux_poll();
        if (message == AUX_REBOOT_ALT || message == SC64_AUX_REBOOT) {
            wait_ms(200);
            sc64aux_reboot();
        }
        wait_ms(5);
    }
}

static void ladder_restore_raw(void)
{
#if T64_LADDER_KIND == LADDER_PAK_SLOW
    if (g_ras_known && g_ras_boot[4])
        V32(0xA3F00000u + (4u << 10) + (REG_RAS << 2)) = bswap32(g_ras_boot[4]);
#elif T64_LADDER_KIND == LADDER_CHIP2_TIGHT
    if (g_ras_known && g_ras_boot[2])
        V32(0xA3F00000u + (2u << 10) + (REG_RAS << 2)) = bswap32(g_ras_boot[2]);
#elif T64_LADDER_KIND == LADDER_RI_REFRESH
    if (ladder_refresh_known) {
        uint32_t current = RI_REFRESH_REG;
        RI_REFRESH_REG = (ladder_refresh_boot & ~LADDER_REFRESH_MASK) |
                         (current & LADDER_REFRESH_MASK);
    }
#endif
}

static bool ladder_restore_and_readback(void)
{
    if (!ladder_write_started)
        return true;
#if T64_LADDER_KIND == LADDER_PAK_SLOW
    bool restored = ras_restore(4u);
    uint32_t rb[4];
    for (unsigned i = 0; i < 4; ++i)
        rb[i] = rdram_reg_read(k_chips[i], REG_RAS);
    bool pass = restored;
    for (unsigned i = 0; i < 4; ++i)
        pass = pass && rb[i] == RAS_EXPECTED;
    if (!ladder_emit(LADDER_PREFIX ",RESTORE,profile=pak_slow_control,attempted=1,pass=%u,"
                     "readbacks=%08" PRIx32 ":%08" PRIx32 ":%08" PRIx32 ":%08" PRIx32 "\n",
                     pass ? 1u : 0u, rb[0], rb[1], rb[2], rb[3]))
        return false;
    ladder_write_started = false;
    return pass;
#elif T64_LADDER_KIND == LADDER_CHIP2_TIGHT
    bool restored = ras_restore(2u);
    uint32_t rb[4];
    for (unsigned i = 0; i < 4; ++i)
        rb[i] = rdram_reg_read(k_chips[i], REG_RAS);
    bool pass = restored;
    for (unsigned i = 0; i < 4; ++i)
        pass = pass && rb[i] == RAS_EXPECTED;
    if (!ladder_emit(LADDER_PREFIX ",RESTORE,profile=chip2_tight,attempted=1,pass=%u,"
                     "readbacks=%08" PRIx32 ":%08" PRIx32 ":%08" PRIx32 ":%08" PRIx32 "\n",
                     pass ? 1u : 0u, rb[0], rb[1], rb[2], rb[3]))
        return false;
    ladder_write_started = false;
    return pass;
#elif T64_LADDER_KIND == LADDER_RI_REFRESH
    ladder_restore_raw();
    uint32_t rb = RI_REFRESH_REG;
    bool pass = (rb & ~LADDER_REFRESH_MASK) == (ladder_refresh_boot & ~LADDER_REFRESH_MASK);
    if (!ladder_emit(LADDER_PREFIX ",RESTORE,profile=ri_refresh,attempted=1,pass=%u,boot_raw=%08" PRIx32
                     ",readback_raw=%08" PRIx32 ",bank16=%u\n",
                     pass ? 1u : 0u, ladder_refresh_boot, rb,
                     ((rb ^ ladder_refresh_boot) & LADDER_REFRESH_MASK) ? 1u : 0u))
        return false;
    ladder_write_started = false;
    return pass;
#else
    return false;
#endif
}

static void ladder_exception_cleanup(void)
{
    if (!ladder_write_started)
        return;
    ladder_restore_raw();
#if T64_LADDER_KIND == LADDER_PAK_SLOW
    uint32_t rb4 = rdram_reg_read(4u, REG_RAS);
    uint32_t rb6 = rdram_reg_read(6u, REG_RAS);
    unsigned pass = rb4 == RAS_EXPECTED && rb6 == RAS_EXPECTED;
    debugf(LADDER_PREFIX ",EXCEPTION_RESTORE,profile=pak_slow_control,pass=%u,rb4=%08" PRIx32
           ",rb6=%08" PRIx32 "\n", pass, rb4, rb6);
    if (pass) ladder_write_started = false;
#elif T64_LADDER_KIND == LADDER_CHIP2_TIGHT
    uint32_t rb2 = rdram_reg_read(2u, REG_RAS);
    uint32_t rb0 = rdram_reg_read(0u, REG_RAS);
    unsigned pass = rb2 == RAS_EXPECTED && rb0 == RAS_EXPECTED;
    debugf(LADDER_PREFIX ",EXCEPTION_RESTORE,profile=chip2_tight,pass=%u,rb0=%08" PRIx32
           ",rb2=%08" PRIx32 "\n", pass, rb0, rb2);
    if (pass) ladder_write_started = false;
#elif T64_LADDER_KIND == LADDER_RI_REFRESH
    uint32_t rb = RI_REFRESH_REG;
    unsigned pass = (rb & ~LADDER_REFRESH_MASK) == (ladder_refresh_boot & ~LADDER_REFRESH_MASK);
    debugf(LADDER_PREFIX ",EXCEPTION_RESTORE,profile=ri_refresh,pass=%u,boot_raw=%08" PRIx32
           ",readback_raw=%08" PRIx32 ",bank16=%u\n", pass, ladder_refresh_boot, rb,
           ((rb ^ ladder_refresh_boot) & LADDER_REFRESH_MASK) ? 1u : 0u);
    if (pass) ladder_write_started = false;
#endif
    fflush(stderr);
}

static void __attribute__((noreturn)) ladder_fail(const char *reason)
{
    bool restore_pass = ladder_restore_and_readback();
    if (!ladder_emit(LADDER_PREFIX ",ERROR,reason=%s,restore_pass=%u\n", reason,
                     restore_pass ? 1u : 0u)) {
        debugf(LADDER_PREFIX ",ERROR,reason=record_framing_error\n");
        ladder_done("failed");
        ladder_wait_for_host();
    }
    ladder_done("failed");
    ladder_wait_for_host();
}

static uint32_t ladder_text_crc(void)
{
    uintptr_t start = (uintptr_t)__text_start & 0x1FFFFFFFu;
    uintptr_t end = (uintptr_t)__text_end & 0x1FFFFFFFu;
    uint32_t crc = UINT32_C(0xFFFFFFFF);
    if (end < start || end - start > 0x00080000u)
        return 0;
    for (uintptr_t at = start; at < end; ++at) {
        uint8_t byte = *(volatile uint8_t *)KSEG1(at);
        crc = crc_update(crc, &byte, 1u);
    }
    return crc ^ UINT32_C(0xFFFFFFFF);
}

static bool ladder_stack_check(volatile uint32_t *stack_canary)
{
    for (unsigned i = 0; i < LADDER_STACK_CANARY_WORDS; ++i)
        if (stack_canary[i] != (UINT32_C(0x53AC0000) ^ (i * UINT32_C(0x01010101))))
            return false;
    return true;
}

static bool ladder_canaries_check(volatile uint32_t *stack_canary, const char *stage)
{
    uint32_t now = ladder_text_crc();
    bool island_ok = island_canary_check();
    bool stack_ok = ladder_stack_check(stack_canary);
    bool code_ok = now == ladder_code_crc;
    if (!code_ok || !stack_ok || !island_ok)
        return false; /* caller restores first, then reports the failure */
    if (!ladder_emit(LADDER_PREFIX ",CANARY,stage=%s,code_crc=%08" PRIx32 ",code_match=%u,"
                     "stack_pass=%u,island_pass=%u\n", stage, now, code_ok ? 1u : 0u,
                     stack_ok ? 1u : 0u, island_ok ? 1u : 0u))
        ladder_fail("canary_record_framing");
    return code_ok && stack_ok && island_ok;
}

static void ladder_set_safe_windows(uint32_t base)
{
    /* For chip 0, keep the test above the 512 KiB heap island and below the stack. */
    for (unsigned i = 0; i < NWIN; ++i)
        g_win[i] = base + 0x00080000u + i * PAGE;
}

static bool ladder_fill_all(uint32_t seed)
{
    for (unsigned ci = 0; ci < 4; ++ci) {
        uint32_t base = (uint32_t)k_chips[ci] * MIB;
        ladder_set_safe_windows(base);
        uint32_t chip_seed = seed ^ ((uint32_t)k_chips[ci] << 16);
        for (unsigned w = 0; w < NWIN; ++w)
            for (uint32_t off = 0; off < PAGE; off += 4u) {
                uint32_t address = (uint32_t)g_win[w] + off;
                V32(KSEG1(address)) = pat(2, address, chip_seed);
            }
    }
    return true;
}

static bool ladder_check_all(const char *stage, uint32_t seed)
{
    for (unsigned ci = 0; ci < 4; ++ci) {
        uint32_t base = (uint32_t)k_chips[ci] * MIB;
        uint32_t chip_seed = seed ^ ((uint32_t)k_chips[ci] << 16);
        ladder_set_safe_windows(base);
        bool wrong = false;
        uint32_t start = C0_COUNT();
        for (uint32_t off = 0; off < PAGE; off += 4u) {
            for (unsigned w = 0; w < NWIN; ++w) {
                uint32_t address = (uint32_t)g_win[w] + off;
                uint32_t expected = pat(2, address, chip_seed);
                uint32_t actual = V32(KSEG1(address));
                if (actual != expected) {
                    wrong = true;
                    break;
                }
            }
            if (wrong)
                break;
            if ((uint32_t)(C0_COUNT() - start) > LADDER_CHECK_TIMEOUT_TICKS) {
                ladder_check_timeout = true;
                return false; /* caller restores before emitting the failure */
            }
        }
        if (wrong)
            return false;
        if (!ladder_emit(LADDER_PREFIX ",INTEGRITY,stage=%s,chip=%u,pass=1,wrong=0\n",
                         stage, k_chips[ci]))
            ladder_fail("integrity_record_framing");
    }
    return true;
}

/* One 64 KiB PI DMA at the current (boot) PI timing; never touches the PI domain registers. */
static bool ladder_pi_ref_crc(uint32_t dest, uint32_t *crc_out)
{
    uintptr_t dc = KSEG0(dest);
    memset((void *)dc, 0, PI_BYTES);
    data_cache_hit_writeback_invalidate((void *)dc, PI_BYTES);
    if (!pi_wait_idle(COUNT_HZ))
        return false;
    PI_STATUS_REG = 2u;
    PI_DRAM_REG = dest;
    PI_CART_REG = g_pi_src & 0x1FFFFFFFu;
    PI_WR_LEN_REG = PI_BYTES - 1u;
    bool ok = pi_wait_idle(COUNT_HZ);
    data_cache_hit_invalidate((void *)dc, PI_BYTES);
    *crc_out = crc_update(0, (const uint8_t *)dc, PI_BYTES);
    data_cache_hit_invalidate((void *)dc, PI_BYTES);
    g_pi_status_last = PI_STATUS_REG;
    return ok && !(g_pi_status_last & PI_ERROR_MASK);
}

/* One 8 KiB PI DMA at the current RI timing, timed issue-to-done. The transfer
 * length is fixed, so the spread across samples is queueing/refresh tail. */
static bool ladder_pi_tail_timed(uint32_t dest, uint32_t *ticks_out)
{
    uintptr_t dc = KSEG0(dest);
    data_cache_hit_writeback_invalidate((void *)dc, LADDER_TAIL_BYTES);
    if (!pi_wait_idle(COUNT_HZ))
        return false;
    uint32_t t0 = C0_COUNT();
    PI_STATUS_REG = 2u;
    PI_DRAM_REG = dest;
    PI_CART_REG = g_pi_src & 0x1FFFFFFFu;
    PI_WR_LEN_REG = LADDER_TAIL_BYTES - 1u;
    if (!pi_wait_idle(COUNT_HZ))
        return false;
    *ticks_out = C0_COUNT() - t0;
    data_cache_hit_invalidate((void *)dc, LADDER_TAIL_BYTES);
    g_pi_status_last = PI_STATUS_REG;
    return !(g_pi_status_last & PI_ERROR_MASK);
}

static int ladder_u32_cmp(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static uint32_t ladder_pct_index(unsigned percent, unsigned count)
{
    unsigned rank = (percent * count + 99u) / 100u;
    return rank ? rank - 1u : 0u;
}

static bool ladder_emit_tail(const char *condition, uint32_t *ticks,
                             unsigned count)
{
    qsort(ticks, count, sizeof(*ticks), ladder_u32_cmp);
    return ladder_emit(LADDER_PREFIX ",TAIL,condition=%s,metric=pi_tail8k,n=%u"
                       ",min=%" PRIu32 ",p50=%" PRIu32 ",p95=%" PRIu32
                       ",p99=%" PRIu32 ",max=%" PRIu32 "\n",
                       condition, count, ticks[0],
                       ticks[ladder_pct_index(50u, count)],
                       ticks[ladder_pct_index(95u, count)],
                       ticks[ladder_pct_index(99u, count)],
                       ticks[count - 1u]);
}

static bool ladder_timing_panel(const char *condition, uint32_t base)
{
    static uint32_t tail_ticks[LADDER_TAIL_TRANSFERS * REPS_FULL];
    uint32_t samples[LM_COUNT][REPS_FULL] = {{0}};
    uint32_t started = C0_COUNT();
    uintptr_t p0 = KSEG1(base + 0x40000u);
    for (unsigned rep = 0; rep < REPS_FULL; ++rep) {
        uint32_t t0;
        data_cache_writeback_invalidate_all();
        disable_interrupts();
        t0 = C0_COUNT();
        g_sink += k_pair(p0, p0 + 8u, 2048u);
        samples[LM_HIT][rep] = C0_COUNT() - t0;
        enable_interrupts();

        disable_interrupts();
        t0 = C0_COUNT();
        g_sink += k_pair(p0, p0 + 37u * PAGE, 2048u);
        samples[LM_MISS][rep] = C0_COUNT() - t0;
        enable_interrupts();

        data_cache_hit_invalidate((void *)KSEG0(base + 0x120000u), 65536u);
        disable_interrupts();
        t0 = C0_COUNT();
        g_sink += k_cfill(KSEG0(base + 0x120000u), 16u, 4096u);
        samples[LM_FILL_SEQ][rep] = C0_COUNT() - t0;
        enable_interrupts();

        if (!pi_dma_timed(base + 0x0E0000u, &samples[LM_PI64K][rep]))
            return false;
        disable_interrupts();
        t0 = C0_COUNT();
        bool sp_ok = sp_stream(base + 0x160000u, 4096u, 16u);
        samples[LM_SP64K][rep] = C0_COUNT() - t0;
        enable_interrupts();
        if (!sp_ok || !pi_sp_timed(base, &samples[LM_PI_SP][rep]))
            return false;
        for (unsigned t = 0; t < LADDER_TAIL_TRANSFERS; ++t) {
            uint32_t ticks;
            if (!ladder_pi_tail_timed(base + 0x1A0000u, &ticks))
                return false;
            tail_ticks[rep * LADDER_TAIL_TRANSFERS + t] = ticks;
        }
        if ((uint32_t)(C0_COUNT() - started) > LADDER_TIMING_TIMEOUT_TICKS)
            return false;
    }
    /* Emit raw Count ticks only after each quiet seven-window panel is complete. */
    for (unsigned metric = 0; metric < LM_COUNT; ++metric)
        for (unsigned rep = 0; rep < REPS_FULL; ++rep)
            if (!ladder_emit(LADDER_PREFIX ",SAMPLE,condition=%s,chip=2,metric=%s,rep=%u,ticks=%" PRIu32 "\n",
                             condition, ladder_metric_name[metric], rep + 1u, samples[metric][rep]))
                return false;
    if (!ladder_emit_tail(condition, tail_ticks,
                          LADDER_TAIL_TRANSFERS * REPS_FULL))
        return false;
    return true;
}

static bool ladder_wait_dwell(uint32_t milliseconds)
{
    uint32_t start = C0_COUNT();
    wait_ms(milliseconds);
    uint32_t elapsed = C0_COUNT() - start;
    uint64_t maximum = ((uint64_t)(milliseconds + 2000u) * COUNT_HZ) / 1000u;
    return elapsed <= maximum;
}

static bool pak_slow_check(uint32_t *wrong_out, uint32_t *first_out)
{
    const uint32_t base = 4u * MIB;
    const uint32_t rows = 256u;
    const uint32_t words_per_row = LADDER_CHECK_WORDS / rows;
    const uint32_t seed = UINT32_C(0x20261029);
    uint32_t started = C0_COUNT();
    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t col = 0; col < words_per_row; ++col) {
            uint32_t address = base + row * PAGE + col * 4u;
            V32(KSEG1(address)) = pat(2, address, seed);
        }
    uint32_t wrong = 0, first = 0;
    for (uint32_t col = 0; col < words_per_row; ++col) {
        for (uint32_t row = 0; row < rows; ++row) {
            uint32_t address = base + row * PAGE + col * 4u;
            uint32_t expected = pat(2, address, seed);
            uint32_t actual = V32(KSEG1(address));
            if (actual != expected) {
                if (!wrong) first = address;
                ++wrong;
            }
        }
        if ((uint32_t)(C0_COUNT() - started) > LADDER_CHECK_TIMEOUT_TICKS)
            return false;
    }
    *wrong_out = wrong;
    *first_out = first;
    return true;
}

#if T64_LADDER_KIND == LADDER_PAK_SLOW
static int run_pak_slow_control(void)
{
    bool usb = false;
    if (!confine_runtime_to_island())
        return 2;
    usb = debug_init_usblog();
    sc64aux_init(NULL);
    VI_CONTROL_REG = 0;
    wait_ms(3000);
    crc_init();
    ladder_out_crc = UINT32_C(0); /* crc_update complements on entry and exit: start at 0 for a standard CRC-32 */
    ladder_out_lines = 0;
    uint32_t mem = (uint32_t)get_memory_size();
    if (!ladder_emit(LADDER_PREFIX ",START,rom=%s,build_id=%s,profile=pak_slow_control,usb_log=%u,"
                     "artifact_evidence=HOST,artifact_cleanliness=UNCLEAN,residuals=no_physical_execution|"
                     "no_new_PHYS_integrity_or_timing_observation|no_EMU_or_SIM_execution|"
                     "no_throughput_claim|no_independent_review\n",
                     LADDER_MARKER, T64_RAS_BUILD_ID, usb ? 1u : 0u))
        ladder_fail("start_record_framing");
    if (!ladder_emit(LADDER_PREFIX ",META,schema=t64_rdram_timing_ladder_v1,boot=1/7/10/4,"
                     "candidate=1/8/10/4,selector=4,coupled=4/6,check_words=%u,count_hz=%u,"
                     "dwell_ms=0,positive_control=pak_region_errors_expected\n",
                     LADDER_CHECK_WORDS, COUNT_HZ))
        ladder_fail("meta_record_framing");
    if (mem != 8u * MIB)
        ladder_fail("expansion_pak_required");
    if ((MI_VERSION_REG & 0xFFu) == 1u)
        ladder_fail("mi_version_1_unsupported");
    island_canary_init();
    if (!island_canary_check())
        ladder_fail("chip0_canary_init_failed");

    uint32_t boot[4];
    bool boot_ok = true;
    for (unsigned i = 0; i < 4; ++i) {
        boot[i] = rdram_reg_read(k_chips[i], REG_RAS);
        boot_ok = boot_ok && boot[i] == RAS_EXPECTED;
        if (!ladder_emit(LADDER_PREFIX ",BOOT,chip=%u,raw=%08" PRIx32 ",expected=%08" PRIx32 ",match=%u\n",
                         k_chips[i], boot[i], RAS_EXPECTED, boot[i] == RAS_EXPECTED ? 1u : 0u))
            ladder_fail("boot_record_framing");
    }
    if (!boot_ok)
        ladder_fail("initial_four_selector_boot_readback_failed");
    for (unsigned i = 0; i < 4; ++i)
        g_ras_boot[k_chips[i]] = boot[i];
    g_ras_known = true;
    sc64aux_set_reboot_hook(ladder_restore_raw);
    t64_crash_recovery_set_pre_crash_hook(ladder_exception_cleanup);

    uint32_t candidate_fields[NFIELD] = { 1u, 7u, 10u, 4u };
    candidate_fields[F_SENSE] = 8u;
    uint32_t candidate_raw = ras_make(candidate_fields);
    if (!ladder_emit(LADDER_PREFIX ",ADDR,layout=chip0_preflight,pass=1,"
                     "heap_top=%08" PRIx32 ",stack=%08" PRIx32 ",text_end=%08" PRIx32
                     ",data_end=%08" PRIx32 ",bss_end=%08" PRIx32 "\n",
                     (uint32_t)((uintptr_t)__heap_top & 0x1FFFFFFFu),
                     (uint32_t)(current_sp() & 0x1FFFFFFFu),
                     (uint32_t)((uintptr_t)__text_end & 0x1FFFFFFFu),
                     (uint32_t)((uintptr_t)__data_end & 0x1FFFFFFFu),
                     (uint32_t)((uintptr_t)__bss_end & 0x1FFFFFFFu)))
        ladder_fail("addr_record_framing");
    if (!ladder_emit(LADDER_PREFIX ",CANARY,stage=before,code_crc=%08" PRIx32
                     ",island_pass=1\n", ladder_text_crc()))
        ladder_fail("canary_record_framing");
    if (!ladder_emit(LADDER_PREFIX ",TRY,profile=pak_slow_control,selector=4,ras=%08" PRIx32 "\n",
                     candidate_raw))
        ladder_fail("try_record_framing");

    ladder_write_started = true;
    bool write_ok = ras_write(4u, candidate_raw);
    uint32_t rb[4];
    bool candidate_readback_ok = true;
    for (unsigned i = 0; i < 4; ++i) {
        rb[i] = rdram_reg_read(k_chips[i], REG_RAS);
        uint32_t expected = (i == 2 || i == 3) ? candidate_raw : RAS_EXPECTED;
        candidate_readback_ok = candidate_readback_ok && rb[i] == expected;
    }
    if (!write_ok || !candidate_readback_ok)
        ladder_fail("candidate_selector_readback_failed");
    if (!ladder_emit(LADDER_PREFIX ",CANDIDATE_READBACK,pass=1,readbacks=%08" PRIx32 ":%08" PRIx32
                     ":%08" PRIx32 ":%08" PRIx32 "\n", rb[0], rb[1], rb[2], rb[3]))
        ladder_fail("candidate_readback_record_framing");

    uint32_t pak_wrong = 0, pak_first = 0;
    if (!pak_slow_check(&pak_wrong, &pak_first))
        ladder_fail("single_short_window_timeout");
    /* The only candidate exposure ends here; restore before formatting outcome data. */
    if (!ladder_restore_and_readback())
        ladder_fail("pak_restore_or_four_selector_readback_failed");
    bool canary_ok = island_canary_check();
    if (!ladder_emit(LADDER_PREFIX ",CANARY,stage=after_restore,island_pass=%u\n",
                     canary_ok ? 1u : 0u))
        ladder_fail("canary_record_framing");
    if (!ladder_emit(LADDER_PREFIX ",POSITIVE_CONTROL,region=pak,words=%u,wrong=%" PRIu32
                     ",first=%08" PRIx32 ",expected_nonzero=1\n",
                     LADDER_CHECK_WORDS, pak_wrong, pak_first))
        ladder_fail("positive_control_record_framing");
    if (!canary_ok)
        ladder_fail("chip0_canary_or_island_changed");
    if (!pak_wrong)
        ladder_fail("pak_positive_control_did_not_corrupt_data");
    for (unsigned i = 0; i < 4; ++i)
        if (!ladder_emit(LADDER_PREFIX ",FINAL,chip=%u,raw=%08" PRIx32 ",boot=%08" PRIx32 ",match=%u\n",
                         k_chips[i], rdram_reg_read(k_chips[i], REG_RAS), RAS_EXPECTED,
                         rdram_reg_read(k_chips[i], REG_RAS) == RAS_EXPECTED ? 1u : 0u))
            ladder_fail("final_record_framing");
    ladder_done("passed");
    ladder_wait_for_host();
}
#endif

static bool refresh_fields_match(uint32_t raw, unsigned field, unsigned value, uint32_t boot)
{
    uint32_t mask = field == 0 ? LADDER_REFRESH_CLEAN_MASK : LADDER_REFRESH_DIRTY_MASK;
    uint32_t shift = field == 0 ? 0u : 8u;
    uint32_t other = field == 0 ? LADDER_REFRESH_DIRTY_MASK : LADDER_REFRESH_CLEAN_MASK;
    return ((raw & mask) >> shift) == value && (raw & other) == (boot & other) &&
           (raw & ~(mask | LADDER_REFRESH_MASK)) == (boot & ~(mask | LADDER_REFRESH_MASK));
}

#if T64_LADDER_KIND == LADDER_RI_REFRESH
static int run_ri_refresh_probe(void)
{
    bool usb = false;
    volatile uint32_t stack_canary[LADDER_STACK_CANARY_WORDS];
    if (!confine_runtime_to_island())
        return 2;
    usb = debug_init_usblog();
    sc64aux_init(NULL);
    VI_CONTROL_REG = 0;
    wait_ms(3000);
    crc_init();
    ladder_out_crc = UINT32_C(0); /* crc_update complements on entry and exit: start at 0 for a standard CRC-32 */
    ladder_out_lines = 0;
    uint32_t mem = (uint32_t)get_memory_size();
    if (!ladder_emit(LADDER_PREFIX ",START,rom=%s,build_id=%s,profile=ri_refresh,usb_log=%u,"
                     "artifact_evidence=HOST,artifact_cleanliness=UNCLEAN,residuals=no_physical_execution|"
                     "no_new_PHYS_integrity_or_timing_observation|no_EMU_or_SIM_execution|"
                     "no_throughput_claim|no_independent_review\n",
                     LADDER_MARKER, T64_RAS_BUILD_ID, usb ? 1u : 0u))
        ladder_fail("start_record_framing");
    if (mem != 8u * MIB)
        ladder_fail("expansion_pak_required");
    if ((MI_VERSION_REG & 0xFFu) == 1u)
        ladder_fail("mi_version_1_unsupported");

    uint32_t boot = RI_REFRESH_REG;
    ladder_refresh_boot = boot;
    ladder_refresh_known = true;
    unsigned boot_clean = boot & 0xFFu;
    unsigned boot_dirty = (boot >> 8) & 0xFFu;
    const char *field_name = T64_RI_REFRESH_FIELD == 0 ? "clean" : "dirty";
    unsigned shift = T64_RI_REFRESH_FIELD == 0 ? 0u : 8u;
    uint32_t field_mask = T64_RI_REFRESH_FIELD == 0 ? LADDER_REFRESH_CLEAN_MASK : LADDER_REFRESH_DIRTY_MASK;
    uint32_t candidate = 0;
    ladder_code_crc = ladder_text_crc();
    for (unsigned i = 0; i < LADDER_STACK_CANARY_WORDS; ++i)
        stack_canary[i] = UINT32_C(0x53AC0000) ^ (i * UINT32_C(0x01010101));
    island_canary_init();

    if (!ladder_emit(LADDER_PREFIX ",META,schema=t64_rdram_timing_ladder_v1,field=%s,value=%u,"
                     "boot_clean=%u,boot_dirty=%u,boot_raw=%08" PRIx32
                     ",mask=00010000,global=1,chips=0/2/4/6,dwell_ms=1000/10000/60000,reps=7,"
                     "count_hz=%u,metrics=row_hit/row_miss/sequential_fill/pi64k/sp64k/pi_sp_concurrent/pi_tail8k\n",
                     field_name, T64_RI_REFRESH_VALUE, boot_clean, boot_dirty, boot, COUNT_HZ))
        ladder_fail("meta_record_framing");
    if (boot_clean != 52u || boot_dirty != 54u)
        ladder_fail("boot_refresh_fields_not_52_54");
    if (!ladder_emit(LADDER_PREFIX ",REGISTER,phase=boot,raw=%08" PRIx32 ",clean=%u,dirty=%u,bank16=%u\n",
                     boot, boot_clean, boot_dirty, (boot & LADDER_REFRESH_MASK) ? 1u : 0u))
        ladder_fail("boot_register_record_framing");
    if (!confine_runtime_to_island())
        ladder_fail("runtime_state_outside_chip0_island");
    sc64aux_set_reboot_hook(ladder_restore_raw);
    t64_crash_recovery_set_pre_crash_hook(ladder_exception_cleanup);
    if (!ladder_emit(LADDER_PREFIX ",ADDR,layout=chip0_preflight,pass=1,heap_top=%08" PRIx32
                     ",stack=%08" PRIx32 ",text_end=%08" PRIx32 ",data_end=%08" PRIx32
                     ",bss_end=%08" PRIx32 "\n", (uint32_t)((uintptr_t)__heap_top & 0x1FFFFFFFu),
                     (uint32_t)(current_sp() & 0x1FFFFFFFu),
                     (uint32_t)((uintptr_t)__text_end & 0x1FFFFFFFu),
                     (uint32_t)((uintptr_t)__data_end & 0x1FFFFFFFu),
                     (uint32_t)((uintptr_t)__bss_end & 0x1FFFFFFFu)))
        ladder_fail("addr_record_framing");

    if (dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS)
        ladder_fail("dfs_init");
    uint32_t asset = dfs_rom_addr(PI_ASSET);
    if (!asset)
        ladder_fail("pi_asset_missing");
    g_pi_src = asset + ((0x10000u - (asset & 0xFFFFu)) & 0xFFFFu);
    /* pi_dma_timed()/pi_sp_timed() compare against g_pi_ref_crc; without this it stays 0 and the
     * first boot control panel fails. Both chips must agree. Do NOT use the CRC helper from main.c here: in a
     * read-only build it rewrites the PI domain-1 timing and restores it from a boot snapshot that only
     * main.c's own entry point captures (zeros here), and the next USB record then hangs the guest. */
    uint32_t pi_ref_c2 = 0, pi_ref_c4 = 0;
    if (!ladder_pi_ref_crc(2u * MIB + 0x0E0000u, &pi_ref_c2) ||
        !ladder_pi_ref_crc(4u * MIB + 0x0E0000u, &pi_ref_c4) || pi_ref_c2 != pi_ref_c4)
        ladder_fail("pi_reference_mismatch");
    g_pi_ref_crc = pi_ref_c2;

    const uint32_t seed = UINT32_C(0xCC521054);
    ladder_fill_all(seed);
    if (!ladder_check_all("boot", seed) || !ladder_canaries_check(stack_canary, "boot"))
        ladder_fail("boot_integrity_or_canary_mismatch");
    if (!ladder_timing_panel("boot", 2u * MIB))
        ladder_fail("boot_control_timeout_or_dma_error");

    /* Refill after timing DMA and verify immediately before the global write. */
    ladder_fill_all(seed);
    if (!ladder_check_all("pre_candidate", seed) || !ladder_canaries_check(stack_canary, "pre_candidate"))
        ladder_fail("pre_candidate_integrity_or_canary_mismatch");
    ladder_write_started = true; /* changes from the boot snapshot now trigger restore on failure */
    uint32_t before_write = RI_REFRESH_REG;
    if ((before_write & ~LADDER_REFRESH_MASK) != (boot & ~LADDER_REFRESH_MASK))
        ladder_fail("nonvolatile_refresh_state_changed_before_write");
    candidate = (before_write & ~field_mask) | ((uint32_t)T64_RI_REFRESH_VALUE << shift);
    if (!refresh_fields_match(candidate, T64_RI_REFRESH_FIELD, T64_RI_REFRESH_VALUE, boot))
        ladder_fail("candidate_does_not_preserve_other_fields");
    if (!ladder_emit(LADDER_PREFIX ",TRY,field=%s,value=%u,boot_raw=%08" PRIx32
                     ",before_raw=%08" PRIx32 ",candidate_raw=%08" PRIx32 "\n",
                     field_name, T64_RI_REFRESH_VALUE, boot, before_write, candidate))
        ladder_fail("try_record_framing");
    RI_REFRESH_REG = candidate;
    uint32_t after_write = RI_REFRESH_REG;
    bool candidate_ok = refresh_fields_match(after_write, T64_RI_REFRESH_FIELD, T64_RI_REFRESH_VALUE, boot);
    if (!candidate_ok)
        ladder_fail("candidate_refresh_readback_or_other_bit_changed");
    if (!ladder_emit(LADDER_PREFIX ",REGISTER,phase=candidate,raw=%08" PRIx32 ",expected_raw=%08" PRIx32
                     ",masked_match=1,bank16=%u\n", after_write, candidate,
                     ((after_write ^ candidate) & LADDER_REFRESH_MASK) ? 1u : 0u))
        ladder_fail("candidate_register_record_framing");

    static const uint32_t dwell_ms[3] = { 1000u, 9000u, 50000u };
    static const char *const dwell_tag[3] = { "1s", "10s", "60s" };
    uint32_t elapsed_ms = 0;
    for (unsigned d = 0; d < 3; ++d) {
        uint32_t interval = dwell_ms[d];
        if (interval < elapsed_ms)
            ladder_fail("dwell_order_invalid");
        if (!ladder_wait_dwell(interval))
            ladder_fail("dwell_timeout");
        elapsed_ms += interval;
        if (!ladder_check_all(dwell_tag[d], seed))
            ladder_fail(ladder_check_timeout ? "integrity_check_timeout" : "candidate_integrity_mismatch");
        if (!ladder_canaries_check(stack_canary, dwell_tag[d]))
            ladder_fail("code_stack_or_island_canary_changed");
        uint32_t current = RI_REFRESH_REG;
        bool register_match = refresh_fields_match(current, T64_RI_REFRESH_FIELD,
                                                   T64_RI_REFRESH_VALUE, boot);
        if (!register_match)
            ladder_fail("non_target_refresh_bit_changed");
        if (!ladder_emit(LADDER_PREFIX ",DWELL,at=%s,elapsed_ms=%u,raw=%08" PRIx32
                         ",bank16=%u,other_bits_match=1,pass=1\n", dwell_tag[d], elapsed_ms, current,
                         ((current ^ boot) & LADDER_REFRESH_MASK) ? 1u : 0u))
            ladder_fail("dwell_record_framing");
    }

    if (!ladder_timing_panel("candidate", 2u * MIB))
        ladder_fail("candidate_timing_timeout_or_dma_error");
    if (!ladder_restore_and_readback())
        ladder_fail("boot_refresh_restore_or_readback_failed");
    uint32_t after_restore = RI_REFRESH_REG;
    if ((after_restore & ~LADDER_REFRESH_MASK) != (boot & ~LADDER_REFRESH_MASK))
        ladder_fail("restored_refresh_readback_failed");
    if (!ladder_emit(LADDER_PREFIX ",REGISTER,phase=final,raw=%08" PRIx32 ",boot_raw=%08" PRIx32
                     ",masked_match=1,bank16=%u\n", after_restore, boot,
                     ((after_restore ^ boot) & LADDER_REFRESH_MASK) ? 1u : 0u))
        ladder_fail("final_register_record_framing");
    if (!ladder_check_all("restored", seed) || !ladder_canaries_check(stack_canary, "restored"))
        ladder_fail("restored_integrity_or_canary_mismatch");
    ladder_done("passed");
    ladder_wait_for_host();
}
#endif


#if T64_LADDER_KIND == LADDER_CHIP2_TIGHT
static int run_chip2_tight(void)
{
    bool usb = false;
    volatile uint32_t stack_canary[LADDER_STACK_CANARY_WORDS];
    if (!confine_runtime_to_island())
        return 2;
    usb = debug_init_usblog();
    sc64aux_init(NULL);
    VI_CONTROL_REG = 0;
    wait_ms(3000);
    crc_init();
    ladder_out_crc = UINT32_C(0);
    ladder_out_lines = 0;
    uint32_t mem = (uint32_t)get_memory_size();
    if (!ladder_emit(LADDER_PREFIX ",START,rom=%s,build_id=%s,profile=chip2_tight,usb_log=%u,"
                     "artifact_evidence=HOST,artifact_cleanliness=UNCLEAN,residuals=no_physical_execution|"
                     "no_new_PHYS_integrity_or_timing_observation|no_EMU_or_SIM_execution|"
                     "no_throughput_claim|no_independent_review\n",
                     LADDER_MARKER, T64_RAS_BUILD_ID, usb ? 1u : 0u))
        ladder_fail("start_record_framing");
    if (mem != 8u * MIB)
        ladder_fail("expansion_pak_required");
    if ((MI_VERSION_REG & 0xFFu) == 1u)
        ladder_fail("mi_version_1_unsupported");

    ladder_code_crc = ladder_text_crc();
    for (unsigned i = 0; i < LADDER_STACK_CANARY_WORDS; ++i)
        stack_canary[i] = UINT32_C(0x53AC0000) ^ (i * UINT32_C(0x01010101));
    island_canary_init();

    if (!ladder_emit(LADDER_PREFIX ",META,schema=t64_rdram_timing_ladder_v1,boot=1/7/10/4,"
                     "candidate=1/1/1/1,selector=2,coupled=2,check_words=131072,count_hz=%u,"
                     "dwell_ms=0,reps=7,metrics=row_hit/row_miss/sequential_fill/pi64k/sp64k/pi_sp_concurrent/pi_tail8k\n",
                     COUNT_HZ))
        ladder_fail("meta_record_framing");

    uint32_t boot[4];
    bool boot_ok = true;
    for (unsigned i = 0; i < 4; ++i) {
        boot[i] = rdram_reg_read(k_chips[i], REG_RAS);
        boot_ok = boot_ok && boot[i] == RAS_EXPECTED;
        if (!ladder_emit(LADDER_PREFIX ",BOOT,chip=%u,raw=%08" PRIx32 ",expected=%08" PRIx32 ",match=%u\n",
                         k_chips[i], boot[i], RAS_EXPECTED, boot[i] == RAS_EXPECTED ? 1u : 0u))
            ladder_fail("boot_record_framing");
    }
    if (!boot_ok)
        ladder_fail("initial_four_selector_boot_readback_failed");
    for (unsigned i = 0; i < 4; ++i)
        g_ras_boot[k_chips[i]] = boot[i];
    g_ras_known = true;
    sc64aux_set_reboot_hook(ladder_restore_raw);
    t64_crash_recovery_set_pre_crash_hook(ladder_exception_cleanup);

    if (!ladder_emit(LADDER_PREFIX ",ADDR,layout=chip0_preflight,pass=1,heap_top=%08" PRIx32
                     ",stack=%08" PRIx32 ",text_end=%08" PRIx32 ",data_end=%08" PRIx32
                     ",bss_end=%08" PRIx32 "\n",
                     (uint32_t)((uintptr_t)__heap_top & 0x1FFFFFFFu),
                     (uint32_t)(current_sp() & 0x1FFFFFFFu),
                     (uint32_t)((uintptr_t)__text_end & 0x1FFFFFFFu),
                     (uint32_t)((uintptr_t)__data_end & 0x1FFFFFFFu),
                     (uint32_t)((uintptr_t)__bss_end & 0x1FFFFFFFu)))
        ladder_fail("addr_record_framing");
    if (!ladder_emit(LADDER_PREFIX ",CANARY,stage=before,code_crc=%08" PRIx32
                     ",code_match=1,stack_pass=1,island_pass=1\n", ladder_code_crc))
        ladder_fail("canary_record_framing");

    if (!confine_runtime_to_island())
        ladder_fail("runtime_state_outside_chip0_island");
    if (dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS)
        ladder_fail("dfs_init");
    uint32_t asset = dfs_rom_addr(PI_ASSET);
    if (!asset)
        ladder_fail("pi_asset_missing");
    g_pi_src = asset + ((0x10000u - (asset & 0xFFFFu)) & 0xFFFFu);
    uint32_t pi_ref_c2 = 0, pi_ref_c4 = 0;
    if (!ladder_pi_ref_crc(2u * MIB + 0x0E0000u, &pi_ref_c2) ||
        !ladder_pi_ref_crc(4u * MIB + 0x0E0000u, &pi_ref_c4) || pi_ref_c2 != pi_ref_c4)
        ladder_fail("pi_reference_mismatch");
    g_pi_ref_crc = pi_ref_c2;

    const uint32_t seed_boot = UINT32_C(0xC2C20261);
    ladder_fill_all(seed_boot);
    if (!ladder_check_all("boot", seed_boot) || !ladder_canaries_check(stack_canary, "boot"))
        ladder_fail("boot_integrity_or_canary_mismatch");
    if (!ladder_timing_panel("boot", 2u * MIB))
        ladder_fail("boot_control_timeout_or_dma_error");

    /* Refill after the timing DMA and verify immediately before the write. */
    ladder_fill_all(seed_boot);
    if (!ladder_check_all("pre_candidate", seed_boot) ||
        !ladder_canaries_check(stack_canary, "pre_candidate"))
        ladder_fail("pre_candidate_integrity_or_canary_mismatch");

    uint32_t fields[NFIELD] = { 1u, 1u, 1u, 1u };
    uint32_t candidate_raw = ras_make(fields);
    if (!ladder_emit(LADDER_PREFIX ",TRY,profile=chip2_tight,selector=2,ras=%08" PRIx32 "\n",
                     candidate_raw))
        ladder_fail("try_record_framing");
    ladder_write_started = true;
    bool write_ok = ras_write(2u, candidate_raw);
    uint32_t rb[4];
    bool candidate_readback_ok = true;
    for (unsigned i = 0; i < 4; ++i) {
        rb[i] = rdram_reg_read(k_chips[i], REG_RAS);
        uint32_t expected = (i == 1) ? candidate_raw : RAS_EXPECTED;
        candidate_readback_ok = candidate_readback_ok && rb[i] == expected;
    }
    if (!write_ok || !candidate_readback_ok)
        ladder_fail("candidate_selector_readback_failed");
    if (!ladder_emit(LADDER_PREFIX ",CANDIDATE_READBACK,pass=1,readbacks=%08" PRIx32 ":%08" PRIx32
                     ":%08" PRIx32 ":%08" PRIx32 "\n", rb[0], rb[1], rb[2], rb[3]))
        ladder_fail("candidate_readback_record_framing");

    const uint32_t seed_candidate = UINT32_C(0xC2C20262);
    ladder_fill_all(seed_candidate);
    if (!ladder_check_all("candidate", seed_candidate) ||
        !ladder_canaries_check(stack_canary, "candidate"))
        ladder_fail("candidate_integrity_or_canary_mismatch");
    if (!ladder_timing_panel("candidate", 2u * MIB))
        ladder_fail("candidate_timing_timeout_or_dma_error");

    if (!ladder_restore_and_readback())
        ladder_fail("chip2_restore_or_four_selector_readback_failed");
    if (!ladder_canaries_check(stack_canary, "after_restore"))
        ladder_fail("island_changed_after_restore");

    const uint32_t seed_restored = UINT32_C(0xC2C20263);
    ladder_fill_all(seed_restored);
    if (!ladder_check_all("restored", seed_restored) ||
        !ladder_canaries_check(stack_canary, "restored"))
        ladder_fail("restored_integrity_or_canary_mismatch");
    if (!ladder_timing_panel("restored", 2u * MIB))
        ladder_fail("restored_timing_timeout_or_dma_error");

    for (unsigned i = 0; i < 4; ++i) {
        uint32_t now = rdram_reg_read(k_chips[i], REG_RAS);
        if (!ladder_emit(LADDER_PREFIX ",FINAL,chip=%u,raw=%08" PRIx32 ",boot=%08" PRIx32 ",match=%u\n",
                         k_chips[i], now, RAS_EXPECTED, now == RAS_EXPECTED ? 1u : 0u))
            ladder_fail("final_record_framing");
    }
    ladder_done("passed");
    ladder_wait_for_host();
}
#endif

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("rdram_ras_probe", "");
#if T64_LADDER_KIND == LADDER_PAK_SLOW
    return run_pak_slow_control();
#elif T64_LADDER_KIND == LADDER_RI_REFRESH
    return run_ri_refresh_probe();
#elif T64_LADDER_KIND == LADDER_CHIP2_TIGHT
    return run_chip2_tight();
#else
#error "Select exactly one timing-ladder probe profile"
#endif
}
