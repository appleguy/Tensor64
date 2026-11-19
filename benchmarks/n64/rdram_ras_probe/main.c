/*
 * R-P3: per-device RDRAM RAS_INTERVAL descent (onboard chip 2 vs Expansion Pak chip 4).
 *
 * Owner 2026-10-21: "first want to find the most aggressive timings for it (on both Expansion Pak and onboard)".
 * RAS_INTERVAL (RDRAM register 6) packs four 5-bit, bit-reversed fields: row precharge, row sense, implicit
 * restore, explicit restore (libdragon boot/rdram.c RDRAM_REG_RASINTERVAL_MAKE; NEC parts get 1/7/10/4, read
 * back as 040a1c10 on all four chips in B-P1, 2026-10-20).
 *
 * Safety: t64_stack_entry is the ELF entry, initializes $sp to __stack at 0x801F0000, then jumps to libdragon's
 * _start before constructors or main execute. libdragon's _start itself does not initialize $sp. The first main
 * statement installs crash recovery; the next step checks and caps libdragon's heap below physical 512 KiB.
 * Write-enabled images are compile-restricted to one Pak sense-field candidate and do the boot control, runtime
 * isolation check, candidate and restoration in one bounded console session.
 * Pak selectors 4+6 are coupled on the measured cart, so a Pak write can only target that combined domain.
 * Warm/AUX reboot can preserve RAS timing, so write builds restore the measured IPL3 value before target access.
 *
 * Timing: CP0 Count (46.875 MHz), interrupts disabled around timed regions, VI blanked first. Candidate TRY lines
 * precede each trial setting; restore and verification records follow the restoration path.
 *
 * v2 (after v1 capture 20261021-135714): v1 gated ISO on clean data, but sense 7->8 on chip 2 corrupted 131068 of
 * 131072 words. n64brew (RDRAM_Interface, Bank Status Tracking): the RI has no retry logic and resends a missed
 * request after a hardwired wait, so a slower device timing is NACKed and reads garbage. v2 gates ISO on register
 * isolation only, records the data result and RI_ERROR, proves recovery at boot timing, and probes boot+1 on every
 * field (SLOW_*) on both chips before the descent.
 *
 * v3 (after v2 capture 20261021-140427): chip 2 done (tighter values bit-exact down to 1/1/1/1, miss latency unchanged,
 * every slower value corrupts). A chip 4 RAS write changed another chip's readback; B-P1 found both Pak dies report
 * DEVICE_ID 4, so the write likely also reaches chip 6. The historical v3 build placed its stack in chip 6;
 * this sprint moves the stack and all runtime state to chip 0. T64_RAS_PAK=1 builds a Pak-only ROM:
 * ISO uses a TIGHTER value (data-safe per chip 2) and prints every chip's readback, chip 6 is exempt from the
 * isolation gate (reported instead), no SLOW phase, and the descent stops at 1.
 */
#include <libdragon.h>

#include <inttypes.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "record_format.h"
#include "../common/t64_status.h"

#ifndef T64_RAS_BUILD_ID
#define T64_RAS_BUILD_ID "unbuilt"
#endif
#ifndef T64_RAS_READ_ONLY
#define T64_RAS_READ_ONLY 1
#endif
#ifndef T64_RAS_SINGLE_CANDIDATE
#define T64_RAS_SINGLE_CANDIDATE 0
#endif
#ifndef T64_RAS_FIELD
#define T64_RAS_FIELD F_SENSE
#endif
#ifndef T64_RAS_VALUE
#define T64_RAS_VALUE 2
#endif
#define ROM_ID "t64_rdram_ras_probe_v6"
#define AUX_REBOOT_ALT UINT32_C(0x54365242)
#define COUNT_HZ 46875000u

#define KSEG1(phys) ((uintptr_t)(0xA0000000u | (uint32_t)(phys)))
#define KSEG0(phys) ((uintptr_t)(0x80000000u | (uint32_t)(phys)))
#define V32(a) (*(volatile uint32_t *)(uintptr_t)(a))

#define SP_MEM_ADDR_REG V32(0xA4040000u)
#define SP_DRAM_ADDR_REG V32(0xA4040004u)
#define SP_RD_LEN_REG V32(0xA4040008u)
#define SP_STATUS_REG V32(0xA4040010u)
#define SP_DMEM_BASE 0xA4000000u
#define MI_MODE_REG V32(0xA4300000u)
#define MI_VERSION_REG V32(0xA4300004u)
#define VI_CONTROL_REG V32(0xA4400000u)
#define PI_DRAM_REG V32(0xA4600000u)
#define PI_CART_REG V32(0xA4600004u)
#define PI_WR_LEN_REG V32(0xA460000Cu)
#define PI_STATUS_REG V32(0xA4600010u)
#define PI_LAT_REG V32(0xA4600014u)
#define PI_PWD_REG V32(0xA4600018u)
#define PI_PGS_REG V32(0xA460001Cu)
#define PI_RLS_REG V32(0xA4600020u)
#define RI_SELECT_REG V32(0xA470000Cu)
#define RI_REFRESH_REG V32(0xA4700010u)
#define RI_LATENCY_REG V32(0xA4700014u)
#define RI_ERROR_REG V32(0xA4700018u)
#define SP_BUSY_MASK 0xCu
#define PI_BUSY_MASK 3u
#define PI_ERROR_MASK 4u

#define REG_DELAY 2u
#define REG_RAS 6u
#define REG_MIN 7u
#define REG_MANUF 9u
#define RAS_EXPECTED UINT32_C(0x040a1c10) /* B-P1 MEASURED-PHYS on all four chips of this console */
#define MANUF_NEC 0x5u

#define MIB (1024u * 1024u)
#define ISLAND_HEAP_LIMIT 0x00080000u
#define ISLAND_STACK_LIMIT 0x00200000u
#define ISLAND_STACK_FLOOR 0x00080000u
#define ISLAND_CANARY_WORDS 64u
#define PAGE 2048u
#define PI_BYTES 65536u
#define PI_ASSET "ras_pi.bin"
#define PI_ASSET_BYTES (2u * PI_BYTES)
#define NWIN 64u            /* fast verify: 32 rows per bank, one 2 KiB page each */
#define REPS_FAST 3u
#define REPS_FULL 7u
#define DWELL_MS 3000u
#define MAX_COMBO_TRIES 4u

enum { F_PRE = 0, F_SENSE, F_IREST, F_EREST, NFIELD };
#if T64_RAS_READ_ONLY || !T64_RAS_SINGLE_CANDIDATE
static const char *const k_field[NFIELD] = { "precharge", "sense", "imp_restore", "exp_restore" };
static const unsigned k_sweep_order[NFIELD] = { F_SENSE, F_IREST, F_EREST, F_PRE };
#endif
static const unsigned k_chips[4] = { 0, 2, 4, 6 };
#ifndef T64_RAS_PAK
#define T64_RAS_PAK 0
#endif
#if T64_RAS_PAK
static const unsigned k_duts[] = { 4 };
#define STEP_FLOOR 1
#else
static const unsigned k_duts[] = { 2, 4 };
#define STEP_FLOOR 0
#endif
#define NDUT (sizeof(k_duts) / sizeof(k_duts[0]))

#if !T64_RAS_READ_ONLY && (!T64_RAS_PAK || !T64_RAS_SINGLE_CANDIDATE || T64_RAS_FIELD != 3 || T64_RAS_VALUE != 2)
#error "write-enabled builds are restricted to the single Pak explicit-restore 4-to-2 candidate"
#endif

static uint32_t g_ras_boot[8];
static bool g_ras_known; /* g_ras_boot valid: only then may anything be written back */
static uint32_t g_dom1_boot[4];
static uint32_t g_crc_table[256];
static uint32_t g_out_crc;
static unsigned g_out_lines;
static uint32_t g_pi_src, g_pi_ref_crc;
static uint32_t g_pi_status_last, g_sp_status_last;
static bool g_failed;
static volatile uint32_t g_sink;
static uint8_t g_ovh_buf[4096] __attribute__((aligned(64)));
static uintptr_t g_win[NWIN];
static uint32_t g_island_canary[ISLAND_CANARY_WORDS] __attribute__((aligned(64)));

/* libdragon's sbrk() initializes this pointer to almost all remaining RDRAM. */
extern char *__heap_top;
extern char __stack[];
extern char __data_end[];
extern char __text_end[];
extern char __bss_end[];

static uintptr_t current_sp(void)
{
    uintptr_t sp;
    __asm__ volatile("move %0, $sp" : "=r"(sp));
    return sp;
}

static bool confine_runtime_to_island(void)
{
    uintptr_t heap_end_raw = (uintptr_t)sbrk(0);
    uintptr_t heap_top_raw = (uintptr_t)__heap_top;
    uintptr_t stack_raw = current_sp();
    uintptr_t text_end_raw = (uintptr_t)__text_end;
    uintptr_t data_end_raw = (uintptr_t)__data_end;
    uintptr_t bss_end_raw = (uintptr_t)__bss_end;
    uintptr_t stack_base_raw = (uintptr_t)__stack;
    uintptr_t ovh_buf_raw = (uintptr_t)g_ovh_buf;
    uintptr_t win_raw = (uintptr_t)g_win;
    uintptr_t canary_raw = (uintptr_t)g_island_canary;
    uintptr_t heap_end = heap_end_raw & 0x1FFFFFFFu;
    uintptr_t stack = stack_raw & 0x1FFFFFFFu;
    uintptr_t text_end = text_end_raw & 0x1FFFFFFFu;
    uintptr_t data_end = data_end_raw & 0x1FFFFFFFu;
    uintptr_t bss_end = bss_end_raw & 0x1FFFFFFFu;
    uintptr_t stack_base = stack_base_raw & 0x1FFFFFFFu;
    uintptr_t ovh_buf = ovh_buf_raw & 0x1FFFFFFFu;
    uintptr_t win = win_raw & 0x1FFFFFFFu;
    uintptr_t canary = canary_raw & 0x1FFFFFFFu;
    bool buffers_ok = ovh_buf + sizeof(g_ovh_buf) <= ISLAND_HEAP_LIMIT &&
                      win + sizeof(g_win) <= ISLAND_HEAP_LIMIT &&
                      canary + sizeof(g_island_canary) <= ISLAND_HEAP_LIMIT;
    bool layout_ok = text_end < ISLAND_HEAP_LIMIT && data_end < ISLAND_HEAP_LIMIT &&
                     bss_end < ISLAND_HEAP_LIMIT && heap_end < ISLAND_HEAP_LIMIT &&
                     stack >= ISLAND_STACK_FLOOR && stack < ISLAND_STACK_LIMIT &&
                     stack_base >= ISLAND_STACK_FLOOR && stack_base < ISLAND_STACK_LIMIT && buffers_ok;

    debugf("RDRAM_BOOTSTRAP,ADDR,heap_end_raw=%08" PRIx32 ",heap_end=%08" PRIx32
           ",heap_top_raw=%08" PRIx32 ",stack_raw=%08" PRIx32 ",stack=%08" PRIx32
           ",stack_base=%08" PRIx32 ",text_end=%08" PRIx32 ",data_end=%08" PRIx32 ",bss_end=%08" PRIx32
           ",ovh_buf=%08" PRIx32 ",win=%08" PRIx32 ",canary=%08" PRIx32 ",buffers_ok=%u,layout_ok=%u\n",
           (uint32_t)heap_end_raw, (uint32_t)heap_end, (uint32_t)heap_top_raw, (uint32_t)stack_raw,
           (uint32_t)stack, (uint32_t)stack_base, (uint32_t)text_end, (uint32_t)data_end, (uint32_t)bss_end,
           (uint32_t)ovh_buf, (uint32_t)win, (uint32_t)canary, buffers_ok ? 1u : 0u, layout_ok ? 1u : 0u);

    if (!layout_ok)
        return false;

    __heap_top = (char *)KSEG0(ISLAND_HEAP_LIMIT);
    uintptr_t heap_top = (uintptr_t)__heap_top & 0x1FFFFFFFu;
    bool capped = heap_top == ISLAND_HEAP_LIMIT;
    debugf("RDRAM_BOOTSTRAP,HEAP_CAP,heap_top=%08" PRIx32 ",ok=%u\n", (uint32_t)heap_top,
           capped ? 1u : 0u);
    return capped;
}

static void island_canary_init(void)
{
    for (unsigned i = 0; i < ISLAND_CANARY_WORDS; ++i)
        g_island_canary[i] = UINT32_C(0xC64A0000) ^ (i * UINT32_C(0x01010101));
    data_cache_hit_writeback_invalidate(g_island_canary, sizeof(g_island_canary));
}

static bool island_canary_check(void)
{
    data_cache_hit_invalidate(g_island_canary, sizeof(g_island_canary));
    for (unsigned i = 0; i < ISLAND_CANARY_WORDS; ++i)
        if (g_island_canary[i] != (UINT32_C(0xC64A0000) ^ (i * UINT32_C(0x01010101))))
            return false;
    return true;
}

/* ---- helpers ---- */
static uint32_t bswap32(uint32_t v)
{
    return (v >> 24) | ((v >> 8) & 0xFF00u) | ((v << 8) & 0xFF0000u) | (v << 24);
}

static uint32_t bitswap5(uint32_t x)
{
    return ((x & 1u) << 4) | ((x & 2u) << 2) | (x & 4u) | ((x & 8u) >> 2) | ((x & 16u) >> 4);
}

static uint32_t ras_make(const uint32_t f[NFIELD])
{
    return bitswap5(f[F_PRE]) | (bitswap5(f[F_SENSE]) << 8) | (bitswap5(f[F_IREST]) << 16) |
           (bitswap5(f[F_EREST]) << 24);
}

static void ras_split(uint32_t logical, uint32_t f[NFIELD])
{
    for (unsigned i = 0; i < NFIELD; ++i)
        f[i] = bitswap5((logical >> (8u * i)) & 0x1Fu);
}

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

/* Every result line goes into the DONE CRC so the host can prove nothing was dropped. */
static void __attribute__((noreturn)) fail_and_idle(const char *why);
static void emit(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void emit(const char *fmt, ...)
{
    char line[T64_RAS_RECORD_BUFFER_SIZE];
    size_t length = 0;
    va_list ap;
    va_start(ap, fmt);
    t64_ras_record_status status = t64_ras_vformat_record(line, sizeof(line), &length, fmt, ap);
    va_end(ap);
    if (status == T64_RAS_RECORD_TOO_LONG) fail_and_idle("record_too_long");
    if (status != T64_RAS_RECORD_OK) fail_and_idle("record_format_or_framing_error");
    debugf("%s", line);
    g_out_crc = crc_update(g_out_crc, (const uint8_t *)line, length);
    ++g_out_lines;
}

/* RDRAM register access (libdragon convention: chip << 10, odd registers need MI upper mode). */
static uint32_t rdram_reg_read(unsigned chip, unsigned reg)
{
    uint32_t addr = 0xA3F00000u + ((uint32_t)chip << 10) + (reg << 2);
    disable_interrupts();
    if (reg & 1u) MI_MODE_REG = 0x2000u;
    uint32_t v = V32(addr);
    if (reg & 1u) MI_MODE_REG = 0x1000u;
    enable_interrupts();
    return bswap32(v);
}

static bool ras_write(unsigned chip, uint32_t logical)
{
    uint32_t addr = 0xA3F00000u + ((uint32_t)chip << 10) + (REG_RAS << 2);
    disable_interrupts();
    V32(addr) = bswap32(logical);
    enable_interrupts();
    return rdram_reg_read(chip, REG_RAS) == logical;
}

static bool ras_restore(unsigned chip)
{
    if (!g_ras_known || !g_ras_boot[chip])
        return false;
    for (unsigned i = 0; i < 3; ++i)
        if (ras_write(chip, g_ras_boot[chip]))
            return true;
    return false;
}

/* sc64aux_reboot() hook (also reached from the crash handler's bounded reboot): a warm reboot keeps RAS, so put
 * the devices under test back at boot timing first. Plain stores only (even register, no MI mode, no IRQ calls). */
static void ras_restore_duts_raw(void)
{
    if (!g_ras_known)
        return;
    for (unsigned i = 0; i < NDUT; ++i) {
        unsigned c = k_duts[i];
        if (g_ras_boot[c])
            V32(0xA3F00000u + ((uint32_t)c << 10) + (REG_RAS << 2)) = bswap32(g_ras_boot[c]);
    }
}

static void __attribute__((noreturn)) wait_for_host_reboot(void)
{
    debugf("T64RAS,AUX_IDLE,ready=%u,waiting_for_host_reboot=1\n", sc64aux_ready() ? 1u : 0u);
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
#if !T64_RAS_READ_ONLY
    for (unsigned i = 0; i < NDUT; ++i)
        (void)ras_restore(k_duts[i]);
#endif
    debugf("T64RAS,ERROR,%s\n", why);
    debugf("T64RAS,DONE,status=failed,lines=%u,crc32=%08" PRIx32 "\n", g_out_lines, g_out_crc);
    wait_for_host_reboot();
}

/* ---- data patterns ---- */
static uint32_t pat(unsigned p, uint32_t a, uint32_t seed)
{
    switch (p) {
    case 0: return (((a >> 2) ^ (a >> 11)) & 1u) ? 0xAAAAAAAAu : 0x55555555u;
    case 1: return a ^ seed;
    case 2: {
        uint32_t x = a * 0x9E3779B1u ^ seed;
        x ^= x >> 15; x *= 0x85EBCA77u; x ^= x >> 13;
        return x;
    }
    case 3: return UINT32_C(1) << ((a >> 2) & 31u);
    case 4: return ~(UINT32_C(1) << ((a >> 2) & 31u));
    case 5: return 0;
    case 6: return UINT32_MAX;
    default: return ~(a ^ seed);
    }
}

typedef struct {
    uint32_t mm, mm_cached, first_addr, first_exp, first_got;
} vres_t;

typedef struct {
    uint32_t s1, s10, s60;
} dwell_result_t;

static void note_bad(vres_t *r, uint32_t a, uint32_t exp, uint32_t got)
{
    if (!r->mm && !r->mm_cached) { r->first_addr = a; r->first_exp = exp; r->first_got = got; }
}

/* Row-hopping order: consecutive accesses touch a different row of the same bank, so every access is a row
 * miss (precharge + sense + restore on the device under test). */
static void verify_fast(vres_t *r, uint32_t seed)
{
    memset(r, 0, sizeof(*r));
    for (unsigned p = 0; p < 3; ++p) {
        uint32_t s = seed + p * 0x01000193u;
        for (uint32_t w = 0; w < PAGE; w += 4)
            for (unsigned k = 0; k < NWIN; ++k) {
                uint32_t a = (uint32_t)(g_win[k] + w);
                V32(KSEG1(a)) = pat(p, a, s);
            }
        for (uint32_t w = 0; w < PAGE; w += 4)
            for (unsigned k = NWIN; k-- > 0;) {
                uint32_t a = (uint32_t)(g_win[k] + w), e = pat(p, a, s), g = V32(KSEG1(a));
                if (g != e) { note_bad(r, a, e, g); ++r->mm; }
            }
    }
    /* cached path: one 16 B line fill per row, rows hopping */
    uint32_t s = seed ^ 0x5A5A0F0Fu;
    for (uint32_t w = 0; w < PAGE; w += 4)
        for (unsigned k = 0; k < NWIN; ++k) {
            uint32_t a = (uint32_t)(g_win[k] + w);
            V32(KSEG1(a)) = pat(2, a, s);
        }
    for (unsigned k = 0; k < NWIN; ++k)
        data_cache_hit_invalidate((void *)KSEG0(g_win[k]), PAGE);
    for (uint32_t w = 0; w < PAGE; w += 16)
        for (unsigned k = 0; k < NWIN; ++k)
            for (uint32_t j = 0; j < 16; j += 4) {
                uint32_t a = (uint32_t)(g_win[k] + w + j), e = pat(2, a, s), g = V32(KSEG0(a));
                if (g != e) { note_bad(r, a, e, g); ++r->mm_cached; }
            }
    for (unsigned k = 0; k < NWIN; ++k)
        data_cache_hit_invalidate((void *)KSEG0(g_win[k]), PAGE);
}

/* Whole 2 MiB device, row-hopping patterns, then refresh-only dwell checks. */
static void verify_full(uint32_t base, vres_t *r, dwell_result_t *dwell, uint32_t seed,
                        bool retention_check)
{
    memset(r, 0, sizeof(*r));
    memset(dwell, 0, sizeof(*dwell));
#if !T64_RAS_READ_ONLY && T64_RAS_SINGLE_CANDIDATE
    for (unsigned p = 0; p < 8; ++p) {
#else
    for (unsigned p = 1; p < 3; ++p) {
#endif
        uint32_t s = seed + p;
        for (uint32_t w = 0; w < PAGE; w += 4)
            for (uint32_t row = 0; row < 1024u; ++row) {
                uint32_t a = base + row * PAGE + w;
                V32(KSEG1(a)) = pat(p, a, s);
            }
        for (uint32_t w = 0; w < PAGE; w += 4)
            for (uint32_t row = 1024u; row-- > 0;) {
                uint32_t a = base + row * PAGE + w, e = pat(p, a, s), g = V32(KSEG1(a));
                if (g != e) { note_bad(r, a, e, g); ++r->mm; }
            }
    }
    uint32_t s = seed ^ 0xC3C3A5A5u;
    for (uint32_t a = base; a < base + 2u * MIB; a += 4)
        V32(KSEG1(a)) = pat(2, a, s);
    uint32_t *const misses[3] = { &dwell->s1, &dwell->s10, &dwell->s60 };
#if T64_RAS_READ_ONLY || !T64_RAS_SINGLE_CANDIDATE
    (void)retention_check;
    const uint32_t active_intervals_ms[3] = { DWELL_MS, 0u, 0u };
#else
    const uint32_t active_intervals_ms[3] = {
        retention_check ? 1000u : 0u,
        retention_check ? 10000u : 0u,
        retention_check ? 60000u : 0u,
    };
#endif
    for (unsigned i = 0; i < 3 && active_intervals_ms[i]; ++i) {
        wait_ms(active_intervals_ms[i]);
        for (uint32_t a = base; a < base + 2u * MIB; a += 4) {
            uint32_t e = pat(2, a, s), g = V32(KSEG1(a));
            if (g != e) {
                if (!r->mm && !r->mm_cached && !*misses[i]) {
                    r->first_addr = a; r->first_exp = e; r->first_got = g;
                }
                ++*misses[i];
            }
        }
    }
}

/* ---- PI DMA into the device under test (the weight-stream write path) ---- */
static bool pi_wait_idle(uint32_t timeout_ticks)
{
    uint32_t t0 = C0_COUNT();
    while (PI_STATUS_REG & PI_BUSY_MASK) {
        if ((uint32_t)(C0_COUNT() - t0) > timeout_ticks) {
            g_pi_status_last = PI_STATUS_REG;
            return false;
        }
    }
    g_pi_status_last = PI_STATUS_REG;
    return true;
}

static bool pi_dma_crc(uint32_t dest, uint32_t *crc_out)
{
    uintptr_t dc = KSEG0(dest);
    memset((void *)dc, 0, PI_BYTES);
    data_cache_hit_writeback_invalidate((void *)dc, PI_BYTES);
    if (!pi_wait_idle(COUNT_HZ)) return false;
    PI_STATUS_REG = 2u;
#if T64_RAS_READ_ONLY || !T64_RAS_SINGLE_CANDIDATE
    PI_LAT_REG = 5; PI_PWD_REG = 5; PI_PGS_REG = 15; PI_RLS_REG = 1;
#endif
    PI_DRAM_REG = dest;
    PI_CART_REG = g_pi_src & 0x1FFFFFFFu;
    PI_WR_LEN_REG = PI_BYTES - 1u;
    bool ok = pi_wait_idle(COUNT_HZ);
#if T64_RAS_READ_ONLY || !T64_RAS_SINGLE_CANDIDATE
    PI_LAT_REG = g_dom1_boot[0]; PI_PWD_REG = g_dom1_boot[1]; PI_PGS_REG = g_dom1_boot[2]; PI_RLS_REG = g_dom1_boot[3];
#endif
    data_cache_hit_invalidate((void *)dc, PI_BYTES);
    *crc_out = crc_update(0, (const uint8_t *)dc, PI_BYTES);
    data_cache_hit_invalidate((void *)dc, PI_BYTES);
    g_pi_status_last = PI_STATUS_REG;
    return ok && !(g_pi_status_last & PI_ERROR_MASK);
}

/* 0 = both DMAs (one per bank) match the reference */
static unsigned pi_check(uint32_t base)
{
    unsigned bad = 0;
    const uint32_t dst[2] = { base + 0x0E0000u, base + 0x1E0000u };
    for (unsigned i = 0; i < 2; ++i) {
        uint32_t crc = 0;
        if (!pi_dma_crc(dst[i], &crc) || crc != g_pi_ref_crc) ++bad;
    }
    return bad;
}

static bool pi_dma_timed(uint32_t dest, uint32_t *ticks)
{
    uintptr_t dc = KSEG0(dest);
    data_cache_hit_writeback_invalidate((void *)dc, PI_BYTES);
    if (!pi_wait_idle(COUNT_HZ)) return false;
    PI_STATUS_REG = 2u;
    PI_DRAM_REG = dest;
    PI_CART_REG = g_pi_src & 0x1FFFFFFFu;
    disable_interrupts();
    uint32_t t0 = C0_COUNT();
    PI_WR_LEN_REG = PI_BYTES - 1u;
    bool ok = pi_wait_idle(COUNT_HZ);
    *ticks = C0_COUNT() - t0;
    enable_interrupts();
    data_cache_hit_invalidate((void *)dc, PI_BYTES);
    uint32_t crc = crc_update(0, (const uint8_t *)dc, PI_BYTES);
    data_cache_hit_invalidate((void *)dc, PI_BYTES);
    g_pi_status_last = PI_STATUS_REG;
    return ok && !(g_pi_status_last & PI_ERROR_MASK) && crc == g_pi_ref_crc;
}

static bool sp_wait_idle(void);

static bool pi_sp_timed(uint32_t base, uint32_t *ticks)
{
    uint32_t pi_dest = base + 0x0E0000u;
    uint32_t sp_base = base + 0x160000u;
    uintptr_t dc = KSEG0(pi_dest);
    data_cache_hit_writeback_invalidate((void *)dc, PI_BYTES);
    if (!pi_wait_idle(COUNT_HZ) || !sp_wait_idle()) return false;
    PI_STATUS_REG = 2u;
    PI_DRAM_REG = pi_dest;
    PI_CART_REG = g_pi_src & 0x1FFFFFFFu;
    SP_MEM_ADDR_REG = 0;
    SP_DRAM_ADDR_REG = sp_base;
    disable_interrupts();
    uint32_t t0 = C0_COUNT();
    PI_WR_LEN_REG = PI_BYTES - 1u;
    SP_RD_LEN_REG = 4095u;
    bool sp_ok = true;
    for (uint32_t i = 1; i < 16u; ++i) {
        if (!sp_wait_idle()) { sp_ok = false; break; }
        SP_MEM_ADDR_REG = 0;
        SP_DRAM_ADDR_REG = sp_base + i * 4096u;
        SP_RD_LEN_REG = 4095u;
    }
    bool pi_ok = pi_wait_idle(COUNT_HZ);
    sp_ok = sp_ok && sp_wait_idle();
    *ticks = C0_COUNT() - t0;
    enable_interrupts();
    data_cache_hit_invalidate((void *)dc, PI_BYTES);
    uint32_t pi_crc = crc_update(0, (const uint8_t *)dc, PI_BYTES);
    const uint32_t *const dmem = (const uint32_t *)(uintptr_t)SP_DMEM_BASE;
    const uint32_t *const source = (const uint32_t *)(uintptr_t)KSEG1(sp_base + 15u * 4096u);
    for (uint32_t w = 0; sp_ok && w < 1024u; ++w)
        if (dmem[w] != source[w]) sp_ok = false;
    g_pi_status_last = PI_STATUS_REG;
    g_sp_status_last = SP_STATUS_REG;
    return pi_ok && !(g_pi_status_last & PI_ERROR_MASK) && sp_ok && pi_crc == g_pi_ref_crc;
}

/* ---- timed kernels ---- */
static uint32_t __attribute__((noinline)) k_pair(uintptr_t p0, uintptr_t p1, uint32_t n)
{
    uint32_t sum = 0;
    for (uint32_t i = 0; i < n; i += 4) {
        sum += V32(p0); sum += V32(p1); sum += V32(p0); sum += V32(p1);
    }
    return sum;
}

static uint32_t __attribute__((noinline)) k_cfill(uintptr_t base, uint32_t stride, uint32_t n)
{
    uint32_t sum = 0;
    for (uint32_t i = 0; i < n; ++i)
        sum += V32(base + i * stride);
    return sum;
}

static bool sp_wait_idle(void)
{
    uint32_t start = C0_COUNT();
    while (SP_STATUS_REG & SP_BUSY_MASK) {
        if ((uint32_t)(C0_COUNT() - start) > COUNT_HZ) {
            g_sp_status_last = SP_STATUS_REG;
            return false;
        }
    }
    g_sp_status_last = SP_STATUS_REG;
    return true;
}

static bool sp_stream(uint32_t dram_phys, uint32_t len, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i) {
        if (!sp_wait_idle()) return false;
        SP_MEM_ADDR_REG = 0;
        SP_DRAM_ADDR_REG = dram_phys + i * len;
        SP_RD_LEN_REG = len - 1u;
    }
    return sp_wait_idle();
}

enum { T_HIT = 0, T_MISS, T_FILL_MISS, T_FILL_SEQ, T_PI, T_SP, T_PI_SP, NT };
static const char *const k_tname[NT] = { "hit", "miss", "fill_miss", "fill_seq", "pi64k", "sp64k", "pi_sp_concurrent" };
static const uint32_t k_tbytes[NT] = { 8192u, 8192u, 4096u, 65536u, PI_BYTES, 65536u, 2u * PI_BYTES };

typedef struct {
    uint32_t sample[NT][REPS_FULL];
    uint32_t p50[NT];
    uint32_t p95[NT];
    unsigned reps;
} timing_result_t;

/* median ticks per case: hit/miss = 2048 uncached loads; fill_miss = 256 line fills, one new row each;
 * fill_seq = 4096 sequential line fills (64 KiB); sp64k = 16 x 4 KiB SP DMA reads. */
static bool timing(uint32_t base, unsigned reps, timing_result_t *result)
{
    memset(result, 0, sizeof(*result));
    result->reps = reps;
    uintptr_t p0 = KSEG1(base + 0x40000u);
    for (unsigned r = 0; r < reps; ++r) {
        uint32_t t0;
        data_cache_writeback_invalidate_all();
        disable_interrupts(); t0 = C0_COUNT(); g_sink += k_pair(p0, p0 + 8u, 2048); result->sample[T_HIT][r] = C0_COUNT() - t0; enable_interrupts();
        disable_interrupts(); t0 = C0_COUNT(); g_sink += k_pair(p0, p0 + 37u * PAGE, 2048); result->sample[T_MISS][r] = C0_COUNT() - t0; enable_interrupts();
        for (uint32_t i = 0; i < 256u; ++i)
            data_cache_hit_invalidate((void *)KSEG0(base + 0x80000u + i * PAGE), 16);
        disable_interrupts(); t0 = C0_COUNT(); g_sink += k_cfill(KSEG0(base + 0x80000u), PAGE, 256); result->sample[T_FILL_MISS][r] = C0_COUNT() - t0; enable_interrupts();
        data_cache_hit_invalidate((void *)KSEG0(base + 0x120000u), 65536);
        disable_interrupts(); t0 = C0_COUNT(); g_sink += k_cfill(KSEG0(base + 0x120000u), 16, 4096); result->sample[T_FILL_SEQ][r] = C0_COUNT() - t0; enable_interrupts();
        data_cache_hit_invalidate((void *)KSEG0(base + 0x120000u), 65536);
        if (!pi_dma_timed(base + 0x0E0000u, &result->sample[T_PI][r])) return false;
        disable_interrupts(); t0 = C0_COUNT(); bool sp_ok = sp_stream(base + 0x160000u, 4096, 16);
        result->sample[T_SP][r] = C0_COUNT() - t0; enable_interrupts();
        if (!sp_ok) return false;
        if (!pi_sp_timed(base, &result->sample[T_PI_SP][r])) return false;
    }
    for (unsigned c = 0; c < NT; ++c) {
        uint32_t sorted[REPS_FULL];
        memcpy(sorted, result->sample[c], reps * sizeof(sorted[0]));
        for (unsigned i = 1; i < reps; ++i)
            for (unsigned j = i; j > 0 && sorted[j - 1] > sorted[j]; --j) { uint32_t x = sorted[j]; sorted[j] = sorted[j - 1]; sorted[j - 1] = x; }
        result->p50[c] = sorted[(reps - 1u) / 2u];
        result->p95[c] = sorted[reps - 1u];
    }
    return true;
}

static void emit_timing(unsigned chip, const char *tag, const timing_result_t *result)
{
    for (unsigned c = 0; c < NT; ++c) {
        uint64_t mbps_x100 = result->p50[c]
            ? ((uint64_t)k_tbytes[c] * COUNT_HZ * 100u) / ((uint64_t)result->p50[c] * 1000000u)
            : 0u;
        char windows[128] = { 0 };
        size_t used = 0;
        for (unsigned i = 0; i < result->reps; ++i) {
            int wrote = snprintf(windows + used, sizeof(windows) - used, "%s%" PRIu32,
                                 i ? ":" : "", result->sample[c][i]);
            if (wrote < 0 || (size_t)wrote >= sizeof(windows) - used) break;
            used += (size_t)wrote;
        }
        emit("T64RAS,SAMPLE,chip=%u,tag=%s,metric=%s,bytes=%" PRIu32 ",reps=%u,windows=%s\n",
             chip, tag, k_tname[c], k_tbytes[c], result->reps, windows);
        emit("T64RAS,TIMING,chip=%u,tag=%s,metric=%s,bytes=%" PRIu32
             ",p50_ticks=%" PRIu32 ",p95_desc_ticks=%" PRIu32 ",mbps_x100=%" PRIu64 "\n",
             chip, tag, k_tname[c], k_tbytes[c], result->p50[c], result->p95[c], mbps_x100);
    }
}

static void set_windows(uint32_t base)
{
    for (unsigned k = 0; k < NWIN; ++k) {
        uint32_t bank = k / 32u, row = 16u * (k % 32u) + 1u;
        g_win[k] = base + bank * MIB + row * PAGE;
    }
}

static unsigned sp_dma_check(uint32_t base)
{
    unsigned bad = 0;
    const uint32_t *const dmem = (const uint32_t *)(uintptr_t)SP_DMEM_BASE;
    for (uint32_t i = 0; i < 16u; ++i) {
        uint32_t dram = base + 0x160000u + i * 4096u;
        SP_MEM_ADDR_REG = 0;
        SP_DRAM_ADDR_REG = dram;
        SP_RD_LEN_REG = 4095u;
        if (!sp_wait_idle()) return bad + 1u;
        const uint32_t *const source = (const uint32_t *)(uintptr_t)KSEG1(dram);
        for (uint32_t w = 0; w < 1024u; ++w)
            if (dmem[w] != source[w]) ++bad;
    }
    return bad;
}

/* ---- per-device run ---- */
static bool candidate_after_setting(unsigned chip, uint32_t base, const char *tag, const uint32_t f[NFIELD],
                                    bool full, bool retention_check, uint32_t seed,
                                    bool write_attempted, bool write_ok)
{
    uint32_t ras = ras_make(f);
    timing_result_t timing_data;
    uint32_t e0 = RI_ERROR_REG;
    uint32_t rb = rdram_reg_read(chip, REG_RAS);
#if !T64_RAS_READ_ONLY && T64_RAS_SINGLE_CANDIDATE
    bool domain_ok = rdram_reg_read(4u, REG_RAS) == ras && rdram_reg_read(6u, REG_RAS) == ras &&
                     rdram_reg_read(0u, REG_RAS) == RAS_EXPECTED && rdram_reg_read(2u, REG_RAS) == RAS_EXPECTED;
#else
    bool domain_ok = rb == ras;
#endif
    if (!write_ok || !domain_ok) {
        emit("T64RAS,PREFLIGHT,tag=%s,chip=%u,fields=%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32
             ",ras=%08" PRIx32 ",rb=%08" PRIx32 ",write_attempted=%u,write_ok=%u,domain_ok=%u,pass=0\n",
             tag, chip, f[F_PRE], f[F_SENSE], f[F_IREST], f[F_EREST], ras, rb,
             write_attempted ? 1u : 0u, write_ok ? 1u : 0u, domain_ok ? 1u : 0u);
        return false;
    }
    set_windows(base);
    vres_t v;
    dwell_result_t dwell = { 0, 0, 0 };
    if (full) {
        verify_full(base, &v, &dwell, seed, retention_check);
        vres_t fast;
        verify_fast(&fast, seed ^ 0x7152u);
        if (!v.mm && !v.mm_cached && (fast.mm || fast.mm_cached)) {
            v.first_addr = fast.first_addr;
            v.first_exp = fast.first_exp;
            v.first_got = fast.first_got;
        }
        v.mm += fast.mm;
        v.mm_cached += fast.mm_cached;
    } else {
        verify_fast(&v, seed);
    }
    unsigned pi_bad = pi_check(base);
    bool timings_ok = timing(base, full ? REPS_FULL : REPS_FAST, &timing_data);
    unsigned sp_bad = timings_ok ? sp_dma_check(base) : 0u;
    uint32_t e1 = RI_ERROR_REG;
    bool dwell_ok = dwell.s1 == 0 && dwell.s10 == 0 && dwell.s60 == 0;
    bool pass = timings_ok && write_ok && domain_ok && v.mm == 0 && v.mm_cached == 0 && dwell_ok &&
                pi_bad == 0 && sp_bad == 0 && e0 == e1 && island_canary_check();
    emit("T64RAS,%s,chip=%u,fields=%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 ",ras=%08" PRIx32 ",rb=%08" PRIx32
         ",write_attempted=%u,write_ok=%u,domain_ok=%u,full=%u,retention_check=%u,mm=%" PRIu32 ",mm_cached=%" PRIu32
         ",dwell_1s_mm=%" PRIu32 ",dwell_10s_mm=%" PRIu32 ",dwell_60s_mm=%" PRIu32
         ",pi_bad=%u,sp_bad=%u,first=%08" PRIx32 ":%08" PRIx32 ":%08" PRIx32
         ",pi_status=%08" PRIx32 ",sp_status=%08" PRIx32 ",ri_rerror=%" PRIu32 ":%" PRIu32
         ",timings_ok=%u,pass=%u\n", tag, chip, f[F_PRE], f[F_SENSE], f[F_IREST],
         f[F_EREST], ras, rb, write_attempted ? 1u : 0u, write_ok ? 1u : 0u, domain_ok ? 1u : 0u,
         full ? 1u : 0u, retention_check ? 1u : 0u, v.mm, v.mm_cached, dwell.s1, dwell.s10, dwell.s60, pi_bad, sp_bad,
         v.first_addr, v.first_exp, v.first_got, g_pi_status_last, g_sp_status_last,
         e0 & 0xFu, e1 & 0xFu, timings_ok ? 1u : 0u, pass ? 1u : 0u);
    if (timings_ok)
        emit_timing(chip, tag, &timing_data);
    return pass;
}

static bool candidate_with_retention(unsigned chip, uint32_t base, const char *tag, const uint32_t f[NFIELD],
                                     bool full, bool retention_check, uint32_t seed)
{
    uint32_t ras = ras_make(f);
    debugf("T64RAS,TRY,chip=%u,tag=%s,ras=%08" PRIx32 "\n", chip, tag, ras);
    fflush(stderr);
    bool wrote = ras_write(chip, ras);
    return candidate_after_setting(chip, base, tag, f, full, retention_check, seed, true, wrote);
}

static bool candidate(unsigned chip, uint32_t base, const char *tag, const uint32_t f[NFIELD], bool full,
                      uint32_t seed)
{
    return candidate_with_retention(chip, base, tag, f, full, full, seed);
}

static bool candidate_full_without_retention(unsigned chip, uint32_t base, const char *tag,
                                             const uint32_t f[NFIELD], uint32_t seed)
{
    return candidate_with_retention(chip, base, tag, f, true, false, seed);
}

static bool measure_at_setting_with_retention(unsigned chip, uint32_t base, const char *tag,
                                              const uint32_t f[NFIELD], bool full,
                                              bool retention_check, uint32_t seed)
{
    uint32_t ras = ras_make(f);
    debugf("T64RAS,TRY,chip=%u,tag=%s,ras=%08" PRIx32 "\n", chip, tag, ras);
    fflush(stderr);
    return candidate_after_setting(chip, base, tag, f, full, retention_check, seed, false,
                                   rdram_reg_read(chip, REG_RAS) == ras);
}

static bool measure_at_setting(unsigned chip, uint32_t base, const char *tag, const uint32_t f[NFIELD], bool full,
                               uint32_t seed)
{
    return measure_at_setting_with_retention(chip, base, tag, f, full, full, seed);
}

static bool measure_full_without_retention(unsigned chip, uint32_t base, const char *tag,
                                           const uint32_t f[NFIELD], uint32_t seed)
{
    return measure_at_setting_with_retention(chip, base, tag, f, true, false, seed);
}

#if T64_RAS_READ_ONLY || !T64_RAS_SINGLE_CANDIDATE
static void restore_and_check(unsigned chip, uint32_t base, uint32_t seed)
{
    bool ok = ras_restore(chip);
    vres_t v;
    verify_fast(&v, seed);
    unsigned pi_bad = pi_check(base);
    bool pass = ok && v.mm == 0 && v.mm_cached == 0 && pi_bad == 0;
    emit("T64RAS,RESTORE,chip=%u,ras=%08" PRIx32 ",rb_ok=%u,mm=%" PRIu32 ",mm_cached=%" PRIu32 ",pi_bad=%u,pass=%u\n",
         chip, g_ras_boot[chip], ok ? 1u : 0u, v.mm, v.mm_cached, pi_bad, pass ? 1u : 0u);
    if (!pass) fail_and_idle("restore_failed");
}

static void run_dut(unsigned chip)
{
    uint32_t base = (uint32_t)chip * MIB;
    uint32_t boot[NFIELD], f[NFIELD], last[NFIELD];
    ras_split(g_ras_boot[chip], boot);
    set_windows(base);

    /* 1. isolation: a slower value must change only this chip */
    memcpy(f, boot, sizeof(f));
    f[F_SENSE] = T64_RAS_PAK ? boot[F_SENSE] - 1u : boot[F_SENSE] + 1u;
    debugf("T64RAS,TRY,chip=%u,tag=ISO,ras=%08" PRIx32 "\n", chip, ras_make(f));
    uint32_t e0 = RI_ERROR_REG;
    bool wrote = ras_write(chip, ras_make(f));
    unsigned others_ok = 1;
    uint32_t rbs[4];
    for (unsigned i = 0; i < 4; ++i) {
        unsigned c = k_chips[i];
        rbs[i] = rdram_reg_read(c, REG_RAS);
        if (c != chip && !(T64_RAS_PAK && c == 6) && rbs[i] != g_ras_boot[c]) others_ok = 0;
    }
    vres_t v;
    verify_fast(&v, 0x150u + chip);
    uint32_t e1 = RI_ERROR_REG;
    bool restored = ras_restore(chip);
    emit("T64RAS,ISO,chip=%u,wrote=%u,others_unchanged=%u,rb=%08" PRIx32 ":%08" PRIx32 ":%08" PRIx32 ":%08" PRIx32
         ",mm=%" PRIu32 ",ri_err=%" PRIx32 ":%" PRIx32 ",restored=%u\n", chip, wrote ? 1u : 0u, others_ok, rbs[0], rbs[1],
         rbs[2], rbs[3], v.mm + v.mm_cached, e0 & 0xFu, e1 & 0xFu, restored ? 1u : 0u);
    if (!wrote || !others_ok || !restored) {
        for (unsigned i = 0; i < 4; ++i) (void)ras_restore(k_chips[i]);
        fail_and_idle("isolation_failed");
    }
    restore_and_check(chip, base, 0x160u + chip); /* the device must recover at boot timing */

    /* 2. baseline */
    if (!candidate(chip, base, "BASE", boot, true, 0xB0000u + chip)) fail_and_idle("baseline_failed");

    /* 2b. one step SLOWER on each field (data, not a gate): which fields does the RI's fixed wait depend on? */
    for (unsigned oi = 0; oi < NFIELD && !T64_RAS_PAK; ++oi) {
        unsigned fi = k_sweep_order[oi];
        memcpy(f, boot, sizeof(f));
        f[fi] = boot[fi] + 1u;
        char tag[32];
        snprintf(tag, sizeof(tag), "SLOW_%s", k_field[fi]);
        (void)candidate(chip, base, tag, f, false, 0x7000u + fi);
        restore_and_check(chip, base, 0x7100u + fi);
    }

    /* 3. one field at a time, descending from the boot value */
    memcpy(last, boot, sizeof(last));
    for (unsigned oi = 0; oi < NFIELD; ++oi) {
        unsigned fi = k_sweep_order[oi];
        for (int val = (int)boot[fi] - 1; val >= STEP_FLOOR; --val) {
            memcpy(f, boot, sizeof(f));
            f[fi] = (uint32_t)val;
            char tag[32];
            snprintf(tag, sizeof(tag), "STEP_%s", k_field[fi]);
            if (!candidate(chip, base, tag, f, false, 0x5000u + (uint32_t)val * 7u + fi)) {
                restore_and_check(chip, base, 0x6000u + (uint32_t)val);
                break;
            }
            last[fi] = (uint32_t)val;
        }
    }
    ras_restore(chip);

    /* 4. all fields at their last passing value; back off one step on every field until it passes */
    uint32_t agg[NFIELD];
    memcpy(agg, last, sizeof(agg));
    bool agg_ok = false;
    for (unsigned tr = 0; tr < MAX_COMBO_TRIES; ++tr) {
        if (!memcmp(agg, boot, sizeof(agg))) break;
        if (candidate(chip, base, "COMBO_AGG", agg, true, 0xA000u + tr)) { agg_ok = true; break; }
        restore_and_check(chip, base, 0xA100u + tr);
        for (unsigned i = 0; i < NFIELD; ++i)
            if (agg[i] < boot[i]) ++agg[i];
    }
    if (agg_ok) {
        uint32_t mar[NFIELD];
        for (unsigned i = 0; i < NFIELD; ++i)
            mar[i] = agg[i] < boot[i] ? agg[i] + 1u : agg[i];
        if (!candidate(chip, base, "COMBO_MARGIN", mar, true, 0xA200u))
            restore_and_check(chip, base, 0xA300u);
    }

    /* 5. back to boot timing; drift check */
    restore_and_check(chip, base, 0xE000u + chip);
    candidate(chip, base, "BASE_END", boot, false, 0xE100u + chip);
    ras_restore(chip);
    emit("T64RAS,DUT_DONE,chip=%u,agg_found=%u,agg=%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32 "\n", chip,
         agg_ok ? 1u : 0u, agg[F_PRE], agg[F_SENSE], agg[F_IREST], agg[F_EREST]);
}
#endif

#if !T64_RAS_READ_ONLY && T64_RAS_SINGLE_CANDIDATE
static void run_single_candidate(void)
{
    uint32_t boot[NFIELD], staged_sense_fields[NFIELD], staged_irest_fields[NFIELD], candidate_fields[NFIELD];
    ras_split(RAS_EXPECTED, boot);
    memcpy(staged_sense_fields, boot, sizeof(boot));
    staged_sense_fields[F_SENSE] = 2u;
    memcpy(staged_irest_fields, staged_sense_fields, sizeof(staged_sense_fields));
    staged_irest_fields[F_IREST] = 2u;
    memcpy(candidate_fields, staged_irest_fields, sizeof(staged_irest_fields));
    candidate_fields[T64_RAS_FIELD] = T64_RAS_VALUE;

    /* Boot-timing controls are captured first for onboard chip 2 and both dies of the coupled Pak domain. */
    if (!measure_full_without_retention(2u, 2u * MIB, "CONTROL_ONBOARD", boot, 0xB00002u) ||
        !measure_full_without_retention(4u, 4u * MIB, "CONTROL_PAK", boot, 0xB00004u) ||
        !measure_full_without_retention(6u, 6u * MIB, "CONTROL_PAK", boot, 0xB00006u))
        fail_and_idle("boot_timing_control_failed");

    /* Recreate the two physically passing prior settings from this ROM's boot state. */
    if (!candidate_full_without_retention(4u, 4u * MIB, "STAGE_PAK_SENSE2", staged_sense_fields, 0x510004u))
        fail_and_idle("pak_sense_stage_chip4_failed");
    if (!measure_full_without_retention(6u, 6u * MIB, "STAGE_PAK_SENSE2", staged_sense_fields, 0x510006u))
        fail_and_idle("pak_sense_stage_chip6_failed");

    if (!candidate_full_without_retention(4u, 4u * MIB, "STAGE_PAK_IREST2", staged_irest_fields, 0x520004u))
        fail_and_idle("pak_irest_stage_chip4_failed");
    if (!measure_full_without_retention(6u, 6u * MIB, "STAGE_PAK_IREST2", staged_irest_fields, 0x520006u))
        fail_and_idle("pak_irest_stage_chip6_failed");

    /* The final planned candidate changes only explicit restore 4 -> 2. */
    if (!candidate(4u, 4u * MIB, "PAK_EREST2", candidate_fields, true, 0x530004u))
        fail_and_idle("pak_explicit_restore_candidate_chip4_failed");
    if (!measure_at_setting(6u, 6u * MIB, "PAK_EREST2", candidate_fields, true, 0x530006u))
        fail_and_idle("pak_explicit_restore_candidate_chip6_failed");

    /* Restore through one selector, verify both coupled readbacks and integrity before reporting completion. */
    bool restored = ras_restore(4u);
    bool rb4 = rdram_reg_read(4u, REG_RAS) == RAS_EXPECTED;
    bool rb6 = rdram_reg_read(6u, REG_RAS) == RAS_EXPECTED;
    vres_t v4, v6;
    set_windows(4u * MIB);
    verify_fast(&v4, 0xE004u);
    set_windows(6u * MIB);
    verify_fast(&v6, 0xE006u);
    unsigned pi4 = pi_check(4u * MIB);
    unsigned pi6 = pi_check(6u * MIB);
    bool restore_pass = restored && rb4 && rb6 && v4.mm == 0 && v4.mm_cached == 0 &&
                        v6.mm == 0 && v6.mm_cached == 0 && pi4 == 0 && pi6 == 0 && island_canary_check();
    emit("T64RAS,RESTORE,chip=4,fields=%" PRIu32 "/%" PRIu32 "/%" PRIu32 "/%" PRIu32
         ",ras=%08" PRIx32 ",rb4=%u,rb6=%u,mm4=%" PRIu32 ",mm6=%" PRIu32 ",pi4=%u,pi6=%u,pass=%u\n",
         boot[F_PRE], boot[F_SENSE], boot[F_IREST], boot[F_EREST], RAS_EXPECTED, rb4 ? 1u : 0u, rb6 ? 1u : 0u,
         v4.mm + v4.mm_cached, v6.mm + v6.mm_cached, pi4, pi6, restore_pass ? 1u : 0u);
    if (!restore_pass) fail_and_idle("pak_boot_timing_restore_or_integrity_failed");

    if (!measure_at_setting(4u, 4u * MIB, "BASE_END_PAK", boot, false, 0xE104u) ||
        !measure_at_setting(6u, 6u * MIB, "BASE_END_PAK", boot, false, 0xE106u))
        fail_and_idle("pak_boot_timing_end_control_failed");
}
#endif

int main(void)
{
    t64_crash_recovery_install();
    bool usb = false;
#if T64_RAS_READ_ONLY
    usb = debug_init_usblog();
    debugf("RDRAM_BOOTSTRAP,stage=after_crash_install,usb_log=%u\n", usb ? 1u : 0u);
#endif
    if (!confine_runtime_to_island()) {
        debugf("RDRAM_BOOTSTRAP,error=island_layout_out_of_range\n");
        debugf("T64RAS,ERROR,island_layout_out_of_range\n");
        debugf("T64RAS,DONE,status=failed,lines=0,crc32=00000000\n");
        wait_for_host_reboot();
    }
#if !T64_RAS_READ_ONLY
    usb = debug_init_usblog();
#endif
    sc64aux_init(NULL);
    VI_CONTROL_REG = 0; /* blank any scanout left from the menu before timing anything */
    /* Island checks and the heap cap run first, so the status screen's font and
     * framebuffer mallocs stay inside the capped chip-0 heap (below 0x80000) and
     * its display_init re-enables the VI after the menu blank. */
    t64_status_init("rdram_ras_probe", T64_BUILD_SHA);
    wait_ms(3000);
    crc_init();

    uint32_t mem = (uint32_t)get_memory_size();
#if !T64_RAS_READ_ONLY
    if (!(SP_STATUS_REG & 1u)) SP_STATUS_REG = 2u;
    PI_STATUS_REG = 2u;
#endif
    g_dom1_boot[0] = PI_LAT_REG & 0xFFu; g_dom1_boot[1] = PI_PWD_REG & 0xFFu;
    g_dom1_boot[2] = PI_PGS_REG & 0xFu;  g_dom1_boot[3] = PI_RLS_REG & 0x3u;
    debugf("T64RAS,START,rom=%s,usb_log=%u\n", ROM_ID, usb ? 1u : 0u);
    emit(T64_RAS_META_FORMAT, (unsigned)T64_RAS_PAK, T64_RAS_BUILD_ID,
         RAS_EXPECTED, ras_make((uint32_t[NFIELD]){ 1u, 2u, 10u, 4u }),
         ras_make((uint32_t[NFIELD]){ 1u, 2u, 2u, 4u }),
         ras_make((uint32_t[NFIELD]){ 1u, 2u, 2u, 2u }), COUNT_HZ, mem, (uint32_t)MI_VERSION_REG,
         (uint32_t)RI_SELECT_REG, (uint32_t)RI_REFRESH_REG, (uint32_t)RI_LATENCY_REG, (uint32_t)VI_CONTROL_REG,
         REPS_FAST, REPS_FULL);
    if (mem != 8u * MIB) fail_and_idle("expansion_pak_required");
    if ((MI_VERSION_REG & 0xFFu) == 1u) fail_and_idle("mi_version_1_unsupported");

    uintptr_t heap_end = (uintptr_t)sbrk(0) & 0x1FFFFFFFu;
    uintptr_t heap_top = (uintptr_t)__heap_top & 0x1FFFFFFFu;
    uintptr_t sp_now = current_sp() & 0x1FFFFFFFu;
    uintptr_t stack_base = (uintptr_t)__stack & 0x1FFFFFFFu;
    uintptr_t text_end = (uintptr_t)__text_end & 0x1FFFFFFFu;
    uintptr_t data_end = (uintptr_t)__data_end & 0x1FFFFFFFu;
    uintptr_t bss_end = (uintptr_t)__bss_end & 0x1FFFFFFFu;
    uintptr_t ovh_buf = (uintptr_t)g_ovh_buf & 0x1FFFFFFFu;
    uintptr_t win = (uintptr_t)g_win & 0x1FFFFFFFu;
    uintptr_t canary = (uintptr_t)g_island_canary & 0x1FFFFFFFu;
    bool buffers_ok = ovh_buf + sizeof(g_ovh_buf) <= ISLAND_HEAP_LIMIT &&
                      win + sizeof(g_win) <= ISLAND_HEAP_LIMIT &&
                      canary + sizeof(g_island_canary) <= ISLAND_HEAP_LIMIT;
    bool layout_ok = heap_end < ISLAND_HEAP_LIMIT && heap_top == ISLAND_HEAP_LIMIT &&
                     sp_now >= ISLAND_STACK_FLOOR && sp_now < ISLAND_STACK_LIMIT &&
                     stack_base >= ISLAND_STACK_FLOOR && stack_base < ISLAND_STACK_LIMIT &&
                     text_end < ISLAND_HEAP_LIMIT && data_end < ISLAND_HEAP_LIMIT &&
                     bss_end < ISLAND_HEAP_LIMIT && buffers_ok;
    emit("T64RAS,ADDR,heap_end=%08" PRIx32 ",heap_top=%08" PRIx32 ",stack=%08" PRIx32
         ",stack_base=%08" PRIx32 ",text_end=%08" PRIx32 ",data_end=%08" PRIx32 ",bss_end=%08" PRIx32
         ",ovh_buf=%08" PRIx32 ",win=%08" PRIx32 ",canary=%08" PRIx32 ",buffers_ok=%u,layout_ok=%u\n",
         (uint32_t)heap_end, (uint32_t)heap_top, (uint32_t)sp_now, (uint32_t)stack_base,
         (uint32_t)text_end, (uint32_t)data_end, (uint32_t)bss_end, (uint32_t)ovh_buf, (uint32_t)win,
         (uint32_t)canary, buffers_ok ? 1u : 0u, layout_ok ? 1u : 0u);
    if (!layout_ok)
        fail_and_idle("runtime_state_outside_chip0_island");
    island_canary_init();

    uint32_t raw_ras[4], raw_manuf[4], raw_delay[4], raw_min[4];
    for (unsigned i = 0; i < 4; ++i) {
        unsigned c = k_chips[i];
        raw_ras[i] = rdram_reg_read(c, REG_RAS);
        raw_manuf[i] = rdram_reg_read(c, REG_MANUF);
        raw_delay[i] = rdram_reg_read(c, REG_DELAY);
        raw_min[i] = rdram_reg_read(c, REG_MIN);
        emit("T64RAS,REG_BEFORE,chip=%u,ras=%08" PRIx32 ",manuf=%08" PRIx32 ",delay=%08" PRIx32 ",min=%08" PRIx32 "\n",
             c, raw_ras[i], raw_manuf[i], raw_delay[i], raw_min[i]);
    }

#if T64_RAS_READ_ONLY
    bool baseline_ok = island_canary_check();
    for (unsigned i = 0; i < 4; ++i) {
        unsigned c = k_chips[i];
        g_ras_boot[c] = raw_ras[i];
        if (raw_ras[i] != RAS_EXPECTED) baseline_ok = false;
        emit("T64RAS,REG,chip=%u,ras=%08" PRIx32 ",expected=%08" PRIx32 ",match=%u\n", c, raw_ras[i],
             RAS_EXPECTED, raw_ras[i] == RAS_EXPECTED ? 1u : 0u);
    }
    emit("T64RAS,ISLAND_CANARY,pass=%u,words=%u\n", island_canary_check() ? 1u : 0u, ISLAND_CANARY_WORDS);
    emit("T64RAS,BASELINE,read_only=1,ras_expected=%08" PRIx32 ",pass=%u\n", RAS_EXPECTED, baseline_ok ? 1u : 0u);
    debugf("T64RAS,DONE,status=%s,lines=%u,crc32=%08" PRIx32 "\n", baseline_ok ? "passed" : "failed", g_out_lines,
           g_out_crc);
    fflush(stderr);
    wait_for_host_reboot();
    return 0;
#else
    for (unsigned i = 0; i < 4; ++i)
        g_ras_boot[k_chips[i]] = RAS_EXPECTED;
    if (raw_ras[0] != RAS_EXPECTED)
        fail_and_idle("recovery_island_not_at_ipl3_timing");

    /* Repair only stale non-island selectors, after capturing all four raw register sets. */
    g_ras_known = true;
    if (raw_ras[1] != RAS_EXPECTED && !ras_restore(2u)) fail_and_idle("chip2_boot_timing_restore_failed");
    if ((raw_ras[2] != RAS_EXPECTED || raw_ras[3] != RAS_EXPECTED) && !ras_restore(4u))
        fail_and_idle("pak_boot_timing_restore_failed");
    bool all_boot = true;
    for (unsigned i = 0; i < 4; ++i) {
        unsigned c = k_chips[i];
        uint32_t after = rdram_reg_read(c, REG_RAS);
        unsigned match = after == RAS_EXPECTED;
        all_boot &= match;
        emit("T64RAS,REG,chip=%u,ras_before=%08" PRIx32 ",ras=%08" PRIx32 ",expected=%08" PRIx32 ",match=%u\n",
             c, raw_ras[i], after, RAS_EXPECTED, match);
    }
    emit("T64RAS,BASELINE,read_only=0,restored=%u,expected=%08" PRIx32 "\n", all_boot ? 1u : 0u, RAS_EXPECTED);
    if (!all_boot) fail_and_idle("ipl3_baseline_restore_verify_failed");
    g_ras_known = true;
    sc64aux_set_reboot_hook(ras_restore_duts_raw);
#endif

    /* PI source + reference CRC at boot timing on both devices under test */
    if (dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS) fail_and_idle("dfs_init");
    uint32_t asset = dfs_rom_addr(PI_ASSET);
    if (!asset) fail_and_idle("pi_asset_missing");
    g_pi_src = asset + ((0x10000u - (asset & 0xFFFFu)) & 0xFFFFu);
    uint32_t c2 = 0, c4 = 0;
    if (!pi_dma_crc(2u * MIB + 0x0E0000u, &c2) || !pi_dma_crc(4u * MIB + 0x0E0000u, &c4) || c2 != c4)
        fail_and_idle("pi_reference_mismatch");
    g_pi_ref_crc = c2;
    {
        uint32_t t0, ovh;
        disable_interrupts(); g_sink += k_pair((uintptr_t)g_ovh_buf, (uintptr_t)g_ovh_buf + 2048u, 2048);
        t0 = C0_COUNT(); g_sink += k_pair((uintptr_t)g_ovh_buf, (uintptr_t)g_ovh_buf + 2048u, 2048);
        ovh = C0_COUNT() - t0; enable_interrupts();
        emit("T64RAS,PI,asset=%08" PRIx32 ",src=%08" PRIx32 ",ref_crc32=%08" PRIx32 ",ovh_pair_ticks=%" PRIu32 "\n",
             asset, g_pi_src, g_pi_ref_crc, ovh);
    }

#if !T64_RAS_READ_ONLY && T64_RAS_SINGLE_CANDIDATE
    run_single_candidate();
#else
    for (unsigned d = 0; d < NDUT; ++d)
        run_dut(k_duts[d]);
#endif

    /* final: every chip back at its boot value */
    unsigned all_ok = 1;
    for (unsigned i = 0; i < 4; ++i) {
        unsigned c = k_chips[i];
        uint32_t ras = rdram_reg_read(c, REG_RAS);
        unsigned ok = ras == g_ras_boot[c];
        all_ok &= ok;
        emit("T64RAS,FINAL,chip=%u,ras=%08" PRIx32 ",boot=%08" PRIx32 ",match=%u\n", c, ras, g_ras_boot[c], ok);
    }
    uint32_t dom1_after[4] = { PI_LAT_REG & 0xFFu, PI_PWD_REG & 0xFFu, PI_PGS_REG & 0xFu, PI_RLS_REG & 0x3u };
    bool dom1_ok = !memcmp(dom1_after, g_dom1_boot, sizeof(dom1_after));
    bool passed = all_ok && dom1_ok && !g_failed;
    if (!passed) debugf("T64RAS,ERROR,final_check,ras_ok=%u,dom1_ok=%u\n", all_ok, dom1_ok ? 1u : 0u);
    debugf("T64RAS,DONE,status=%s,lines=%u,crc32=%08" PRIx32 "\n", passed ? "passed" : "failed", g_out_lines, g_out_crc);
    fflush(stderr);
    wait_for_host_reboot();
    return 0;
}
