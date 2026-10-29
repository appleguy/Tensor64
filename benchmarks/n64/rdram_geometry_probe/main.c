/*
 * B-P2: RDRAM page/bank/device latency and per-access cost probe.
 *
 * Read-only for RDRAM/RI timing registers: the only register writes are MI
 * upper-mode set/clear around odd RDRAM register reads (libdragon convention),
 * SP/PI DMA setup, and the PI DOM1 timing registers in the contention cases
 * (restored afterwards).  Memory writes land only in this ROM's own scratch
 * (W_d windows and PI_d buffers, see gen_cases.py).
 *
 * Timing: CP0 Count (46.875 MHz), interrupts disabled around the timed region
 * only, no display/console init, raw totals kept in RAM and printed after all
 * timing is finished.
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

#ifndef T64_RDGEO_BUILD_ID
#define T64_RDGEO_BUILD_ID "unbuilt"
#endif
#ifndef T64_RDGEO_STATE_STABILITY
#define T64_RDGEO_STATE_STABILITY 0
#endif
#ifndef T64_RDGEO_SOURCE_COMMIT
#define T64_RDGEO_SOURCE_COMMIT "unavailable"
#endif
#if T64_RDGEO_STATE_STABILITY && !GEO_BOUNDARY
#error "state-stability mode requires T64_RDGEO_SUITE=boundary"
#endif
#define ROM_ID "t64_rdram_geometry_probe_v1"
#define AUX_REBOOT_ALT UINT32_C(0x54365242)
#define COUNT_HZ 46875000u

#define KSEG1(phys) ((uintptr_t)(0xA0000000u | (uint32_t)(phys)))
#define KSEG0(phys) ((uintptr_t)(0x80000000u | (uint32_t)(phys)))
#define V32(a) (*(volatile uint32_t *)(uintptr_t)(a))
#define V64(a) (*(volatile uint64_t *)(uintptr_t)(a))

#define SP_MEM_ADDR_REG V32(0xA4040000u)
#define SP_DRAM_ADDR_REG V32(0xA4040004u)
#define SP_RD_LEN_REG V32(0xA4040008u)
#define SP_STATUS_REG V32(0xA4040010u)
#define MI_MODE_REG V32(0xA4300000u)
#define MI_VERSION_REG V32(0xA4300004u)
#define VI_CONTROL_REG V32(0xA4400000u)
#define VI_ORIGIN_REG V32(0xA4400004u)
#define VI_WIDTH_REG V32(0xA4400008u)
#define VI_V_CURRENT_REG V32(0xA4400010u)
#define PI_DRAM_REG V32(0xA4600000u)
#define PI_CART_REG V32(0xA4600004u)
#define PI_WR_LEN_REG V32(0xA460000Cu)
#define PI_STATUS_REG V32(0xA4600010u)
#define PI_LAT_REG V32(0xA4600014u)
#define PI_PWD_REG V32(0xA4600018u)
#define PI_PGS_REG V32(0xA460001Cu)
#define PI_RLS_REG V32(0xA4600020u)

#define SP_BUSY_MASK 0xCu
#define PI_BUSY_MASK 3u
#define PI_BYTES (256u * 1024u)
#define PI_ASSET "geo_pi.bin"
#define PI_ASSET_BYTES (PI_BYTES + (GEO_BOUNDARY ? 131072u : 65536u))
#define PI_REFERENCE_BYTES (PI_BYTES + (GEO_BOUNDARY ? 65536u : 0u))
#define SP_STREAM_L 1024u

enum { NOT_USED = 0xFF };

/* ---- results (all kept in RAM until timing is done) ---- */
static uint32_t g_t[GEO_CASE_COUNT][GEO_REPS];
static uint32_t g_pi_t[GEO_CASE_COUNT][GEO_REPS];
static uint8_t g_busy[GEO_CASE_COUNT][GEO_REPS];
static uint8_t g_crc_ok[GEO_CASE_COUNT][GEO_REPS];
#if GEO_BOUNDARY
static uint32_t g_start[GEO_CASE_COUNT][GEO_REPS], g_end[GEO_CASE_COUNT][GEO_REPS];
static uint32_t g_data_crc[GEO_CASE_COUNT][GEO_REPS], g_expected_crc[GEO_CASE_COUNT];
static uint8_t g_data_ok[GEO_CASE_COUNT][GEO_REPS], g_guard_ok[GEO_CASE_COUNT][GEO_REPS];
#endif
static volatile uint64_t g_sink;
static uint8_t g_ovh_buf[4096] __attribute__((aligned(64)));
static uint32_t g_crc_table[256];

static uint32_t g_pi_ref_crc;
static uint32_t g_pi_src;
static uint32_t g_pi_asset_base;
static uint32_t g_pi_checked, g_pi_failed;
static uint32_t g_dom1_boot[4];
static bool g_failed;

/* ---- RDRAM register access (libdragon rdram_reg_r convention) ---- */
static uint32_t bswap32(uint32_t v)
{
    return (v >> 24) | ((v >> 8) & 0xFF00u) | ((v << 8) & 0xFF0000u) | (v << 24);
}

static uint32_t rdram_reg_raw(unsigned chip, unsigned reg)
{
    uint32_t addr = 0xA3F00000u + ((uint32_t)chip << 10) + (reg << 2);
    asm volatile("" ::: "memory");
    if (reg & 1u) MI_MODE_REG = 0x2000u; /* set upper mode */
    uint32_t v = V32(addr);
    if (reg & 1u) MI_MODE_REG = 0x1000u; /* clear upper mode */
    asm volatile("" ::: "memory");
    return v;
}

typedef struct {
    bool present;
    unsigned chip;
    uint32_t type_raw, id_raw, id;
} chip_t;
static chip_t g_chips[64];
static unsigned g_chip_count;
static unsigned g_slice_chip[4]; /* 2 MiB slice index -> chip index (2 * slice) */
static unsigned g_slice_count;

static uint32_t decode_device_id(uint32_t swapped)
{
    return ((swapped >> 2) & 0x3Fu) | (((swapped >> 15) & 0x1FFu) << 6) | (((swapped >> 31) & 1u) << 15);
}

/* ---- CRC ---- */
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

static uint32_t g_out_crc;
static unsigned g_out_cases;

static void emit_line(const char *line, bool in_crc)
{
    debugf("%s", line);
    if (in_crc)
        g_out_crc = crc_update(g_out_crc, (const uint8_t *)line, strlen(line));
}

/* ---- timed kernels (unrolled 8x; volatile loads keep order) ---- */
#define U8(x) x x x x x x x x

static uint64_t __attribute__((noinline)) k_walk_lw(uintptr_t base, uint32_t off, uint32_t step, uint32_t mask, uint32_t n)
{
    uint32_t sum = 0;
    for (uint32_t i = 0; i < n; i += 8) {
#define S1 sum += V32(base + (off & mask)); off += step;
        U8(S1)
#undef S1
    }
    return sum;
}

static uint64_t __attribute__((noinline)) k_walk_ld(uintptr_t base, uint32_t off, uint32_t step, uint32_t mask, uint32_t n)
{
    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; i += 8) {
#define S1 sum += V64(base + (off & mask)); off += step;
        U8(S1)
#undef S1
    }
    return sum;
}

/* n uncached stores then one uncached read-back of the last address. */
static uint64_t __attribute__((noinline)) k_sw(uintptr_t base, uint32_t off, uint32_t step, uint32_t mask, uint32_t n)
{
    uint32_t v = 0x5A5A0000u;
    for (uint32_t i = 0; i < n; i += 8) {
#define S1 V32(base + (off & mask)) = v; off += step; v += 0x10001u;
        U8(S1)
#undef S1
    }
    return V32(base + ((off - step) & mask));
}

static uint64_t __attribute__((noinline)) k_pair(uintptr_t p0, uintptr_t p1, uint32_t n)
{
    uint32_t sum = 0;
    for (uint32_t i = 0; i < n; i += 8) {
#define S2 sum += V32(p0); sum += V32(p1);
        S2 S2 S2 S2
#undef S2
    }
    return sum;
}

static uint64_t __attribute__((noinline)) k_cfill(uintptr_t base, uint32_t stride, uint32_t n)
{
    uint32_t sum = 0;
    uintptr_t p = base;
    for (uint32_t i = 0; i < n; i += 8) {
#define S1 sum += V32(p); p += stride;
        U8(S1)
#undef S1
    }
    return sum;
}

static void sp_stream(uint32_t dram_phys, uint32_t len, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i) {
        SP_MEM_ADDR_REG = 0;
        SP_DRAM_ADDR_REG = dram_phys + i * len;
        SP_RD_LEN_REG = len - 1u;
        while (SP_STATUS_REG & SP_BUSY_MASK) {}
    }
}

static void pi_set_production(void)
{
    PI_LAT_REG = 5; PI_PWD_REG = 5; PI_PGS_REG = 15; PI_RLS_REG = 1;
}

static void pi_restore_boot(void)
{
    PI_LAT_REG = g_dom1_boot[0]; PI_PWD_REG = g_dom1_boot[1];
    PI_PGS_REG = g_dom1_boot[2]; PI_RLS_REG = g_dom1_boot[3];
}

static bool pi_wait_idle(uint32_t timeout_ticks)
{
    uint32_t t0 = C0_COUNT();
    while (PI_STATUS_REG & PI_BUSY_MASK)
        if ((uint32_t)(C0_COUNT() - t0) > timeout_ticks)
            return false;
    return true;
}

/* contention kernel body; caller owns interrupt masking. */
static void k_contend(const geo_case_t *c, uint32_t pi_len, uint32_t sp_count,
                      uint32_t *sp_ticks, uint32_t *pi_ticks, uint8_t *busy_at_sp_end)
{
    uint32_t t0 = C0_COUNT();
    bool use_pi = c->dev2 != NOT_USED;
    if (use_pi) {
        PI_DRAM_REG = c->b;
        PI_CART_REG = g_pi_src & 0x1FFFFFFFu;
        PI_WR_LEN_REG = pi_len - 1u;
    }
    if (c->dev != NOT_USED)
        sp_stream(c->a, SP_STREAM_L, sp_count);
    uint32_t t_sp = C0_COUNT();
    *busy_at_sp_end = use_pi && (PI_STATUS_REG & PI_BUSY_MASK) ? 1 : 0;
    if (use_pi)
        while (PI_STATUS_REG & PI_BUSY_MASK) {}
    uint32_t t_end = C0_COUNT();
    *sp_ticks = c->dev != NOT_USED ? t_sp - t0 : 0;
    *pi_ticks = use_pi ? t_end - t0 : 0;
}

#if GEO_BOUNDARY
/* Check all destructive ranges before the first write, including guard bytes.
 * All kernels here are sequential; no wrapping/strided write can hide a span.
 */
enum { BOUNDARY_STATE_WORDS = 35 };
static uint32_t g_state_boot[BOUNDARY_STATE_WORDS];

static void boundary_state(uint32_t *out)
{
    /* Same readable/static whitelist as the corrected stock probe. */
    const unsigned regs[] = {2, 3, 4, 6, 8, 9}; /* exclude moving REF_ROW */
    unsigned n = 0;
    for (unsigned d = 0; d < 4; ++d)
        for (unsigned r = 0; r < 6; ++r) out[n++] = rdram_reg_raw(2u * d, regs[r]);
    const uint32_t ri[] = {0xA4700000u, 0xA4700004u, 0xA470000Cu,
                           0xA4700010u, 0xA4700014u, 0xA4700018u};
    for (unsigned r = 0; r < 6; ++r) out[n++] = V32(ri[r]); /* no RI_WERROR */
    out[n++] = PI_LAT_REG & 0xFFu; out[n++] = PI_PWD_REG & 0xFFu;
    out[n++] = PI_PGS_REG & 0xFu; out[n++] = PI_RLS_REG & 0x3u;
    out[n++] = VI_CONTROL_REG;
}

static void boundary_emit_state(const char *which, const uint32_t *state)
{
    char line[512];
    int len = snprintf(line, sizeof(line), "T64RDGEO,STATE,snapshot=%s,words=", which);
    for (unsigned i = 0; i < BOUNDARY_STATE_WORDS; ++i)
        len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%08" PRIx32, i ? ":" : "", state[i]);
    snprintf(line + len, sizeof(line) - (size_t)len, "\n");
    emit_line(line, true);
}

#if T64_RDGEO_STATE_STABILITY
#if !GEO_BOUNDARY
#error "state-stability mode requires the boundary snapshot word list"
#endif

static void __attribute__((noreturn)) wait_for_host_reboot(void);

enum { STATE_STABILITY_SNAPSHOTS = 64, STATE_STABILITY_MAX_DISTINCT = STATE_STABILITY_SNAPSHOTS };

typedef struct {
    uint32_t values[STATE_STABILITY_MAX_DISTINCT];
    uint32_t first_ticks[STATE_STABILITY_MAX_DISTINCT];
    uint8_t counts[STATE_STABILITY_MAX_DISTINCT];
    uint8_t distinct;
} state_stability_summary_t;

static state_stability_summary_t g_state_stability_summary[BOUNDARY_STATE_WORDS];

static const char *const g_state_stability_names[BOUNDARY_STATE_WORDS] = {
    "rdram_chip0_reg2", "rdram_chip0_reg3", "rdram_chip0_reg4", "rdram_chip0_reg6", "rdram_chip0_reg8", "rdram_chip0_reg9",
    "rdram_chip2_reg2", "rdram_chip2_reg3", "rdram_chip2_reg4", "rdram_chip2_reg6", "rdram_chip2_reg8", "rdram_chip2_reg9",
    "rdram_chip4_reg2", "rdram_chip4_reg3", "rdram_chip4_reg4", "rdram_chip4_reg6", "rdram_chip4_reg8", "rdram_chip4_reg9",
    "rdram_chip6_reg2", "rdram_chip6_reg3", "rdram_chip6_reg4", "rdram_chip6_reg6", "rdram_chip6_reg8", "rdram_chip6_reg9",
    "ri_mode", "ri_config", "ri_current_load", "ri_select", "ri_refresh", "ri_latency",
    "pi_lat", "pi_pwd", "pi_pgs", "pi_rls", "vi_control"
};

#define RDRAM_STATE_ADDR(chip, reg) (0xA3F00000u + ((uint32_t)(chip) << 10) + ((uint32_t)(reg) << 2))
static const uint32_t g_state_stability_addrs[BOUNDARY_STATE_WORDS] = {
    RDRAM_STATE_ADDR(0, 2), RDRAM_STATE_ADDR(0, 3), RDRAM_STATE_ADDR(0, 4), RDRAM_STATE_ADDR(0, 6), RDRAM_STATE_ADDR(0, 8), RDRAM_STATE_ADDR(0, 9),
    RDRAM_STATE_ADDR(2, 2), RDRAM_STATE_ADDR(2, 3), RDRAM_STATE_ADDR(2, 4), RDRAM_STATE_ADDR(2, 6), RDRAM_STATE_ADDR(2, 8), RDRAM_STATE_ADDR(2, 9),
    RDRAM_STATE_ADDR(4, 2), RDRAM_STATE_ADDR(4, 3), RDRAM_STATE_ADDR(4, 4), RDRAM_STATE_ADDR(4, 6), RDRAM_STATE_ADDR(4, 8), RDRAM_STATE_ADDR(4, 9),
    RDRAM_STATE_ADDR(6, 2), RDRAM_STATE_ADDR(6, 3), RDRAM_STATE_ADDR(6, 4), RDRAM_STATE_ADDR(6, 6), RDRAM_STATE_ADDR(6, 8), RDRAM_STATE_ADDR(6, 9),
    0xA4700000u, 0xA4700004u, 0xA470000Cu, 0xA4700010u, 0xA4700014u, 0xA4700018u,
    0xA4600014u, 0xA4600018u, 0xA460001Cu, 0xA4600020u, 0xA4400000u
};
#undef RDRAM_STATE_ADDR

static void state_stability_add_sample(const uint32_t *state, uint32_t tick)
{
    for (unsigned word = 0; word < BOUNDARY_STATE_WORDS; ++word) {
        state_stability_summary_t *summary = &g_state_stability_summary[word];
        unsigned slot = 0;
        while (slot < summary->distinct && summary->values[slot] != state[word])
            ++slot;
        if (slot == summary->distinct) {
            if (summary->distinct >= STATE_STABILITY_MAX_DISTINCT) return;
            summary->values[slot] = state[word];
            summary->first_ticks[slot] = tick;
            summary->counts[slot] = 0;
            ++summary->distinct;
        }
        ++summary->counts[slot];
    }
}

static void state_stability_emit_snapshot(unsigned seq, uint32_t tick, const uint32_t *state)
{
    char line[512];
    int len = snprintf(line, sizeof(line), "T64RDGEO,SNAP,seq=%u,tick=%08" PRIx32 ",words=", seq, tick);
    for (unsigned i = 0; i < BOUNDARY_STATE_WORDS; ++i)
        len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%08" PRIx32, i ? ":" : "", state[i]);
    snprintf(line + len, sizeof(line) - (size_t)len, "\n");
    debugf("%s", line);
}

static bool state_stability_emit_summaries(void)
{
    for (unsigned word = 0; word < BOUNDARY_STATE_WORDS; ++word) {
        const state_stability_summary_t *summary = &g_state_stability_summary[word];
        char line[2048];
        int len = snprintf(line, sizeof(line), "T64RDGEO,SUMMARY,word=%s,addr=%08" PRIx32 ",distinct=%u,values=",
                           g_state_stability_names[word], g_state_stability_addrs[word], (unsigned)summary->distinct);
        for (unsigned i = 0; i < summary->distinct; ++i) {
            int added = snprintf(line + len, sizeof(line) - (size_t)len, "%s%08" PRIx32 "@%08" PRIx32 "@%u",
                                 i ? "|" : "", summary->values[i], summary->first_ticks[i], (unsigned)summary->counts[i]);
            if (added < 0 || (size_t)(len + added) >= sizeof(line)) return false;
            len += added;
        }
        if (len < 0 || (size_t)len + 2u > sizeof(line)) return false;
        snprintf(line + len, sizeof(line) - (size_t)len, "\n");
        debugf("%s", line);
    }
    return true;
}

static void __attribute__((noreturn)) state_stability_fail(const char *reason)
{
    debugf("T64RDGEO,ERROR,%s\n", reason);
    debugf("T64RDGEO,DONE,status=failed,snapshots=0,summary_words=0,cases=0,store_cases=0\n");
    fflush(stderr);
    wait_for_host_reboot();
    __builtin_unreachable();
}

static void __attribute__((noreturn)) run_state_stability(bool usb_log)
{
    const uint32_t memory_size = (uint32_t)get_memory_size();
    debugf("T64RDGEO,START,rom=t64_rdram_state_stability_v1,usb_log=%u\n", usb_log ? 1u : 0u);
    debugf("T64RDGEO,META,schema=t64_rdram_state_stability_v1,build_id=%s,source_commit=%s,count_hz=%u,snapshots=%u,words=%u,duration_ticks=%u,memory_size=%" PRIu32 ",expanded=%u,cases=0,store_cases=0\n",
           T64_RDGEO_BUILD_ID, T64_RDGEO_SOURCE_COMMIT, COUNT_HZ,
           STATE_STABILITY_SNAPSHOTS, BOUNDARY_STATE_WORDS, COUNT_HZ, memory_size,
           is_memory_expanded() ? 1u : 0u);
    if (!usb_log) state_stability_fail("usb_log_unavailable");
    if (memory_size != 8u * 1024u * 1024u || !is_memory_expanded())
        state_stability_fail("expansion_pak_required");

    uint32_t state[BOUNDARY_STATE_WORDS];
    uint32_t first_tick = 0, last_tick = 0;
    const uint32_t schedule_start = C0_COUNT();
    for (unsigned seq = 0; seq < STATE_STABILITY_SNAPSHOTS; ++seq) {
        const uint32_t offset = (uint32_t)(((uint64_t)COUNT_HZ * seq) / (STATE_STABILITY_SNAPSHOTS - 1u));
        const uint32_t target = schedule_start + offset;
        while ((int32_t)(C0_COUNT() - target) < 0) {}
        const uint32_t tick = C0_COUNT();
        boundary_state(state);
        state_stability_add_sample(state, tick);
        state_stability_emit_snapshot(seq, tick, state);
        if (seq == 0) first_tick = tick;
        last_tick = tick;
    }
    if (!state_stability_emit_summaries()) state_stability_fail("summary_record_overflow");
    debugf("T64RDGEO,DONE,status=passed,snapshots=%u,summary_words=%u,cases=0,store_cases=0,first_tick=%08" PRIx32 ",last_tick=%08" PRIx32 ",span_ticks=%" PRIu32 "\n",
           STATE_STABILITY_SNAPSHOTS, BOUNDARY_STATE_WORDS, first_tick, last_tick, last_tick - first_tick);
    fflush(stderr);
    wait_for_host_reboot();
    __builtin_unreachable();
}
#endif

static bool boundary_layout_ok(void)
{
    for (unsigned i = 0; i < GEO_CASE_COUNT; ++i) {
        const geo_case_t *c = &g_cases[i];
        uint32_t bytes = c->kind == GK_PIDMA ? c->b : c->n * (c->kind == GK_CFILL ? 16u : (c->kind == GK_WALK_LD ? 8u : 4u));
        if (c->a < 0x80010u || c->a > 0x7DFFF0u || bytes > 0x7DFFF0u - c->a)
            return false;
        if (c->kind == GK_PIDMA) {
            if ((c->a & 7u) || (c->b & 1u) || !c->b || c->c > PI_REFERENCE_BYTES ||
                c->b > PI_REFERENCE_BYTES - c->c) return false;
        } else if (c->kind == GK_CFILL) {
            if ((c->n & 7u) || !c->n || c->b != 16u || (c->a & 7u) || c->c != bytes) return false;
        } else if ((c->n & 7u) || !c->n || c->b != (c->kind == GK_WALK_LD ? 8u : 4u) ||
                   (c->a & (c->b - 1u)) || c->c != bytes - 1u) return false;
    }
    return true;
}

static void set_guards(uint32_t a, uint32_t bytes)
{
    for (unsigned i = 0; i < 16; i += 4) {
        V32(KSEG1(a - 16u + i)) = 0xC39A5E71u;
        V32(KSEG1(a + bytes + i)) = 0xC39A5E71u;
    }
    asm volatile("sync" ::: "memory");
}

static bool check_guards(uint32_t a, uint32_t bytes)
{
    for (unsigned i = 0; i < 16; i += 4)
        if (V32(KSEG1(a - 16u + i)) != 0xC39A5E71u ||
            V32(KSEG1(a + bytes + i)) != 0xC39A5E71u) return false;
    return true;
}

static bool check_store(const geo_case_t *c)
{
    uint32_t v = 0x5A5A0000u;
    for (uint32_t i = 0; i < c->n; ++i, v += 0x10001u)
        if (V32(KSEG1(c->a + i * 4u)) != v) return false;
    return true;
}

static bool run_boundary_pi(unsigned idx, const geo_case_t *c)
{
    for (unsigned r = 0; r < GEO_REPS; ++r) {
        /* Untimed cache ownership transition; verify via uncached alias. */
        data_cache_writeback_invalidate_all();
        memset((void *)KSEG1(c->a), 0xA5, c->b);
        set_guards(c->a, c->b);
        if (!pi_wait_idle(COUNT_HZ)) return false;
        PI_STATUS_REG = 2u;
        disable_interrupts();
        uint32_t start = C0_COUNT();
        PI_DRAM_REG = c->a;
        PI_CART_REG = (g_pi_src + c->c) & 0x1FFFFFFFu;
        PI_WR_LEN_REG = c->b - 1u;
        bool completed = pi_wait_idle(COUNT_HZ * 2u);
        uint32_t end = C0_COUNT();
        enable_interrupts();
        if (!completed) { PI_STATUS_REG = 3u; return false; }
        g_start[idx][r] = start; g_end[idx][r] = end; g_t[idx][r] = end - start;
        g_data_crc[idx][r] = crc_update(0, (const uint8_t *)KSEG1(c->a), c->b);
        g_data_ok[idx][r] = g_data_crc[idx][r] == g_expected_crc[idx];
        g_guard_ok[idx][r] = check_guards(c->a, c->b);
        ++g_pi_checked;
        if (!g_data_ok[idx][r] || !g_guard_ok[idx][r] || (PI_STATUS_REG & 4u)) {
            ++g_pi_failed;
            return false;
        }
    }
    return true;
}
#endif

/* ---- case execution ---- */
static void quiesce_cache(void)
{
    data_cache_writeback_invalidate_all();
}

static void inval_lines(uintptr_t base, uint32_t stride, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        data_cache_hit_invalidate((void *)((base + i * stride) & ~(uintptr_t)15), 16);
}

static bool run_pi_case(unsigned idx, const geo_case_t *c)
{
    bool use_pi = c->dev2 != NOT_USED;
    uint32_t dest = c->b;
    uintptr_t dest_c = KSEG0(dest);
    if (use_pi && ((dest >> 21) != c->dev2 || ((dest + PI_BYTES - 1u) >> 21) != c->dev2 || (dest & (PI_BYTES - 1u)))) {
        debugf("T64RDGEO,ERROR,pi_dest_not_in_device,case=%s,dest=%08" PRIx32 "\n", c->name, dest);
        return false;
    }
    /* warm: code path (SP stream + 16-byte PI DMA), untimed */
    uint32_t a, b; uint8_t f;
    if (use_pi) pi_set_production();
    disable_interrupts();
    k_contend(c, 16, 2, &a, &b, &f);
    enable_interrupts();
    if (use_pi && !pi_wait_idle(COUNT_HZ)) return false;
    if (use_pi) pi_restore_boot();

    for (unsigned r = 0; r < GEO_REPS; ++r) {
        if (use_pi) {
            memset((void *)dest_c, 0, PI_BYTES);
            data_cache_hit_writeback_invalidate((void *)dest_c, PI_BYTES);
            PI_STATUS_REG = 2u;
            pi_set_production();
        }
        quiesce_cache();
        disable_interrupts();
        k_contend(c, PI_BYTES, c->n, &a, &b, &f);
        enable_interrupts();
        if (use_pi) {
            pi_restore_boot();
            data_cache_hit_invalidate((void *)dest_c, PI_BYTES);
            uint32_t crc = crc_update(0, (const uint8_t *)dest_c, PI_BYTES);
            bool ok = crc == g_pi_ref_crc;
            g_crc_ok[idx][r] = ok ? 1 : 0;
            ++g_pi_checked;
            if (!ok) ++g_pi_failed;
            data_cache_hit_invalidate((void *)dest_c, PI_BYTES);
        } else {
            g_crc_ok[idx][r] = 1;
        }
        g_t[idx][r] = a;
        g_pi_t[idx][r] = b;
        g_busy[idx][r] = f;
    }
    return true;
}

static void run_case(unsigned idx)
{
    const geo_case_t *c = &g_cases[idx];
    uintptr_t base_u = KSEG1(c->a);
    uint64_t sink = 0;

    switch (c->kind) {
#if GEO_BOUNDARY
    case GK_PIDMA:
        if (!run_boundary_pi(idx, c)) g_failed = true;
        return;
#endif
    case GK_CONTEND:
        if (!run_pi_case(idx, c)) g_failed = true;
        return;
    case GK_SPDMA: {
        disable_interrupts(); sp_stream(c->a, c->b, 2); enable_interrupts(); /* warm, untimed */
        for (unsigned r = 0; r < GEO_REPS; ++r) {
            quiesce_cache();
            disable_interrupts();
            uint32_t t0 = C0_COUNT();
            sp_stream(c->a, c->b, c->n);
            g_t[idx][r] = C0_COUNT() - t0;
            enable_interrupts();
        }
        return;
    }
    case GK_CFILL: {
        uintptr_t base = KSEG0(c->a);
        /* warm code + lines once, untimed */
        sink += k_cfill(base, c->b, c->n);
        for (unsigned r = 0; r < GEO_REPS; ++r) {
            quiesce_cache();
            inval_lines(base, c->b, c->n);
            disable_interrupts();
            uint32_t t0 = C0_COUNT();
            sink += k_cfill(base, c->b, c->n);
            uint32_t t1 = C0_COUNT();
            g_t[idx][r] = t1 - t0;
            enable_interrupts();
#if GEO_BOUNDARY
            g_start[idx][r] = t0; g_end[idx][r] = t1;
#endif
        }
        g_sink ^= sink;
        return;
    }
    default: break;
    }

    uintptr_t cbase = (uintptr_t)g_ovh_buf; /* KSEG0, cached */
    uintptr_t cached_hot_b = cbase + 2048;
    for (unsigned pass = 0; pass < 1 + GEO_REPS; ++pass) {
        bool timed = pass > 0;
        uint32_t t0 = 0, t1 = 0;
        bool ovh = c->kind >= GK_OVH_WALK; /* overhead baselines must stay D-cache hot */
        if (timed) {
            if (!ovh) quiesce_cache();
#if GEO_BOUNDARY
            if (c->kind == GK_SW) {
                memset((void *)KSEG1(c->a), 0xA5, c->n * 4u);
                set_guards(c->a, c->n * 4u);
            }
#endif
            disable_interrupts(); t0 = C0_COUNT();
        }
        switch (c->kind) {
        case GK_WALK_LW: sink += k_walk_lw(base_u, c->off0, c->b, c->c, c->n); break;
        case GK_WALK_LD: sink += k_walk_ld(base_u, c->off0, c->b, c->c, c->n); break;
        case GK_SW:      sink += k_sw(base_u, c->off0, c->b, c->c, c->n); break;
        case GK_PAIR:    sink += k_pair(KSEG1(c->a), KSEG1(c->b), c->n); break;
        case GK_OVH_WALK: sink += k_walk_lw(cbase, 0, c->b, c->c, c->n); break;
        case GK_OVH_LD:   sink += k_walk_ld(cbase, 0, c->b, c->c, c->n); break;
        case GK_OVH_SW:   sink += k_sw(cbase, 0, c->b, c->c, c->n); break;
        case GK_OVH_PAIR: sink += k_pair(cbase, cached_hot_b, c->n); break;
        default: break;
        }
        if (timed) {
            t1 = C0_COUNT(); enable_interrupts(); g_t[idx][pass - 1] = t1 - t0;
#if GEO_BOUNDARY
            g_start[idx][pass - 1] = t0; g_end[idx][pass - 1] = t1;
            if (c->kind == GK_SW) {
                g_data_ok[idx][pass - 1] = check_store(c);
                g_guard_ok[idx][pass - 1] = check_guards(c->a, c->n * 4u);
                if (!g_data_ok[idx][pass - 1] || !g_guard_ok[idx][pass - 1]) { g_failed = true; return; }
            }
#endif
        }
    }
    g_sink ^= sink;
}

/* ---- ROW / ADDR_SELECT register probe ---- */
static void scan_chips(void)
{
    uint32_t ver = MI_VERSION_REG & 0xFFu;
    if (ver == 1u) { debugf("T64RDGEO,ERROR,mi_version_1_unsupported\n"); g_failed = true; return; }
    for (unsigned chip = 0; chip < 64; ++chip) {
        uint32_t type_raw = rdram_reg_raw(chip, 0);
        chip_t *ch = &g_chips[chip];
        ch->chip = chip;
        ch->type_raw = type_raw;
        ch->present = (type_raw & 0xF0FF0000u) == 0xB0190000u;
        if (ch->present) {
            ch->id_raw = rdram_reg_raw(chip, 1);
            ch->id = decode_device_id(bswap32(ch->id_raw));
            ++g_chip_count;
        }
    }
    g_slice_count = (unsigned)get_memory_size() / (2u * 1024 * 1024);
    for (unsigned d = 0; d < g_slice_count && d < 4; ++d) {
        unsigned chip = 2u * d;
        g_slice_chip[d] = chip;
        if (chip >= 64 || !g_chips[chip].present) {
            debugf("T64RDGEO,ERROR,slice_chip_missing,slice=%u,chip=%u\n", d, chip);
            g_failed = true;
        }
    }
}

static void emit_rowreg(void)
{
    char buf[400];
    for (unsigned chip = 0; chip < 64; ++chip) {
        if (!g_chips[chip].present) continue;
        snprintf(buf, sizeof(buf), "T64RDGEO,ROWREG,disc,chip=%u,type_raw=%08" PRIx32 ",id_raw=%08" PRIx32
                 ",id=%" PRIu32 "\n", chip, g_chips[chip].type_raw, g_chips[chip].id_raw, g_chips[chip].id);
        emit_line(buf, true);
    }
    unsigned expect = (unsigned)get_memory_size() / (2u * 1024 * 1024);
    int pos = snprintf(buf, sizeof(buf), "T64RDGEO,ROWREG,map,slices=%u,expected=%u,ids=", g_slice_count, expect);
    for (unsigned d = 0; d < g_slice_count && d < 4; ++d)
        pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos, "%s%" PRIu32, d ? "/" : "", g_chips[g_slice_chip[d]].id);
    snprintf(buf + pos, sizeof(buf) - (size_t)pos, "\n");
    emit_line(buf, true);
    for (unsigned d = 1; d < g_slice_count && d < 4; ++d) {
        unsigned chip = g_slice_chip[d];
        uint32_t basep = (uint32_t)d * (2u * 1024 * 1024);
        for (int k = 3; k <= 20; ++k) {
            uint32_t x = basep | (1u << k);
            uint32_t row_raw, asel_raw;
            disable_interrupts();
            (void)V32(KSEG1(x));
            row_raw = rdram_reg_raw(chip, 128);
            asel_raw = rdram_reg_raw(chip, 8);
            enable_interrupts();
            snprintf(buf, sizeof(buf), "T64RDGEO,ROWREG,slice=%u,chip=%u,k=%d,x=%08" PRIx32 ",row_raw=%08" PRIx32
                         ",row_sw=%08" PRIx32 ",asel_raw=%08" PRIx32 ",asel_sw=%08" PRIx32 "\n",
                         d, chip, k, x, row_raw, bswap32(row_raw), asel_raw, bswap32(asel_raw));
            emit_line(buf, true);
        }
        uint32_t x = basep;
        uint32_t row_raw, asel_raw;
        disable_interrupts(); (void)V32(KSEG1(x)); row_raw = rdram_reg_raw(chip, 128); asel_raw = rdram_reg_raw(chip, 8); enable_interrupts();
        snprintf(buf, sizeof(buf), "T64RDGEO,ROWREG,slice=%u,chip=%u,k=none,x=%08" PRIx32 ",row_raw=%08" PRIx32
                 ",row_sw=%08" PRIx32 ",asel_raw=%08" PRIx32 ",asel_sw=%08" PRIx32 "\n",
                 d, chip, x, row_raw, bswap32(row_raw), asel_raw, bswap32(asel_raw));
        emit_line(buf, true);
    }
    const unsigned touch[] = {2, 2, 3, 3}, readchip[] = {4, 6, 4, 6};
    for (unsigned i = 0; i < 4; ++i) for (unsigned ri = 0; ri < 2; ++ri) {
        unsigned r = ri ? 300u : 5u;
        uint32_t x = touch[i] * (2u * 1024 * 1024) + 0x100000u + (r << 11);
        disable_interrupts();
        uint32_t sink = V32(KSEG1(x)); (void)sink;
        uint32_t raw = rdram_reg_raw(readchip[i], 128);
        enable_interrupts();
        snprintf(buf, sizeof(buf), "T64RDGEO,ROWREG,alias,touch_slice=%u,read_chip=%u,row=%u,x=%08" PRIx32
                 ",row_raw=%08" PRIx32 ",row_sw=%08" PRIx32 "\n", touch[i], readchip[i], r, x, raw, bswap32(raw));
        emit_line(buf, true);
    }
}

/* ---- PI source setup ---- */
static bool setup_pi_source(void)
{
    if (dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS) return false;
    int h = dfs_open(PI_ASSET);
    g_pi_asset_base = dfs_rom_addr(PI_ASSET);
    if (h < 0 || !g_pi_asset_base || (uint32_t)dfs_size((uint32_t)h) < PI_ASSET_BYTES) return false;
    g_pi_src = g_pi_asset_base + ((0x10000u - (g_pi_asset_base & 0xFFFFu)) & 0xFFFFu);
    /* reference: boot-timing DMA into the d1 buffer, CRC layout-independent */

#if !GEO_BOUNDARY
    const geo_case_t *c = NULL;
    for (unsigned i = 0; i < GEO_CASE_COUNT; ++i)
        if (g_cases[i].kind == GK_CONTEND && g_cases[i].dev2 != NOT_USED) { c = &g_cases[i]; break; }
#endif
#if GEO_BOUNDARY
    uint32_t ref_dest = 0x200000u;
#else
    if (!c) return false;
    uint32_t ref_dest = c->b;
#endif
    uintptr_t dest_c = KSEG0(ref_dest);
    memset((void *)dest_c, 0, PI_REFERENCE_BYTES);
    data_cache_hit_writeback_invalidate((void *)dest_c, PI_REFERENCE_BYTES);
    if (!pi_wait_idle(COUNT_HZ)) return false;
    PI_STATUS_REG = 2u;
    PI_DRAM_REG = ref_dest;
    PI_CART_REG = g_pi_src & 0x1FFFFFFFu;
    PI_WR_LEN_REG = PI_REFERENCE_BYTES - 1u;
    if (!pi_wait_idle(COUNT_HZ * 2)) return false;
    data_cache_hit_invalidate((void *)dest_c, PI_REFERENCE_BYTES);
    g_pi_ref_crc = crc_update(0, (const uint8_t *)dest_c, PI_BYTES);
    data_cache_hit_invalidate((void *)dest_c, PI_REFERENCE_BYTES);
#if GEO_BOUNDARY
    for (unsigned i = 0; i < GEO_CASE_COUNT; ++i)
        if (g_cases[i].kind == GK_PIDMA)
            g_expected_crc[i] = crc_update(0, (const uint8_t *)dest_c + g_cases[i].c, g_cases[i].b);
    data_cache_hit_invalidate((void *)dest_c, PI_REFERENCE_BYTES);
#endif
    return true;
}

static void __attribute__((noreturn)) wait_for_host_reboot(void)
{
    debugf("T64RDGEO,AUX_IDLE,ready=%u,waiting_for_host_reboot=1\n", sc64aux_ready() ? 1u : 0u);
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
    debugf("T64RDGEO,ERROR,%s\n", why);
    debugf("T64RDGEO,DONE,status=failed,cases=%u,crc32=%08" PRIx32 "\n", g_out_cases, g_out_crc);
    wait_for_host_reboot();
}

int main(void)
{
    t64_crash_recovery_install();
    bool usb = debug_init_usblog();
    sc64aux_init(NULL);
    wait_ms(3000);
#if T64_RDGEO_STATE_STABILITY
    run_state_stability(usb);
#else
    crc_init();

    uint32_t mem = (uint32_t)get_memory_size();
    bool expanded = is_memory_expanded();
    uint32_t sp_status = SP_STATUS_REG;
    if (!(sp_status & 1u)) SP_STATUS_REG = 2u; /* set halt */
    PI_STATUS_REG = 2u;
    g_dom1_boot[0] = PI_LAT_REG & 0xFFu; g_dom1_boot[1] = PI_PWD_REG & 0xFFu;
    g_dom1_boot[2] = PI_PGS_REG & 0xFu;  g_dom1_boot[3] = PI_RLS_REG & 0x3u;

    debugf("T64RDGEO,START,rom=%s,usb_log=%u\n", ROM_ID, usb ? 1u : 0u);
    uint32_t vi_v0 = VI_V_CURRENT_REG;
    wait_ms(1);
    uint32_t vi_v1 = VI_V_CURRENT_REG;
    debugf("T64RDGEO,META,schema=%s,build_id=%s,rom_id=%s,seed=0x%08x,count_hz=%u"
           ",memory_size=%" PRIu32 ",expanded=%u,reps=%u,cases=%u,sp_status_boot=%08" PRIx32
           ",vi_control=%08" PRIx32 ",vi_origin=%08" PRIx32 ",vi_width=%08" PRIx32
           ",vi_v_current=%08" PRIx32 "/%08" PRIx32 ",vi_moving=%u,mi_version=%08" PRIx32 ",dom1_boot=%u/%u/%u/%u\n",
           GEO_SCHEMA, T64_RDGEO_BUILD_ID, ROM_ID, (unsigned)GEO_SEED, COUNT_HZ, mem, expanded ? 1u : 0u,
           (unsigned)GEO_REPS, (unsigned)GEO_CASE_COUNT, sp_status, (uint32_t)VI_CONTROL_REG,
           (uint32_t)VI_ORIGIN_REG, (uint32_t)VI_WIDTH_REG, vi_v0, vi_v1, vi_v0 != vi_v1 ? 1u : 0u,
           (uint32_t)MI_VERSION_REG, (unsigned)g_dom1_boot[0], (unsigned)g_dom1_boot[1],
           (unsigned)g_dom1_boot[2], (unsigned)g_dom1_boot[3]);
    if (mem != 8u * 1024 * 1024 && mem != 4u * 1024 * 1024)
        fail_and_idle("unexpected_memory_size");
    if (mem < 8u * 1024 * 1024)
        fail_and_idle("expansion_pak_required");

    /* memory layout evidence; scratch must stay clear of heap and stack */
    uintptr_t heap_end = (uintptr_t)sbrk(0);
    uintptr_t sp_now = (uintptr_t)__builtin_frame_address(0);
    debugf("T64RDGEO,ADDR,name=heap_end,phys=%08" PRIx32 ",note=sbrk0\n", (uint32_t)(heap_end & 0x1FFFFFFFu));
    debugf("T64RDGEO,ADDR,name=stack_frame,phys=%08" PRIx32 ",note=main_frame\n", (uint32_t)(sp_now & 0x1FFFFFFFu));
    debugf("T64RDGEO,ADDR,name=ovh_buf,phys=%08" PRIx32 ",bytes=4096,note=cached_hot\n",
           (uint32_t)((uintptr_t)g_ovh_buf & 0x1FFFFFFFu));
    if ((heap_end & 0x1FFFFFFFu) >= 0x80000u || (sp_now & 0x1FFFFFFFu) < 0x7E0000u)
        fail_and_idle("heap_or_stack_overlaps_scratch_assumption");
#if GEO_BOUNDARY
    if (!boundary_layout_ok()) fail_and_idle("boundary_range_or_alignment");
#else
    for (unsigned d = 0; d < 4; ++d) {
        uint32_t b = d * (2u * 1024 * 1024);
        debugf("T64RDGEO,ADDR,name=R_d%u,phys=%08" PRIx32 ",bytes=1048576,note=read_only\n", d, b + 0x80000u);
        debugf("T64RDGEO,ADDR,name=A_d%u,phys=%08" PRIx32 ",bytes=1048576,note=pair_anchor_read_only\n", d, b + 0x100000u);
        uint32_t w_base = 0, w_n = 0;
        for (unsigned j = 0; j < GEO_CASE_COUNT; ++j) {
            if (g_cases[j].kind == GK_SW && g_cases[j].dev == d && g_cases[j].n > w_n) {
                w_base = g_cases[j].a;
                w_n = g_cases[j].n;
            }
        }
        if (!w_n || w_base < 0x80000u || w_base + w_n * 4u > 0x7E0000u)
            fail_and_idle("store_window_overlaps_heap_or_stack_guard");
        debugf("T64RDGEO,ADDR,name=W_d%u,phys=%08" PRIx32 ",bytes=%" PRIu32 ",note=uncached_store_scratch\n",
               d, w_base, w_n * 4u);
        if (d) debugf("T64RDGEO,ADDR,name=PI_d%u,phys=%08" PRIx32 ",bytes=%u,note=pi_dma_dest\n", d, b, PI_BYTES);
    }

#endif

    scan_chips();
    if (g_failed) fail_and_idle("chip_scan");

    if (!setup_pi_source())
        fail_and_idle("pi_setup_failed");
#if GEO_BOUNDARY
    uint32_t heap_after_setup = (uint32_t)((uintptr_t)sbrk(0) & 0x1FFFFFFFu);
    debugf("T64RDGEO,ADDR,name=heap_after_setup,phys=%08" PRIx32 "\n", heap_after_setup);
    if (heap_after_setup >= 0x80000u) fail_and_idle("post_setup_heap_overlaps_scratch");
#endif
    debugf("T64RDGEO,ADDR,name=pi_src_rom,phys=%08" PRIx32 ",bytes=%u,asset_base=%08" PRIx32
           ",ref_crc32=%08" PRIx32 "\n", g_pi_src, PI_BYTES, g_pi_asset_base, g_pi_ref_crc);

    {   /* printed order */
        char buf[420];
        for (unsigned i = 0; i < GEO_SHUFFLED_COUNT; i += 6) {
            int len = snprintf(buf, sizeof(buf), "T64RDGEO,ORDER,start=%u,names=", i);
            for (unsigned j = i; j < GEO_SHUFFLED_COUNT && j < i + 6; ++j)
                len += snprintf(buf + len, sizeof(buf) - (size_t)len, "%s%s", j == i ? "" : ":", g_cases[j].name);
            snprintf(buf + len, sizeof(buf) - (size_t)len, "\n");
            debugf("%s", buf);
        }
    }

    char line[1024];
#if !GEO_BOUNDARY
    /* every timed case runs now; nothing is printed until the end */
    for (unsigned i = 0; i < GEO_SHUFFLED_COUNT; ++i)
        run_case(i);
#endif
    uint32_t vi_before = VI_CONTROL_REG;
    snprintf(line, sizeof(line), "T64RDGEO,VIBLANK,before=%08" PRIx32 "\n", vi_before);
    emit_line(line, true);
    VI_CONTROL_REG = 0;
    wait_ms(50);
    uint32_t vi_after = VI_CONTROL_REG, vc0 = VI_V_CURRENT_REG;
    wait_ms(1);
    uint32_t vc1 = VI_V_CURRENT_REG;
    snprintf(line, sizeof(line), "T64RDGEO,VIBLANK,after=%08" PRIx32 ",v_current=%08" PRIx32 "/%08" PRIx32 "\n",
             vi_after, vc0, vc1);
    emit_line(line, true);
#if GEO_BOUNDARY
    boundary_state(g_state_boot);
    boundary_emit_state("boot", g_state_boot);
    uint32_t state_end[BOUNDARY_STATE_WORDS];
    for (unsigned i = 0; i < GEO_CASE_COUNT; ++i) {
        run_case(i);
        boundary_state(state_end);
        if (memcmp(g_state_boot, state_end, sizeof(state_end))) g_failed = true;
        if (g_failed) {
            debugf("T64RDGEO,ERROR,case_failed,name=%s,index=%u\n", g_cases[i].name, i);
            boundary_emit_state("failed", state_end);
            fail_and_idle("boundary_integrity_timeout_or_state");
        }
    }
    boundary_emit_state("end", state_end);
#else
    for (unsigned i = GEO_SHUFFLED_COUNT; i < GEO_CASE_COUNT; ++i)
        run_case(i);
#endif
#if !GEO_BOUNDARY
    pi_restore_boot();
#endif
    uint32_t dom1_after[4] = { PI_LAT_REG & 0xFFu, PI_PWD_REG & 0xFFu, PI_PGS_REG & 0xFu, PI_RLS_REG & 0x3u };
    bool dom1_restored = !memcmp(dom1_after, g_dom1_boot, sizeof(dom1_after));

    emit_rowreg();

    for (unsigned i = 0; i < GEO_CASE_COUNT; ++i) {
        const geo_case_t *c = &g_cases[i];
        int len = snprintf(line, sizeof(line), "T64RDGEO,CASE,name=%s,n=%u,reps=%u,t=", c->name, (unsigned)c->n, (unsigned)GEO_REPS);
        for (unsigned r = 0; r < GEO_REPS; ++r)
            len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%" PRIu32, r ? ":" : "", g_t[i][r]);
        if (c->kind == GK_CONTEND) {
            len += snprintf(line + len, sizeof(line) - (size_t)len, ",pi_t=");
            for (unsigned r = 0; r < GEO_REPS; ++r)
                len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%" PRIu32, r ? ":" : "", g_pi_t[i][r]);
            len += snprintf(line + len, sizeof(line) - (size_t)len, ",pi_busy_at_sp_end=");
            for (unsigned r = 0; r < GEO_REPS; ++r)
                len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%u", r ? ":" : "", (unsigned)g_busy[i][r]);
            len += snprintf(line + len, sizeof(line) - (size_t)len, ",pi_crc_ok=");
            for (unsigned r = 0; r < GEO_REPS; ++r)
                len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%u", r ? ":" : "", (unsigned)g_crc_ok[i][r]);
        }
#if GEO_BOUNDARY
        len += snprintf(line + len, sizeof(line) - (size_t)len, ",start=");
        for (unsigned r = 0; r < GEO_REPS; ++r)
            len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%" PRIu32, r ? ":" : "", g_start[i][r]);
        len += snprintf(line + len, sizeof(line) - (size_t)len, ",end=");
        for (unsigned r = 0; r < GEO_REPS; ++r)
            len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%" PRIu32, r ? ":" : "", g_end[i][r]);
        if (c->kind == GK_SW || c->kind == GK_PIDMA) {
            len += snprintf(line + len, sizeof(line) - (size_t)len, ",data_ok=");
            for (unsigned r = 0; r < GEO_REPS; ++r)
                len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%u", r ? ":" : "", g_data_ok[i][r]);
            len += snprintf(line + len, sizeof(line) - (size_t)len, ",guard_ok=");
            for (unsigned r = 0; r < GEO_REPS; ++r)
                len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%u", r ? ":" : "", g_guard_ok[i][r]);
        }
        if (c->kind == GK_PIDMA) {
            len += snprintf(line + len, sizeof(line) - (size_t)len, ",expected_crc=%08" PRIx32 ",data_crc=", g_expected_crc[i]);
            for (unsigned r = 0; r < GEO_REPS; ++r)
                len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%" PRIu32, r ? ":" : "", g_data_crc[i][r]);
        }
#endif
        snprintf(line + len, sizeof(line) - (size_t)len, "\n");
        emit_line(line, true);
        ++g_out_cases;
    }
    debugf("T64RDGEO,PI,checked=%u,failed=%u,ref_crc32=%08" PRIx32 ",dom1_restored=%u,dom1_after=%u/%u/%u/%u\n",
           (unsigned)g_pi_checked, (unsigned)g_pi_failed, g_pi_ref_crc, dom1_restored ? 1u : 0u,
           (unsigned)dom1_after[0], (unsigned)dom1_after[1], (unsigned)dom1_after[2], (unsigned)dom1_after[3]);
    bool passed = !g_failed && g_pi_failed == 0 && dom1_restored;
    if (!passed)
        debugf("T64RDGEO,ERROR,checks_failed,pi_failed=%u,dom1_restored=%u\n", (unsigned)g_pi_failed, dom1_restored ? 1u : 0u);
    debugf("T64RDGEO,DONE,status=%s,cases=%u,crc32=%08" PRIx32 "\n", passed ? "passed" : "failed", g_out_cases, g_out_crc);
    fflush(stderr);
    wait_for_host_reboot();
    return 0;
#endif
}
