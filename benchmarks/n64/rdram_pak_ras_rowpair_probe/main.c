/* One-boot three-phase Pak RAS row-pair probe (SCO-225). */
#define main t64_ras_legacy_main
#include "../rdram_ras_probe/main.c"
#undef main

#include <inttypes.h>

#ifndef T64_RAS_ROWPAIR_BUILD_ID
#define T64_RAS_ROWPAIR_BUILD_ID "unbuilt"
#endif

#define PAK_RP_ROM_ID "t64_rdram_pak_ras_rowpair_v1"
#define PAK_RP_COUNT_HZ 46875000u
#define PAK_RP_TIMEOUT_TICKS (PAK_RP_COUNT_HZ * 60u)
#define PAK_RP_MI_MODE V32(0xA4300000u)
#define PAK_RP_RI_MODE V32(0xA4700000u)
#define PAK_RP_RI_CONFIG V32(0xA4700004u)
#define PAK_RP_RI_CURRENT_LOAD V32(0xA4700008u)
#define PAK_RP_RI_SELECT V32(0xA470000Cu)
#define PAK_RP_RI_REFRESH V32(0xA4700010u)
#define PAK_RP_RI_LATENCY V32(0xA4700014u)
#define PAK_RP_RI_RERROR V32(0xA4700018u)
#define PAK_RP_RI_WERROR V32(0xA470001Cu)
#define PAK_RP_KSEG0(phys) ((uintptr_t)(0x80000000u | (uint32_t)(phys)))
#define PAK_RP_KSEG1(phys) ((uintptr_t)(0xA0000000u | (uint32_t)(phys)))
#define PAK_RP_MODE_CURRENT_MASK 0x00C0C0C0u
#define PAK_RP_SLICE_COUNT 4u
#define PAK_RP_REG_COUNT 7u
#define PAK_RP_STACK_CANARY_WORDS 64u

#include "cases_gen.h"
#include "../common/t64_status.h"

static const unsigned g_pak_rp_chips[PAK_RP_SLICE_COUNT] = { 0, 2, 4, 6 };
static const unsigned g_pak_rp_expected_ids[PAK_RP_SLICE_COUNT] = { 0, 2, 4, 4 };
static const unsigned g_pak_rp_regs[PAK_RP_REG_COUNT] = { 2, 3, 4, 5, 6, 8, 9 };
static const char *const g_pak_rp_reg_names[PAK_RP_REG_COUNT] = {
    "delay", "mode", "ref_interval", "ref_row", "ras_interval", "addr_select", "manuf"
};

typedef struct {
    uint32_t ri_mode, ri_config, ri_current_load, ri_select, ri_refresh;
    uint32_t ri_latency, ri_rerror, ri_werror;
    uint32_t pi_lat, pi_pwd, pi_pgs, pi_rls;
} pak_rp_readback_t;

static uint32_t g_pak_rp_boot_rdram[PAK_RP_SLICE_COUNT][PAK_RP_REG_COUNT];
static uint32_t g_pak_rp_current_rdram[PAK_RP_SLICE_COUNT][PAK_RP_REG_COUNT];
static uint32_t g_pak_rp_current_ids[PAK_RP_SLICE_COUNT];
static uint32_t g_pak_rp_ref_row_diff_samples[PAK_RP_SLICE_COUNT];
static uint32_t g_pak_rp_mode_cc_diff_samples[PAK_RP_SLICE_COUNT];
static uint8_t g_pak_rp_hot[128] __attribute__((aligned(64)));
static volatile bool g_pak_rp_candidate_active;
static bool g_pak_rp_restore_attempted;
static bool g_pak_rp_restore_proven;
static uint32_t g_pak_rp_run_start;
static uint32_t g_pak_rp_samples;
static bool g_pak_rp_failed;

static uint32_t pak_rp_device_id(uint32_t v)
{
    return ((v >> 2) & 0x3Fu) | (((v >> 15) & 0x1FFu) << 6) | (((v >> 31) & 1u) << 15);
}

static pak_rp_readback_t pak_rp_readback(void)
{
    pak_rp_readback_t r = {
        .ri_mode = PAK_RP_RI_MODE,
        .ri_config = PAK_RP_RI_CONFIG,
        .ri_current_load = PAK_RP_RI_CURRENT_LOAD,
        .ri_select = PAK_RP_RI_SELECT,
        .ri_refresh = PAK_RP_RI_REFRESH,
        .ri_latency = PAK_RP_RI_LATENCY,
        .ri_rerror = PAK_RP_RI_RERROR,
        .ri_werror = PAK_RP_RI_WERROR,
        .pi_lat = PI_LAT_REG & 0xFFu,
        .pi_pwd = PI_PWD_REG & 0xFFu,
        .pi_pgs = PI_PGS_REG & 0xFu,
        .pi_rls = PI_RLS_REG & 0x3u,
    };
    return r;
}

static bool pak_rp_stable_readbacks(const pak_rp_readback_t *a, const pak_rp_readback_t *b)
{
    /* SCO-188 PHYS: RI_REFRESH bit 16 is a moving bank field; mask only
     * that bit while requiring every other readable RI/PI bit unchanged.
     * RI_CURRENT_LOAD is dynamic and RI_WERROR is write-only. */
    return a->ri_mode == b->ri_mode && a->ri_config == b->ri_config &&
           a->ri_select == b->ri_select &&
           ((a->ri_refresh ^ b->ri_refresh) & ~UINT32_C(0x00010000)) == 0u &&
           a->ri_latency == b->ri_latency && a->ri_rerror == b->ri_rerror &&
           a->pi_lat == b->pi_lat && a->pi_pwd == b->pi_pwd &&
           a->pi_pgs == b->pi_pgs && a->pi_rls == b->pi_rls;
}

static void pak_rp_emit_readback(const char *phase, const char *boundary,
                                 const pak_rp_readback_t *r)
{
    emit("T64RAS,READBACK,phase=%s,boundary=%s,ri_mode=%08" PRIx32 ",ri_config=%08" PRIx32
         ",ri_current_load=%08" PRIx32 ",ri_select=%08" PRIx32 ",ri_refresh=%08" PRIx32
         ",ri_latency=%08" PRIx32 ",ri_rerror=%08" PRIx32 ",ri_werror=%08" PRIx32
         ",pi_lat=%" PRIu32 ",pi_pwd=%" PRIu32 ",pi_pgs=%" PRIu32 ",pi_rls=%" PRIu32 "\n",
         phase, boundary, r->ri_mode, r->ri_config, r->ri_current_load, r->ri_select,
         r->ri_refresh, r->ri_latency, r->ri_rerror, r->ri_werror,
         r->pi_lat, r->pi_pwd, r->pi_pgs, r->pi_rls);
}

static void pak_rp_read_snapshot(uint32_t out[PAK_RP_SLICE_COUNT][PAK_RP_REG_COUNT],
                                 uint32_t ids[PAK_RP_SLICE_COUNT])
{
    for (unsigned slice = 0; slice < PAK_RP_SLICE_COUNT; ++slice) {
        unsigned chip = g_pak_rp_chips[slice];
        ids[slice] = pak_rp_device_id(rdram_reg_read(chip, 1u));
        for (unsigned reg = 0; reg < PAK_RP_REG_COUNT; ++reg)
            out[slice][reg] = rdram_reg_read(chip, g_pak_rp_regs[reg]);
    }
}

static void pak_rp_emit_snapshot(const char *phase, const char *boundary,
                                 const uint32_t regs[PAK_RP_SLICE_COUNT][PAK_RP_REG_COUNT],
                                 const uint32_t ids[PAK_RP_SLICE_COUNT])
{
    for (unsigned slice = 0; slice < PAK_RP_SLICE_COUNT; ++slice) {
        char fields[420];
        int used = snprintf(fields, sizeof(fields),
                            "T64RAS,RDRAM,phase=%s,boundary=%s,slice=%u,selector=%u,chip=%u,id=%" PRIu32,
                            phase, boundary, slice, slice * 2u, g_pak_rp_chips[slice], ids[slice]);
        if (used < 0 || (size_t)used >= sizeof(fields)) {
            g_pak_rp_failed = true;
            return;
        }
        for (unsigned reg = 0; reg < PAK_RP_REG_COUNT; ++reg) {
            int n = snprintf(fields + used, sizeof(fields) - (size_t)used, ",%s=%08" PRIx32,
                             g_pak_rp_reg_names[reg], regs[slice][reg]);
            if (n < 0 || (size_t)n >= sizeof(fields) - (size_t)used) {
                g_pak_rp_failed = true;
                return;
            }
            used += n;
        }
        emit("%s\n", fields);
    }
}

static bool pak_rp_ids_expected(const uint32_t ids[PAK_RP_SLICE_COUNT])
{
    for (unsigned i = 0; i < PAK_RP_SLICE_COUNT; ++i)
        if (ids[i] != g_pak_rp_expected_ids[i]) return false;
    return true;
}

/* Count every emitted non-boot snapshot that differs in an intentionally ignored field. */
static void pak_rp_count_dynamic_differences(void)
{
    for (unsigned slice = 0; slice < PAK_RP_SLICE_COUNT; ++slice) {
        if (g_pak_rp_boot_rdram[slice][3] != g_pak_rp_current_rdram[slice][3])
            ++g_pak_rp_ref_row_diff_samples[slice];
        uint32_t mode_diff_as_read = bswap32(
            g_pak_rp_boot_rdram[slice][1] ^ g_pak_rp_current_rdram[slice][1]);
        if ((mode_diff_as_read & PAK_RP_MODE_CURRENT_MASK) != 0u)
            ++g_pak_rp_mode_cc_diff_samples[slice];
    }
}

static bool pak_rp_other_rdram_same(void)
{
    for (unsigned slice = 0; slice < PAK_RP_SLICE_COUNT; ++slice) {
        for (unsigned reg = 0; reg < PAK_RP_REG_COUNT; ++reg) {
            unsigned reg_num = g_pak_rp_regs[reg];
            /* REF_ROW is a moving cursor; RAS_INTERVAL is checked exactly below. */
            if (reg_num == 5u || reg_num == 6u) continue;
            uint32_t diff = g_pak_rp_boot_rdram[slice][reg] ^ g_pak_rp_current_rdram[slice][reg];
            if (reg_num == 3u) {
                /* Apply 0x00C0C0C0 in register/as-read order, preserving logged raw words. */
                diff = bswap32(diff);
                if ((diff & ~PAK_RP_MODE_CURRENT_MASK) != 0u) return false;
            } else if (diff != 0u) {
                return false;
            }
        }
    }
    return true;
}

static bool pak_rp_ras_expected(uint32_t expected)
{
    for (unsigned slice = 0; slice < PAK_RP_SLICE_COUNT; ++slice) {
        uint32_t value = g_pak_rp_current_rdram[slice][4];
        uint32_t want = (slice == 2u || slice == 3u) ? expected : RAS_EXPECTED;
        if (value != want) return false;
    }
    return true;
}

static bool pak_rp_boundary(const char *phase, const char *boundary, uint32_t expected_ras,
                            const pak_rp_readback_t *boot_readback,
                            volatile uint32_t stack_canary[PAK_RP_STACK_CANARY_WORDS])
{
    pak_rp_readback_t rb = pak_rp_readback();
    pak_rp_read_snapshot(g_pak_rp_current_rdram, g_pak_rp_current_ids);
    pak_rp_count_dynamic_differences();
    emit("T64RAS,PHASE,phase=%s,boundary=%s,expected_ras=%08" PRIx32 "\n",
         phase, boundary, expected_ras);
    pak_rp_emit_readback(phase, boundary, &rb);
    pak_rp_emit_snapshot(phase, boundary, g_pak_rp_current_rdram, g_pak_rp_current_ids);
    bool stack_ok = true;
    for (unsigned i = 0; i < PAK_RP_STACK_CANARY_WORDS; ++i)
        if (stack_canary[i] != (UINT32_C(0x53AC0000) ^ (i * UINT32_C(0x01010101)))) stack_ok = false;
    bool pass = pak_rp_stable_readbacks(boot_readback, &rb) && pak_rp_ids_expected(g_pak_rp_current_ids) &&
                pak_rp_other_rdram_same() && pak_rp_ras_expected(expected_ras) &&
                island_canary_check() && stack_ok && VI_CONTROL_REG == 0u;
    emit("T64RAS,STATE,phase=%s,boundary=%s,readbacks_same=%u,rdram_other_same=%u,ras_expected=%u,"
         "device_ids_expected=%u,island_canary=%u,stack_canary=%u,vi_off=%u,pass=%u,"
         "ref_row_diff_chip0=%" PRIu32 ",ref_row_diff_chip2=%" PRIu32
         ",ref_row_diff_chip4=%" PRIu32 ",ref_row_diff_chip6=%" PRIu32
         ",mode_cc_diff_chip0=%" PRIu32 ",mode_cc_diff_chip2=%" PRIu32
         ",mode_cc_diff_chip4=%" PRIu32 ",mode_cc_diff_chip6=%" PRIu32 "\n",
         phase, boundary, pak_rp_stable_readbacks(boot_readback, &rb) ? 1u : 0u,
         pak_rp_other_rdram_same() ? 1u : 0u, pak_rp_ras_expected(expected_ras) ? 1u : 0u,
         pak_rp_ids_expected(g_pak_rp_current_ids) ? 1u : 0u, island_canary_check() ? 1u : 0u,
         stack_ok ? 1u : 0u, VI_CONTROL_REG == 0u ? 1u : 0u, pass ? 1u : 0u,
         g_pak_rp_ref_row_diff_samples[0], g_pak_rp_ref_row_diff_samples[1],
         g_pak_rp_ref_row_diff_samples[2], g_pak_rp_ref_row_diff_samples[3],
         g_pak_rp_mode_cc_diff_samples[0], g_pak_rp_mode_cc_diff_samples[1],
         g_pak_rp_mode_cc_diff_samples[2], g_pak_rp_mode_cc_diff_samples[3]);
    return pass && !g_pak_rp_failed;
}

static uint32_t pak_rp_xorshift32(uint32_t state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void pak_rp_make_order(unsigned rep, unsigned order[PAK_RP_CASE_COUNT])
{
    uint32_t state = PAK_RP_SEED ^ (0x9E3779B9u * (rep + 1u));
    for (unsigned i = 0; i < PAK_RP_CASE_COUNT; ++i) order[i] = i;
    for (unsigned i = PAK_RP_CASE_COUNT - 1u; i > 0u; --i) {
        state = pak_rp_xorshift32(state);
        unsigned j = state % (i + 1u);
        unsigned tmp = order[i]; order[i] = order[j]; order[j] = tmp;
    }
}

static bool pak_rp_control_first(const char *name, unsigned rep)
{
    uint32_t state = PAK_RP_SEED ^ rep;
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p)
        state = pak_rp_xorshift32(state ^ *p);
    return (state & 1u) != 0u;
}

static uint32_t pak_rp_init_word(uint32_t phys)
{
    return 0x13570000u ^ (phys * 0x9E3779B9u);
}

static uint32_t pak_rp_store_word(uint32_t operation)
{
    return 0xA5000000u ^ (operation * 0x9E3779B9u);
}

static uint32_t pak_rp_crc_word_be(uint32_t crc, uint32_t value)
{
    const uint8_t bytes[4] = {
        (uint8_t)(value >> 24), (uint8_t)(value >> 16),
        (uint8_t)(value >> 8), (uint8_t)value,
    };
    return crc_update(crc, bytes, sizeof(bytes));
}

static void pak_rp_initialize_hot(void)
{
    volatile uint32_t *hot = (volatile uint32_t *)PAK_RP_KSEG0((uintptr_t)g_pak_rp_hot);
    for (unsigned i = 0; i < sizeof(g_pak_rp_hot) / sizeof(uint32_t); ++i)
        hot[i] = 0x10203040u ^ (i * 0x01010101u);
}

static void pak_rp_initialize_target(const pak_rp_case_t *c)
{
    V32(PAK_RP_KSEG1(c->address)) = pak_rp_init_word(c->address);
    V32(PAK_RP_KSEG1(c->aux)) = pak_rp_init_word(c->aux);
}

static uint32_t __attribute__((noinline)) pak_rp_kernel(uintptr_t p0, uintptr_t p1,
                                                        uint32_t operations, uint8_t mode)
{
    volatile uint32_t *a = (volatile uint32_t *)p0;
    volatile uint32_t *b = (volatile uint32_t *)p1;
    uint32_t sum = 0;
    for (uint32_t i = 0; i < operations; ++i) {
        volatile uint32_t *p = (i & 1u) ? b : a;
        if (mode == PAK_RP_STORE) *p = pak_rp_store_word(i);
        else sum += *p;
    }
    g_sink ^= sum;
    return sum;
}

static uint32_t pak_rp_digest(const pak_rp_case_t *c, bool is_null, bool *ok)
{
    uintptr_t p0 = is_null ? PAK_RP_KSEG0((uintptr_t)g_pak_rp_hot) : PAK_RP_KSEG1(c->address);
    uintptr_t p1 = is_null ? p0 + 64u : PAK_RP_KSEG1(c->aux);
    uint32_t crc = 0;
    *ok = true;
    if (c->mode == PAK_RP_LOAD) {
        for (uint32_t i = 0; i < PAK_RP_OPERATIONS; ++i) {
            uint32_t expected = is_null
                ? (0x10203040u ^ ((i & 1u ? 16u : 0u) * 0x01010101u))
                : pak_rp_init_word((i & 1u) ? c->aux : c->address);
            uint32_t actual = V32((i & 1u) ? p1 : p0);
            if (actual != expected) *ok = false;
            crc = pak_rp_crc_word_be(crc, actual);
        }
    } else {
        uint32_t a = V32(p0), b = V32(p1);
        uint32_t expect_a = pak_rp_store_word(PAK_RP_OPERATIONS - 2u);
        uint32_t expect_b = pak_rp_store_word(PAK_RP_OPERATIONS - 1u);
        if (a != expect_a || b != expect_b) *ok = false;
        crc = pak_rp_crc_word_be(crc, a);
        crc = pak_rp_crc_word_be(crc, b);
    }
    return crc;
}

static bool pak_rp_sample(const char *phase, unsigned case_index, unsigned rep,
                          unsigned slot, bool is_null)
{
    const pak_rp_case_t *c = &g_pak_rp_cases[case_index];
    if (is_null) pak_rp_initialize_hot(); else pak_rp_initialize_target(c);
    uintptr_t p0 = is_null ? PAK_RP_KSEG0((uintptr_t)g_pak_rp_hot) : PAK_RP_KSEG1(c->address);
    uintptr_t p1 = is_null ? p0 + 64u : PAK_RP_KSEG1(c->aux);
    disable_interrupts();
    uint32_t start = C0_COUNT();
    pak_rp_kernel(p0, p1, PAK_RP_OPERATIONS, c->mode);
    uint32_t end = C0_COUNT();
    enable_interrupts();
    bool data_ok;
    uint32_t digest = pak_rp_digest(c, is_null, &data_ok);
    uint32_t ticks = end - start;
    emit("T64RAS,SAMPLE,phase=%s,rep=%u,case=%s,pair=%s,role=%s,order=%u,mode=%s,operations=%u,"
         "start=%" PRIu32 ",end=%" PRIu32 ",ticks=%" PRIu32 ",address=%08" PRIx32
         ",aux=%08" PRIx32 ",digest=%08" PRIx32 ",status=%u\n",
         phase, rep, c->name, c->pair, is_null ? "null" : "target", slot,
         c->mode == PAK_RP_LOAD ? "load" : "store", PAK_RP_OPERATIONS,
         start, end, ticks, c->address, c->aux, digest, data_ok ? 1u : 0u);
    ++g_pak_rp_samples;
    if (!data_ok) g_pak_rp_failed = true;
    if ((uint32_t)(C0_COUNT() - g_pak_rp_run_start) > PAK_RP_TIMEOUT_TICKS)
        g_pak_rp_failed = true;
    return data_ok && !g_pak_rp_failed;
}

static bool pak_rp_phase(const char *phase,
                        volatile uint32_t stack_canary[PAK_RP_STACK_CANARY_WORDS],
                        const pak_rp_readback_t *boot_readback, uint32_t expected_ras)
{
    unsigned order[PAK_RP_CASE_COUNT];
    pak_rp_make_order(0u, order);
    for (unsigned rep = 0; rep < PAK_RP_REPS; ++rep) {
        pak_rp_make_order(rep, order);
        char names[700];
        size_t used = 0;
        names[0] = '\0';
        for (unsigned pos = 0; pos < PAK_RP_CASE_COUNT; ++pos) {
            int n = snprintf(names + used, sizeof(names) - used, "%s%s",
                             pos ? ":" : "", g_pak_rp_cases[order[pos]].name);
            if (n < 0 || (size_t)n >= sizeof(names) - used) return false;
            used += (size_t)n;
        }
        emit("T64RAS,ORDER,phase=%s,rep=%u,names=%s\n", phase, rep, names);
        for (unsigned pos = 0; pos < PAK_RP_CASE_COUNT; ++pos) {
            unsigned ci = order[pos];
            bool null_first = pak_rp_control_first(g_pak_rp_cases[ci].name, rep);
            bool first_ok = pak_rp_sample(phase, ci, rep, 0u, null_first);
            bool second_ok = pak_rp_sample(phase, ci, rep, 1u, !null_first);
            if (!first_ok || !second_ok) return false;
        }
        if (!pak_rp_boundary(phase, "rep_end", expected_ras, boot_readback, stack_canary))
            return false;
    }
    return true;
}

static bool pak_rp_restore_and_readback(const char *reason)
{
    if (g_pak_rp_restore_attempted) return false;
    g_pak_rp_restore_attempted = true;
    bool write_ok = ras_restore(4u);
    pak_rp_read_snapshot(g_pak_rp_current_rdram, g_pak_rp_current_ids);
    bool pass = write_ok && pak_rp_ids_expected(g_pak_rp_current_ids);
    for (unsigned i = 0; i < PAK_RP_SLICE_COUNT; ++i)
        pass = pass && g_pak_rp_current_rdram[i][4] == RAS_EXPECTED;
    emit("T64RAS,RESTORE,reason=%s,attempted=1,write_ok=%u,rb0=%08" PRIx32 ",rb2=%08" PRIx32
         ",rb4=%08" PRIx32 ",rb6=%08" PRIx32 ",pass=%u\n",
         reason, write_ok ? 1u : 0u, g_pak_rp_current_rdram[0][4], g_pak_rp_current_rdram[1][4],
         g_pak_rp_current_rdram[2][4], g_pak_rp_current_rdram[3][4], pass ? 1u : 0u);
    if (pass) g_pak_rp_candidate_active = false;
    g_pak_rp_restore_proven = pass;
    return pass;
}

static void __attribute__((noreturn)) pak_rp_finish(bool passed, const char *reason)
{
    if (!passed && g_pak_rp_candidate_active) {
        bool restored = pak_rp_restore_and_readback(reason);
        if (!restored) reason = "failed_restore";
    }
    if (!passed) emit("T64RAS,ERROR,reason=%s,restore_attempted=%u,restore_pass=%u\n",
                      reason, g_pak_rp_restore_attempted ? 1u : 0u,
                      g_pak_rp_restore_proven ? 1u : 0u);
    debugf("T64RAS,DONE,status=%s,phases=%u,samples=%" PRIu32 ",lines=%u,crc32=%08" PRIx32
           ",restore_pass=%u,ref_row_diff_chip0=%" PRIu32 ",ref_row_diff_chip2=%" PRIu32
           ",ref_row_diff_chip4=%" PRIu32 ",ref_row_diff_chip6=%" PRIu32
           ",mode_cc_diff_chip0=%" PRIu32 ",mode_cc_diff_chip2=%" PRIu32
           ",mode_cc_diff_chip4=%" PRIu32 ",mode_cc_diff_chip6=%" PRIu32 "\n",
           passed ? "passed" : "failed", passed ? 3u : 0u,
           g_pak_rp_samples, g_out_lines, g_out_crc,
           g_pak_rp_restore_proven ? 1u : 0u,
           g_pak_rp_ref_row_diff_samples[0], g_pak_rp_ref_row_diff_samples[1],
           g_pak_rp_ref_row_diff_samples[2], g_pak_rp_ref_row_diff_samples[3],
           g_pak_rp_mode_cc_diff_samples[0], g_pak_rp_mode_cc_diff_samples[1],
           g_pak_rp_mode_cc_diff_samples[2], g_pak_rp_mode_cc_diff_samples[3]);
    fflush(stderr);
    wait_for_host_reboot();
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("rdram_pak_ras_rowpair_probe", T64_BUILD_SHA);
    if (!confine_runtime_to_island()) return 2;
    bool usb = debug_init_usblog();
    sc64aux_init(NULL);
    wait_ms(3000);
    crc_init();
    g_out_crc = 0u;
    g_out_lines = 0u;
    g_pak_rp_run_start = C0_COUNT();
    uint32_t memory_size = (uint32_t)get_memory_size();
    uint32_t vi_boot = VI_CONTROL_REG;
    debugf("T64RAS,START,rom=%s,build_id=%s,artifact_evidence=HOST,artifact_cleanliness=UNCLEAN,"
           "no_physical_execution=1,no_speed_claim=1,no_independent_review=1\n",
           PAK_RP_ROM_ID, T64_RAS_ROWPAIR_BUILD_ID);
    emit("T64RAS,META,schema=t64_rdram_pak_ras_rowpair_v1,count_hz=%u,memory_size=%" PRIu32
         ",expanded=%u,reps=%u,cases=%u,operations=%u,seed=0x%08x,usb_log=%u,vi_boot=%08" PRIx32
         ",boot_tuple=1/7/10/4,candidate_tuple=1/2/2/2,boot_raw=%08" PRIx32
         ",candidate_raw=%08" PRIx32 "\n",
         PAK_RP_COUNT_HZ, memory_size, is_memory_expanded() ? 1u : 0u,
         PAK_RP_REPS, PAK_RP_CASE_COUNT, PAK_RP_OPERATIONS, PAK_RP_SEED,
         usb ? 1u : 0u, vi_boot, RAS_EXPECTED, ras_make((uint32_t[NFIELD]){1u, 2u, 2u, 2u}));
    if (!usb || memory_size != 8u * MIB || !is_memory_expanded() ||
        (MI_VERSION_REG & 0xFFu) == 1u) {
        emit("T64RAS,ERROR,reason=usb_memory_expansion_or_mi_preflight_failed,restore_attempted=0\n");
        pak_rp_finish(false, "preflight_failed");
    }
    VI_CONTROL_REG = 0u;
    if (VI_CONTROL_REG != 0u) pak_rp_finish(false, "vi_disable_failed");
    island_canary_init();
    if (!island_canary_check()) pak_rp_finish(false, "island_canary_init_failed");

    for (unsigned i = 0; i < PAK_RP_SLICE_COUNT; ++i) {
        unsigned chip = g_pak_rp_chips[i];
        uint32_t ras = rdram_reg_read(chip, REG_RAS);
        if (ras != RAS_EXPECTED) pak_rp_finish(false, "initial_boot_ras_readback_mismatch");
        g_ras_boot[chip] = ras;
    }
    g_ras_known = true;
    g_pak_rp_restore_proven = true;
    sc64aux_set_reboot_hook(ras_restore_duts_raw);
    t64_crash_recovery_set_pre_crash_hook(ras_restore_duts_raw);

    pak_rp_readback_t boot_readback = pak_rp_readback();
    pak_rp_read_snapshot(g_pak_rp_boot_rdram, g_pak_rp_current_ids);
    memcpy(g_pak_rp_current_rdram, g_pak_rp_boot_rdram, sizeof(g_pak_rp_boot_rdram));
    if (!pak_rp_ids_expected(g_pak_rp_current_ids)) pak_rp_finish(false, "unexpected_rdram_device_map");
    pak_rp_emit_readback("boot", "initial", &boot_readback);
    pak_rp_emit_snapshot("boot", "initial", g_pak_rp_boot_rdram, g_pak_rp_current_ids);
    volatile uint32_t stack_canary[PAK_RP_STACK_CANARY_WORDS] __attribute__((aligned(64)));
    for (unsigned i = 0; i < PAK_RP_STACK_CANARY_WORDS; ++i)
        stack_canary[i] = UINT32_C(0x53AC0000) ^ (i * UINT32_C(0x01010101));
    pak_rp_initialize_hot();

    if (!pak_rp_boundary("stock", "start", RAS_EXPECTED, &boot_readback, stack_canary))
        pak_rp_finish(false, "stock_phase_start_state_mismatch");
    if (!pak_rp_phase("stock", stack_canary, &boot_readback, RAS_EXPECTED))
        pak_rp_finish(false, "stock_phase_integrity_or_timeout_failure");
    if (!pak_rp_boundary("stock", "end", RAS_EXPECTED, &boot_readback, stack_canary))
        pak_rp_finish(false, "stock_phase_end_state_mismatch");

    uint32_t candidate_raw = ras_make((uint32_t[NFIELD]){1u, 2u, 2u, 2u});
    g_pak_rp_candidate_active = true;
    g_pak_rp_restore_proven = false;
    bool candidate_write_ok = ras_write(4u, candidate_raw);
    pak_rp_read_snapshot(g_pak_rp_current_rdram, g_pak_rp_current_ids);
    bool candidate_readback_ok = candidate_write_ok && pak_rp_ids_expected(g_pak_rp_current_ids) &&
        g_pak_rp_current_rdram[0][4] == RAS_EXPECTED &&
        g_pak_rp_current_rdram[1][4] == RAS_EXPECTED &&
        g_pak_rp_current_rdram[2][4] == candidate_raw &&
        g_pak_rp_current_rdram[3][4] == candidate_raw;
    emit("T64RAS,WRITE,phase=candidate,selector=4,tuple=1/2/2/2,raw=%08" PRIx32
         ",rb0=%08" PRIx32 ",rb2=%08" PRIx32 ",rb4=%08" PRIx32 ",rb6=%08" PRIx32
         ",pass=%u\n", candidate_raw, g_pak_rp_current_rdram[0][4],
         g_pak_rp_current_rdram[1][4], g_pak_rp_current_rdram[2][4],
         g_pak_rp_current_rdram[3][4], candidate_readback_ok ? 1u : 0u);
    if (!candidate_readback_ok) pak_rp_finish(false, "candidate_readback_failed");
    if (!pak_rp_boundary("candidate", "start", candidate_raw, &boot_readback, stack_canary))
        pak_rp_finish(false, "candidate_phase_start_state_mismatch");
    if (!pak_rp_phase("candidate", stack_canary, &boot_readback, candidate_raw))
        pak_rp_finish(false, "candidate_phase_integrity_or_timeout_failure");
    if (!pak_rp_boundary("candidate", "end", candidate_raw, &boot_readback, stack_canary))
        pak_rp_finish(false, "candidate_phase_end_state_mismatch");

    bool restored = pak_rp_restore_and_readback("phase_transition");
    if (!restored) pak_rp_finish(false, "failed_restore");
    if (!pak_rp_boundary("restored", "start", RAS_EXPECTED, &boot_readback, stack_canary))
        pak_rp_finish(false, "restored_phase_start_state_mismatch");
    if (!pak_rp_phase("restored", stack_canary, &boot_readback, RAS_EXPECTED))
        pak_rp_finish(false, "restored_phase_integrity_or_timeout_failure");
    if (!pak_rp_boundary("restored", "end", RAS_EXPECTED, &boot_readback, stack_canary))
        pak_rp_finish(false, "restored_phase_end_state_mismatch");

    pak_rp_finish(true, "passed");
}
