/* Matched uncached RDRAM row-pair probe. No RI or PI timing writes. */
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

#ifndef T64_ROWPAIR_BUILD_ID
#define T64_ROWPAIR_BUILD_ID "unbuilt"
#endif

#define ROM_ID "t64_rdram_rowpair_probe_v1"
#define COUNT_HZ_NOMINAL 46875000u
#define MIB 1048576u
#define VI_CONTROL_REG V32(0xA4400000u)
#define VI_V_SYNC_REG V32(0xA440000Cu)
#define VI_V_CURRENT_REG V32(0xA4400010u)
#define MI_MODE_REG V32(0xA4300000u)
#define PI_LAT_REG V32(0xA4600014u)
#define PI_PWD_REG V32(0xA4600018u)
#define PI_PGS_REG V32(0xA460001Cu)
#define PI_RLS_REG V32(0xA4600020u)
#define RI_MODE_REG V32(0xA4700000u)
#define RI_CONFIG_REG V32(0xA4700004u)
#define RI_CURRENT_LOAD_REG V32(0xA4700008u)
#define RI_SELECT_REG V32(0xA470000Cu)
#define RI_REFRESH_REG V32(0xA4700010u)
#define RI_LATENCY_REG V32(0xA4700014u)
#define RI_RERROR_REG V32(0xA4700018u)
#define RI_WERROR_REG V32(0xA470001Cu)
#define V32(a) (*(volatile uint32_t *)(uintptr_t)(a))
#define KSEG1(phys) ((uintptr_t)(0xA0000000u | (uint32_t)(phys)))
#define KSEG0(phys) ((uintptr_t)(0x80000000u | (uint32_t)(phys)))
#define VI_COUNT_MASK 0x3FFu
#define CAL_WRAP_COUNT 120u
#define CAL_TIMEOUT_TICKS (COUNT_HZ_NOMINAL * 5u)
#define CAL_START_THRESHOLD 100u
#define HEAP_LIMIT 0x00080000u
#define STACK_FLOOR 0x007E0000u
#define STACK_CEILING 0x00800000u
enum { SLICE_COUNT = 4, RDRAM_REG_COUNT = 7 };
static const unsigned g_slice_chip[SLICE_COUNT] = { 0, 2, 4, 6 };
static const unsigned g_expected_ids[SLICE_COUNT] = { 0, 2, 4, 4 };
static const unsigned g_rdram_regs[RDRAM_REG_COUNT] = { 2, 3, 4, 5, 6, 8, 9 };
static const char *const g_rdram_names[RDRAM_REG_COUNT] = {
    "delay", "mode", "ref_interval", "ref_row", "ras_interval", "addr_select", "manuf"
};

typedef struct {
    uint32_t ri_mode, ri_config, ri_current_load, ri_select, ri_refresh;
    uint32_t ri_latency, ri_rerror, ri_werror;
    uint32_t pi_lat, pi_pwd, pi_pgs, pi_rls;
} readback_t;

static uint8_t g_status[ROWPAIR_CASE_COUNT][ROWPAIR_REPS][2];
static uint32_t g_rdram_boot[SLICE_COUNT][RDRAM_REG_COUNT];
static uint32_t g_rdram_end[SLICE_COUNT][RDRAM_REG_COUNT];
static uint32_t g_device_ids[SLICE_COUNT];
static uint32_t g_crc_table[256];
static uint32_t g_output_crc;
static volatile uint32_t g_sink;
static bool g_failed;
static uint8_t g_hot[128] __attribute__((aligned(64)));
extern char *__heap_top;

static void emit(const char *kind, const char *fields, bool checksummed);

static uint32_t count_read(void) { return C0_COUNT(); }

static uint32_t bswap32(uint32_t value)
{
    return (value >> 24) | ((value >> 8) & 0x0000FF00u) |
           ((value << 8) & 0x00FF0000u) | (value << 24);
}

static uint32_t decode_device_id(uint32_t swapped)
{
    return ((swapped >> 2) & 0x3Fu) | (((swapped >> 15) & 0x1FFu) << 6) |
           (((swapped >> 31) & 1u) << 15);
}

static uint32_t rdram_reg_raw(unsigned chip, unsigned reg)
{
    uintptr_t address = (uintptr_t)(0xA3F00000u + (chip << 10) + (reg << 2));
    if (reg & 1u) MI_MODE_REG = 0x2000u;
    uint32_t value = V32(address);
    if (reg & 1u) MI_MODE_REG = 0x1000u;
    return value;
}

static void read_rdram_snapshot(uint32_t out[SLICE_COUNT][RDRAM_REG_COUNT],
                                uint32_t ids[SLICE_COUNT])
{
    for (unsigned slice = 0; slice < SLICE_COUNT; ++slice) {
        unsigned chip = g_slice_chip[slice];
        ids[slice] = decode_device_id(bswap32(rdram_reg_raw(chip, 1u)));
        for (unsigned reg = 0; reg < RDRAM_REG_COUNT; ++reg)
            out[slice][reg] = rdram_reg_raw(chip, g_rdram_regs[reg]);
    }
}

static void emit_rdram_snapshot(const char *snapshot,
                               const uint32_t regs[SLICE_COUNT][RDRAM_REG_COUNT],
                               const uint32_t ids[SLICE_COUNT])
{
    char fields[500];
    for (unsigned slice = 0; slice < SLICE_COUNT; ++slice) {
        int used = snprintf(fields, sizeof(fields),
                            "snapshot=%s,slice=%u,selector=%u,chip=%u,id=%" PRIu32,
                            snapshot, slice, slice * 2u, g_slice_chip[slice], ids[slice]);
        if (used < 0 || (size_t)used >= sizeof(fields)) { g_failed = true; return; }
        for (unsigned reg = 0; reg < RDRAM_REG_COUNT; ++reg) {
            int n = snprintf(fields + used, sizeof(fields) - (size_t)used, ",%s=%08" PRIx32,
                             g_rdram_names[reg], regs[slice][reg]);
            if (n < 0 || (size_t)n >= sizeof(fields) - (size_t)used) {
                g_failed = true;
                return;
            }
            used += n;
        }
        emit("RDRAM", fields, true);
    }
}

static bool rdram_ids_expected(const uint32_t ids[SLICE_COUNT])
{
    for (unsigned slice = 0; slice < SLICE_COUNT; ++slice)
        if (ids[slice] != g_expected_ids[slice]) return false;
    return true;
}

static bool rdram_static_same(void)
{
    for (unsigned slice = 0; slice < SLICE_COUNT; ++slice) {
        if (g_device_ids[slice] != g_expected_ids[slice]) return false;
        for (unsigned reg = 0; reg < RDRAM_REG_COUNT; ++reg) {
            if (g_rdram_regs[reg] == 5u) continue; /* REF_ROW is a moving cursor. */
            /* MODE current-control field (bits 6,7,14,15,22,23) moves with no stores (SCO-164). */
            uint32_t ignore = g_rdram_regs[reg] == 3u ? 0x00C0C0C0u : 0u;
            if (((g_rdram_boot[slice][reg] ^ g_rdram_end[slice][reg]) & ~ignore) != 0u) return false;
        }
    }
    return true;
}

static uint32_t crc_update(uint32_t crc, const uint8_t *data, size_t size)
{
    crc = ~crc;
    for (size_t i = 0; i < size; ++i)
        crc = (crc >> 8) ^ g_crc_table[(crc ^ data[i]) & 0xFFu];
    return ~crc;
}

static uint32_t crc_word_be(uint32_t crc, uint32_t value)
{
    const uint8_t bytes[4] = {
        (uint8_t)(value >> 24), (uint8_t)(value >> 16),
        (uint8_t)(value >> 8), (uint8_t)value,
    };
    return crc_update(crc, bytes, sizeof(bytes));
}

static void crc_init(void)
{
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (unsigned b = 0; b < 8u; ++b)
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(c & 1u));
        g_crc_table[i] = c;
    }
}

static void emit(const char *kind, const char *fields, bool checksummed)
{
    char line[1400];
    int n = snprintf(line, sizeof(line), "T64RDRAMROWPAIR,%s%s%s\n", kind,
                     fields && *fields ? "," : "", fields && *fields ? fields : "");
    if (n < 0 || (size_t)n >= sizeof(line)) {
        debugf("T64RDRAMROWPAIR,ERROR,record_overflow,kind=%s\n", kind);
        g_failed = true;
        return;
    }
    debugf("%s", line);
    if (checksummed)
        g_output_crc = crc_update(g_output_crc, (const uint8_t *)line, (size_t)n);
}

static uint32_t xorshift32(uint32_t state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void make_order(unsigned rep, unsigned order[ROWPAIR_CASE_COUNT])
{
    uint32_t state = ROWPAIR_SEED ^ (0x9E3779B9u * (rep + 1u));
    for (unsigned i = 0; i < ROWPAIR_CASE_COUNT; ++i)
        order[i] = i;
    for (unsigned i = ROWPAIR_CASE_COUNT - 1u; i > 0u; --i) {
        state = xorshift32(state);
        unsigned j = state % (i + 1u);
        unsigned tmp = order[i]; order[i] = order[j]; order[j] = tmp;
    }
}

static bool control_first_for_rep(const char *name, unsigned rep)
{
    uint32_t state = ROWPAIR_SEED ^ rep;
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p)
        state = xorshift32(state ^ *p);
    return (state & 1u) != 0u;
}

static uint32_t init_word(uint32_t phys)
{
    return 0x13570000u ^ (phys * 0x9E3779B9u);
}

static uint32_t store_word(uint32_t operation)
{
    return 0xA5000000u ^ (operation * 0x9E3779B9u);
}

static void initialize_hot_pair(void)
{
    volatile uint32_t *hot = (volatile uint32_t *)KSEG0((uintptr_t)g_hot);
    for (unsigned i = 0; i < sizeof(g_hot) / sizeof(uint32_t); ++i)
        hot[i] = 0x10203040u ^ (i * 0x01010101u);
}

static void initialize_target_pair(const rowpair_case_t *c)
{
    V32(KSEG1(c->address)) = init_word(c->address);
    V32(KSEG1(c->aux)) = init_word(c->aux);
}

/* One loop and one address-selection path for uncached targets and the hot null. */
static uint32_t __attribute__((noinline)) pair_kernel(uintptr_t p0, uintptr_t p1,
                                                       uint32_t operations, uint8_t mode)
{
    volatile uint32_t *a = (volatile uint32_t *)p0;
    volatile uint32_t *b = (volatile uint32_t *)p1;
    uint32_t sum = 0;
    for (uint32_t i = 0; i < operations; ++i) {
        volatile uint32_t *p = (i & 1u) ? b : a;
        if (mode == ROWPAIR_STORE)
            *p = store_word(i);
        else
            sum += *p;
    }
    g_sink ^= sum;
    return sum;
}

static uint32_t sample_digest(const rowpair_case_t *c, bool is_null, uint8_t role,
                              bool *ok)
{
    uintptr_t p0 = is_null ? KSEG0((uintptr_t)g_hot) : KSEG1(c->address);
    uintptr_t p1 = is_null ? p0 + 64u : KSEG1(c->aux);
    uint32_t crc = 0;
    *ok = true;
    if (c->mode == ROWPAIR_LOAD) {
        for (uint32_t i = 0; i < ROWPAIR_OPERATIONS; ++i) {
            uint32_t expected = is_null
                ? (0x10203040u ^ ((i & 1u ? 16u : 0u) * 0x01010101u))
                : init_word((i & 1u) ? c->aux : c->address);
            uint32_t actual = V32((i & 1u) ? p1 : p0);
            if (actual != expected) *ok = false;
            crc = crc_word_be(crc, actual);
        }
    } else {
        uint32_t a = V32(p0), b = V32(p1);
        uint32_t expected_a = store_word(ROWPAIR_OPERATIONS - 2u);
        uint32_t expected_b = store_word(ROWPAIR_OPERATIONS - 1u);
        if (a != expected_a || b != expected_b) *ok = false;
        crc = crc_word_be(crc, a);
        crc = crc_word_be(crc, b);
    }
    (void)role;
    return crc;
}

static bool run_sample(unsigned case_index, unsigned rep, unsigned slot, bool is_null,
                       unsigned sample_order)
{
    const rowpair_case_t *c = &g_cases[case_index];
    uint32_t start, end;
    bool data_ok;
    if (is_null)
        initialize_hot_pair();
    else
        initialize_target_pair(c);
    uintptr_t p0 = is_null ? KSEG0((uintptr_t)g_hot) : KSEG1(c->address);
    uintptr_t p1 = is_null ? p0 + 64u : KSEG1(c->aux);
    disable_interrupts();
    start = count_read();
    pair_kernel(p0, p1, ROWPAIR_OPERATIONS, c->mode);
    end = count_read();
    enable_interrupts();
    uint32_t digest = sample_digest(c, is_null, 0u, &data_ok);
    g_status[case_index][rep][slot] = data_ok ? 1u : 0u;
    char fields[300];
    snprintf(fields, sizeof(fields),
             "rep=%u,case=%s,role=%s,order=%u,mode=%s,operations=%u,start=%" PRIu32
             ",end=%" PRIu32 ",ticks=%" PRIu32 ",address=%08" PRIx32
             ",aux=%08" PRIx32 ",vi_control=%08" PRIx32
             ",digest=%08" PRIx32 ",status=%u",
             rep, c->name, is_null ? "null" : "case", sample_order,
             c->mode == ROWPAIR_LOAD ? "load" : "store", ROWPAIR_OPERATIONS,
             start, end, end - start, c->address, c->aux,
             (uint32_t)VI_CONTROL_REG, digest, data_ok ? 1u : 0u);
    emit("SAMPLE", fields, true);
    if (!data_ok) g_failed = true;
    return data_ok;
}

static readback_t read_readback(void)
{
    readback_t r = {
        .ri_mode = RI_MODE_REG,
        .ri_config = RI_CONFIG_REG,
        .ri_current_load = RI_CURRENT_LOAD_REG,
        .ri_select = RI_SELECT_REG,
        .ri_refresh = RI_REFRESH_REG,
        .ri_latency = RI_LATENCY_REG,
        .ri_rerror = RI_RERROR_REG,
        .ri_werror = RI_WERROR_REG,
        .pi_lat = PI_LAT_REG & 0xFFu,
        .pi_pwd = PI_PWD_REG & 0xFFu,
        .pi_pgs = PI_PGS_REG & 0xFu,
        .pi_rls = PI_RLS_REG & 0x3u,
    };
    return r;
}

static void emit_readback(const char *snapshot, const readback_t *r)
{
    char fields[400];
    snprintf(fields, sizeof(fields),
             "snapshot=%s,ri_mode=%08" PRIx32 ",ri_config=%08" PRIx32
             ",ri_current_load=%08" PRIx32 ",ri_select=%08" PRIx32
             ",ri_refresh=%08" PRIx32 ",ri_latency=%08" PRIx32
             ",ri_rerror=%08" PRIx32 ",ri_werror=%08" PRIx32
             ",pi_lat=%" PRIu32 ",pi_pwd=%" PRIu32 ",pi_pgs=%" PRIu32 ",pi_rls=%" PRIu32,
             snapshot, r->ri_mode, r->ri_config, r->ri_current_load, r->ri_select,
             r->ri_refresh, r->ri_latency, r->ri_rerror, r->ri_werror,
             r->pi_lat, r->pi_pwd, r->pi_pgs, r->pi_rls);
    emit("READBACK", fields, true);
}

static bool stable_readbacks(const readback_t *a, const readback_t *b)
{
    /* RI_CURRENT_LOAD is dynamic; RI_WERROR is documented write-only. */
    return a->ri_mode == b->ri_mode && a->ri_config == b->ri_config &&
           a->ri_select == b->ri_select && a->ri_refresh == b->ri_refresh &&
           a->ri_latency == b->ri_latency && a->ri_rerror == b->ri_rerror &&
           a->pi_lat == b->pi_lat && a->pi_pwd == b->pi_pwd &&
           a->pi_pgs == b->pi_pgs && a->pi_rls == b->pi_rls;
}

static bool cap_runtime_regions(void)
{
    uintptr_t heap_end = (uintptr_t)sbrk(0);
    uintptr_t stack = 0;
    __asm__ volatile("move %0, $sp" : "=r"(stack));
    uint32_t heap_phys = (uint32_t)(heap_end & 0x1FFFFFFFu);
    uint32_t stack_phys = (uint32_t)(stack & 0x1FFFFFFFu);
    if (heap_phys >= HEAP_LIMIT || stack_phys < STACK_FLOOR || stack_phys >= STACK_CEILING)
        return false;
    __heap_top = (char *)KSEG0(HEAP_LIMIT);
    return ((uintptr_t)__heap_top & 0x1FFFFFFFu) == HEAP_LIMIT;
}

static void emit_done(bool passed, unsigned completed_cases, bool readbacks_same,
                      bool rdram_same)
{
    char fields[240];
    snprintf(fields, sizeof(fields),
             "status=%s,cases=%u,reps=%u,crc32=%08" PRIx32
             ",readbacks_same=%u,rdram_same=%u,vi_off=%u,pattern_sink=%08" PRIx32,
             passed ? "passed" : "failed", completed_cases, ROWPAIR_REPS,
             g_output_crc, readbacks_same ? 1u : 0u, rdram_same ? 1u : 0u,
             VI_CONTROL_REG == 0u ? 1u : 0u, g_sink);
    emit("DONE", fields, false);
}

static bool calibrate_count_vs_vi(uint32_t *start_out, uint32_t *end_out,
                                  uint32_t *control_out, uint32_t *vsync_out,
                                  uint32_t *current_start_out, uint32_t *current_end_out,
                                  uint32_t *wraps_out, uint32_t *tv_type_out,
                                  uint32_t *field_rate_millihz_out)
{
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2u, GAMMA_NONE, FILTERS_RESAMPLE);
    uint32_t control = VI_CONTROL_REG;
    uint32_t vsync = VI_V_SYNC_REG;
    uint32_t tv_type = (uint32_t)get_tv_type();
    if (control == 0u) {
        display_close();
        VI_CONTROL_REG = 0u;
        return false;
    }
    uint32_t field_rate_millihz = tv_type == (uint32_t)TV_NTSC ? 59940u :
                                  (tv_type == (uint32_t)TV_PAL ? 50000u : 0u);
    uint32_t timeout_start = count_read();
    uint32_t previous = VI_V_CURRENT_REG & VI_COUNT_MASK;
    bool aligned = false;
    while ((uint32_t)(count_read() - timeout_start) < CAL_TIMEOUT_TICKS) {
        uint32_t current = VI_V_CURRENT_REG & VI_COUNT_MASK;
        if (current != previous && current < previous && previous > CAL_START_THRESHOLD) {
            *start_out = count_read();
            *current_start_out = current;
            aligned = true;
            break;
        }
        previous = current;
    }
    if (!aligned) {
        display_close();
        VI_CONTROL_REG = 0u;
        return false;
    }
    uint32_t wraps = 0;
    previous = VI_V_CURRENT_REG & VI_COUNT_MASK;
    disable_interrupts();
    uint32_t deadline_start = count_read();
    while (wraps < CAL_WRAP_COUNT &&
           (uint32_t)(count_read() - deadline_start) < CAL_TIMEOUT_TICKS) {
        uint32_t current = VI_V_CURRENT_REG & VI_COUNT_MASK;
        if (current != previous && current < previous && previous > CAL_START_THRESHOLD)
            ++wraps;
        previous = current;
    }
    *end_out = count_read();
    enable_interrupts();
    *current_end_out = VI_V_CURRENT_REG & VI_COUNT_MASK;
    *control_out = control;
    *vsync_out = vsync;
    *wraps_out = wraps;
    *tv_type_out = tv_type;
    *field_rate_millihz_out = field_rate_millihz;
    display_close();
    VI_CONTROL_REG = 0u;
    return wraps == CAL_WRAP_COUNT;
}

static void __attribute__((noreturn)) idle_for_host_reboot(void)
{
    debugf("T64RDRAMROWPAIR,AUX_IDLE,ready=%u\n", sc64aux_ready() ? 1u : 0u);
    for (;;) {
        uint32_t message = sc64aux_poll();
        if (message == T64_AUX_REBOOT_ALT || message == SC64_AUX_REBOOT) {
            wait_ms(200);
            sc64aux_reboot();
        }
        wait_ms(5);
    }
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("rdram_rowpair_probe", T64_BUILD_SHA);
    bool usb = debug_init_usblog();
    sc64aux_init(NULL);
    wait_ms(500);
    crc_init();

    uint32_t memory_size = (uint32_t)get_memory_size();
    bool expanded = is_memory_expanded();
    uint32_t vi_boot = VI_CONTROL_REG;
    readback_t readback_boot = read_readback();
    char fields[600];
    emit("START", "rom=" ROM_ID, false);
    snprintf(fields, sizeof(fields),
             "schema=t64_rdram_rowpair_v1,build_id=%s,seed=0x%08x,count_hz_nominal=%u"
             ",memory_size=%" PRIu32 ",expanded=%u,reps=%u,cases=%u,operations=%u"
             ",usb_log=%u,vi_boot=%08" PRIx32 ",tv_type=%u",
             T64_ROWPAIR_BUILD_ID, ROWPAIR_SEED, COUNT_HZ_NOMINAL, memory_size,
             expanded ? 1u : 0u, ROWPAIR_REPS, ROWPAIR_CASE_COUNT,
             ROWPAIR_OPERATIONS, usb ? 1u : 0u, vi_boot, (unsigned)get_tv_type());
    emit("META", fields, false);
    emit_readback("boot", &readback_boot);

    if (!usb || memory_size != 8u * MIB || !expanded || !cap_runtime_regions()) {
        emit("ERROR", "reason=usb_memory_expansion_or_runtime_guard_failed", true);
        readback_t failed_end = read_readback();
        emit_readback("end", &failed_end);
        emit_done(false, 0u, stable_readbacks(&readback_boot, &failed_end), false);
        fflush(stderr);
        idle_for_host_reboot();
    }

    /* Disable scanout for every row-pair timing window. VI is used only in
       the separate Count/VI calibration case after all pair windows. */
    VI_CONTROL_REG = 0u;
    if (VI_CONTROL_REG != 0u) {
        emit("ERROR", "reason=vi_disable_failed", true);
        readback_t vi_fail_end = read_readback();
        emit_readback("end", &vi_fail_end);
        emit_done(false, 0u, stable_readbacks(&readback_boot, &vi_fail_end), false);
        fflush(stderr);
        idle_for_host_reboot();
    }
    read_rdram_snapshot(g_rdram_boot, g_device_ids);
    emit_rdram_snapshot("boot", g_rdram_boot, g_device_ids);
    if (!rdram_ids_expected(g_device_ids)) {
        emit("ERROR", "reason=unexpected_rdram_device_map", true);
        read_rdram_snapshot(g_rdram_end, g_device_ids);
        emit_rdram_snapshot("end", g_rdram_end, g_device_ids);
        readback_t map_fail_end = read_readback();
        emit_readback("end", &map_fail_end);
        emit_done(false, 0u, stable_readbacks(&readback_boot, &map_fail_end), false);
        fflush(stderr);
        idle_for_host_reboot();
    }
    initialize_hot_pair();
    unsigned order[ROWPAIR_CASE_COUNT];
    unsigned completed_cases = 0u;
    for (unsigned rep = 0; rep < ROWPAIR_REPS; ++rep) {
        make_order(rep, order);
        char names[700];
        size_t used = 0;
        names[0] = '\0';
        for (unsigned pos = 0; pos < ROWPAIR_CASE_COUNT; ++pos) {
            int n = snprintf(names + used, sizeof(names) - used, "%s%s",
                             pos ? ":" : "", g_cases[order[pos]].name);
            if (n < 0 || (size_t)n >= sizeof(names) - used) { g_failed = true; break; }
            used += (size_t)n;
        }
        snprintf(fields, sizeof(fields), "rep=%u,names=%s", rep, names);
        emit("PAIRORDER", fields, true);
        for (unsigned pos = 0; pos < ROWPAIR_CASE_COUNT; ++pos) {
            unsigned ci = order[pos];
            bool null_first = control_first_for_rep(g_cases[ci].name, rep);
            bool first_ok = run_sample(ci, rep, null_first ? 0u : 1u,
                                       null_first, 0u);
            bool second_ok = run_sample(ci, rep, null_first ? 1u : 0u,
                                        !null_first, 1u);
            if (!first_ok || !second_ok) {
                emit("ERROR", "reason=sample_integrity_failed", true);
                goto finish;
            }
        }
    }
    completed_cases = ROWPAIR_CASE_COUNT;

    uint32_t cal_start = 0, cal_end = 0, cal_control = 0, cal_vsync = 0;
    uint32_t cal_current_start = 0, cal_current_end = 0, cal_wraps = 0;
    uint32_t cal_tv_type = 0, cal_field_rate_millihz = 0;
    bool cal_ok = calibrate_count_vs_vi(&cal_start, &cal_end, &cal_control,
                                         &cal_vsync, &cal_current_start,
                                         &cal_current_end, &cal_wraps,
                                         &cal_tv_type, &cal_field_rate_millihz);
    snprintf(fields, sizeof(fields),
             "start=%" PRIu32 ",end=%" PRIu32 ",ticks=%" PRIu32
             ",wraps=%" PRIu32 ",control=%08" PRIx32 ",vsync=%08" PRIx32
             ",v_current_start=%" PRIu32 ",v_current_end=%" PRIu32
             ",tv_type=%" PRIu32 ",field_rate_millihz=%" PRIu32 ",resolution=320x240"
             ",setup=libdragon_standard,status=%u",
             cal_start, cal_end, cal_end - cal_start, cal_wraps, cal_control,
             cal_vsync, cal_current_start, cal_current_end, cal_tv_type,
             cal_field_rate_millihz, cal_ok ? 1u : 0u);
    emit("CAL", fields, true);
    if (!cal_ok || VI_CONTROL_REG != 0u) g_failed = true;

finish:
    VI_CONTROL_REG = 0u;
    read_rdram_snapshot(g_rdram_end, g_device_ids);
    emit_rdram_snapshot("end", g_rdram_end, g_device_ids);
    readback_t readback_end = read_readback();
    emit_readback("end", &readback_end);
    bool same = stable_readbacks(&readback_boot, &readback_end);
    bool rdram_same = rdram_static_same();
    bool vi_off = VI_CONTROL_REG == 0u;
    bool all_cases = true;
    for (unsigned ci = 0; ci < ROWPAIR_CASE_COUNT; ++ci)
        for (unsigned rep = 0; rep < ROWPAIR_REPS; ++rep)
            for (unsigned slot = 0; slot < 2u; ++slot)
                if (!g_status[ci][rep][slot]) all_cases = false;
    bool passed = same && rdram_same && vi_off && all_cases && !g_failed;
    if (!same) emit("ERROR", "reason=boot_end_timing_readback_changed", true);
    if (!rdram_same) emit("ERROR", "reason=boot_end_pak_timing_readback_changed", true);
    emit_done(passed, completed_cases, same, rdram_same);
    fflush(stderr);
    idle_for_host_reboot();
}
