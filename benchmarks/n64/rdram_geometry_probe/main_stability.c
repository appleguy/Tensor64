/* Read-only RDRAM state snapshots; the default matrix entry point stays intact. */
#define main t64_rdram_geometry_matrix_main_unused
#include "main.c"
#include "../common/t64_status.h"
#undef main

#ifndef T64_RDGEO_SOURCE_COMMIT
#error "T64_RDGEO_SOURCE_COMMIT must identify the source revision used for a stability build"
#endif
#if !GEO_BOUNDARY
#error "state-stability mode requires T64_RDGEO_SUITE=boundary"
#endif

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
    "ri_mode", "ri_config", "ri_select", "ri_refresh", "ri_latency", "ri_error",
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
    debugf("T64RDGEO,START,rom=t64_rdram_state_stability_v1,family=t64_rdram_geometry_probe_v1,usb_log=%u\n",
           usb_log ? 1u : 0u);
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

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("rdram_geometry_probe", "");
    bool usb = debug_init_usblog();
    sc64aux_init(NULL);
    wait_ms(3000);
    run_state_stability(usb);
}
