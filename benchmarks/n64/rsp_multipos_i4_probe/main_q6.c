#include <inttypes.h>
#include <libdragon.h>
#include <rspq.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../kernels/t64_kernels.h"
#include "q6_contract.h"

DEFINE_RSP_UCODE(rsp_multipos_q6);
DEFINE_RSP_UCODE(rsp_scaled_i4_prod);

enum { COMMAND_MULTIPOS_GROUP = 0, COMMAND_PRODUCTION_BATCH = 1 };
enum { SCHEDULE_A = 0, SCHEDULE_S = 1, SCHEDULE_N = 2, FIXTURE_COUNT = 4, TRIAL_COUNT = 4 };

static uint32_t multipos_overlay;
static uint32_t production_overlay;
static uint8_t codes[T64MP_CODE_BYTES] __attribute__((aligned(16)));
static uint8_t scales[T64MP_SCALE_BYTES] __attribute__((aligned(16)));
static int16_t act_positions[T64MP_MAX_POSITIONS][T64MP_COLS] __attribute__((aligned(16)));
static int16_t act_groups[T64MP_GROUPS][T64MP_MAX_POSITIONS][T64MP_GROUP] __attribute__((aligned(16)));
static int32_t sums[T64MP_MAX_POSITIONS][T64MP_GROUPS] __attribute__((aligned(16)));
static uint8_t metadata[64 + T64MP_GROUPS * T64MP_MAX_POSITIONS * 4] __attribute__((aligned(16)));
static int32_t oracle[T64MP_MAX_POSITIONS][T64MP_ROWS] __attribute__((aligned(16)));
static int32_t production[T64MP_MAX_POSITIONS][T64MP_ROWS] __attribute__((aligned(16)));
static uint8_t output_planes[T64MP_MAX_POSITIONS * T64MP_ROWS * 4] __attribute__((aligned(16)));

static uint32_t physical24(const void *p)
{
    return (uint32_t)PhysicalAddr(p) & 0x00ffffffu;
}

static uint32_t hash32(const void *buf, unsigned bytes)
{
    const uint8_t *p = buf;
    uint32_t hash = 2166136261u;
    for (unsigned i = 0; i < bytes; ++i) {
        hash ^= p[i];
        hash *= 16777619u;
    }
    return hash;
}

static void build_group_activations(void)
{
    for (unsigned g = 0; g < T64MP_GROUPS; ++g)
        for (unsigned p = 0; p < T64MP_MAX_POSITIONS; ++p)
            for (unsigned c = 0; c < T64MP_GROUP; ++c)
                act_groups[g][p][c] = act_positions[p][g * T64MP_GROUP + c];
}

static void build_metadata(unsigned m)
{
    memcpy(metadata, scales, sizeof(scales));
    for (unsigned g = 0; g < T64MP_GROUPS; ++g)
        for (unsigned p = 0; p < m; ++p)
            t64mp_be32(metadata + 64 + (g * m + p) * 4, (uint32_t)sums[p][g]);
}

static bool verify_oracle_and_serial_production(unsigned m)
{
    memset(production, 0, sizeof(production));
    for (unsigned p = 0; p < T64MP_MAX_POSITIONS; ++p) {
        if (!t64mp_oracle(codes, scales, act_positions[p], oracle[p])) {
            debugf("T64MPQ,FAIL,reason=oracle_int32_overflow,position=%u\n", p);
            return false;
        }
    }

    data_cache_hit_writeback(codes, sizeof(codes));
    data_cache_hit_writeback(scales, sizeof(scales));
    data_cache_hit_writeback(act_positions, sizeof(act_positions));
    data_cache_hit_writeback(sums, sizeof(sums));
    data_cache_hit_writeback_invalidate(production, sizeof(production));
    for (unsigned p = 0; p < m; ++p) {
        rspq_write(production_overlay, COMMAND_PRODUCTION_BATCH,
                   physical24(codes), physical24(act_positions[p]),
                   physical24(production[p]), T64MP_ROWS,
                   physical24(scales), physical24(sums[p]), T64MP_GROUPS, 0);
    }
    rspq_flush();
    rspq_wait();
    data_cache_hit_invalidate(production, sizeof(production));

    for (unsigned p = 0; p < m; ++p)
        for (unsigned r = 0; r < T64MP_ROWS; ++r)
            if (production[p][r] != oracle[p][r]) {
                debugf("T64MPQ,FAIL,reason=oracle_production_mismatch,position=%u,row=%u,"
                       "production=%" PRId32 ",oracle=%" PRId32 "\n",
                       p, r, production[p][r], oracle[p][r]);
                return false;
            }
    return true;
}

static void decode_candidate(unsigned m, int32_t result[T64MP_MAX_POSITIONS][T64MP_ROWS])
{
    const uint8_t *output_low = output_planes;
    const uint8_t *output_high = output_planes + m * T64MP_ROWS * 2;
    for (unsigned p = 0; p < m; ++p)
        for (unsigned r = 0; r < T64MP_ROWS; ++r) {
            const unsigned off = p * T64MP_ROWS * 2 + r * 2;
            const uint32_t raw = (uint32_t)t64mp_read_be16(output_low + off) |
                                 ((uint32_t)t64mp_read_be16(output_high + off) << 16);
            memcpy(&result[p][r], &raw, sizeof(raw));
        }
}

static void submit_candidate_commands(unsigned m, unsigned schedule)
{
    for (unsigned g = 0; g < T64MP_GROUPS; ++g) {
        rspq_write(multipos_overlay, COMMAND_MULTIPOS_GROUP,
                   physical24(codes + g * 1024),
                   physical24(&act_groups[g][0][0]), physical24(metadata),
                   physical24(output_planes), m, schedule, g);
    }
    rspq_flush();
    rspq_wait(); /* The eighth command drains both output-plane SP-DMAs before return. */
}

static void prewarm_candidate_overlay(void)
{
    const unsigned m = T64MP_MAX_POSITIONS;
    build_metadata(m);
    data_cache_hit_writeback(codes, sizeof(codes));
    data_cache_hit_writeback(metadata, sizeof(metadata));
    data_cache_hit_writeback(act_groups, sizeof(act_groups));
    data_cache_hit_writeback_invalidate(output_planes, sizeof(output_planes));
    /* Load/switch to the candidate overlay before any timed sample. */
    submit_candidate_commands(m, SCHEDULE_N);
    data_cache_hit_invalidate(output_planes, sizeof(output_planes));
}

static bool run_candidate(unsigned fixture, unsigned m, unsigned schedule,
                          unsigned trial, uint32_t *ticks_out)
{
    int32_t result[T64MP_MAX_POSITIONS][T64MP_ROWS] __attribute__((aligned(16)));
    build_metadata(m);
    data_cache_hit_writeback(codes, sizeof(codes));
    data_cache_hit_writeback(metadata, 64 + T64MP_GROUPS * m * 4);
    data_cache_hit_writeback(act_groups, sizeof(act_groups));
    data_cache_hit_writeback_invalidate(output_planes, sizeof(output_planes));

    const uint32_t start = TICKS_READ();
    submit_candidate_commands(m, schedule);
    const uint32_t elapsed = (uint32_t)(TICKS_READ() - start);
    *ticks_out = elapsed;

    data_cache_hit_invalidate(output_planes, sizeof(output_planes));
    memset(result, 0, sizeof(result));
    decode_candidate(m, result);

    unsigned errors = 0;
    if (schedule == SCHEDULE_N) {
        for (unsigned p = 0; p < m; ++p)
            for (unsigned r = 0; r < T64MP_ROWS; ++r)
                errors += result[p][r] != 0;
    } else {
        for (unsigned p = 0; p < m; ++p)
            for (unsigned r = 0; r < T64MP_ROWS; ++r)
                errors += result[p][r] != oracle[p][r] || result[p][r] != production[p][r];
    }

    debugf("T64MPQ,SAMPLE,fixture=%u,m=%u,schedule=%c,trial=%u,commands=8,ticks=%" PRIu32
           ",hash=%08" PRIx32 ",errors=%u\n", fixture, m,
           schedule == SCHEDULE_A ? 'A' : schedule == SCHEDULE_S ? 'S' : 'N',
           trial, elapsed, hash32(result, m * T64MP_OUTPUT_BYTES), errors);
    return errors == 0;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    debug_init_usblog();
    sc64aux_init(NULL);
    rspq_init();
    production_overlay = rspq_overlay_register(&rsp_scaled_i4_prod);
    multipos_overlay = rspq_overlay_register(&rsp_multipos_q6);
    debugf("T64MPQ,START,version=1,rows=32,columns=512,k_groups=8,group_columns=64,"
           "fixtures=4,m_values=1:2:4:8,trials=4,commands_per_sample=8,"
           "timer=modular_cp0_count,scope=first_rspq_write_through_rspq_wait_after_output_dma\n");
    wait_ms(3000);

    bool ok = true;
    const unsigned m_values[] = { 1, 2, 4, 8 };
    const unsigned abba[] = { SCHEDULE_A, SCHEDULE_S, SCHEDULE_S, SCHEDULE_A };
    for (unsigned fixture = 0; fixture < FIXTURE_COUNT; ++fixture) {
        t64mp_build_fixture(fixture, codes, scales, act_positions, sums);
        build_group_activations();
        if (!verify_oracle_and_serial_production(T64MP_MAX_POSITIONS)) {
            ok = false;
            break;
        }
        prewarm_candidate_overlay();
        for (unsigned mi = 0; mi < sizeof(m_values) / sizeof(m_values[0]); ++mi) {
            const unsigned m = m_values[mi];
            for (unsigned trial = 0; trial < TRIAL_COUNT; ++trial) {
                uint32_t ticks = 0;
                ok &= run_candidate(fixture, m, abba[trial], trial, &ticks);
                ok &= run_candidate(fixture, m, SCHEDULE_N, trial, &ticks);
            }
        }
    }
    debugf("T64MPQ,DONE,ok=%u\n", (unsigned)ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
