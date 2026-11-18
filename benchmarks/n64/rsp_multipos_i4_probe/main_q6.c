#include <inttypes.h>
#include <libdragon.h>
#include <rspq.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"
#include "../kernels/t64_kernels.h"
#include "q6_contract.h"
#include "q6_mailbox_writer.h"

DEFINE_RSP_UCODE(rsp_multipos_q6);
DEFINE_RSP_UCODE(rsp_scaled_i4_prod);

enum { COMMAND_MULTIPOS_GROUP = 0, COMMAND_PRODUCTION_BATCH = 1 };
enum { SCHEDULE_A = 0, SCHEDULE_S = 1, SCHEDULE_N = 2, FIXTURE_COUNT = 4, TRIAL_COUNT = 4 };
enum { M_COUNT = 4, SCHEDULE_COUNT = 3, MAX_SCHEDULE_SAMPLES = 16 };
enum { Q6_BOOT_LISTENER_WAIT_MS = 3000u };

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
static uint8_t production_raw[T64MP_MAX_POSITIONS][T64MP_OUTPUT_BYTES] __attribute__((aligned(16)));
static uint8_t output_planes[T64MP_MAX_POSITIONS * T64MP_ROWS * 4] __attribute__((aligned(16)));
static uint32_t sample_ticks[M_COUNT][SCHEDULE_COUNT][MAX_SCHEDULE_SAMPLES];
static uint32_t fixture_hashes[M_COUNT][SCHEDULE_COUNT][FIXTURE_COUNT];
static uint8_t sample_counts[M_COUNT][SCHEDULE_COUNT];
static bool fixture_hash_seen[M_COUNT][SCHEDULE_COUNT][FIXTURE_COUNT];

static uint32_t physical24(const void *p)
{
    return (uint32_t)PhysicalAddr(p) & 0x00ffffffu;
}

static void physical_buffer_addresses(uint32_t addresses[T64Q6_MBOX_ADDRESS_COUNT])
{
    addresses[0] = physical24(codes);
    addresses[1] = physical24(scales);
    addresses[2] = physical24(act_groups);
    addresses[3] = physical24(metadata);
    addresses[4] = physical24(output_planes);
}

static unsigned m_index(unsigned m)
{
    return m == 1 ? 0u : m == 2 ? 1u : m == 4 ? 2u : 3u;
}

static bool record_sample(unsigned fixture, unsigned m, unsigned schedule,
                          uint32_t ticks, uint32_t hash)
{
    if (fixture >= FIXTURE_COUNT || schedule >= SCHEDULE_COUNT)
        return false;
    const unsigned mi = m_index(m);
    const unsigned count = sample_counts[mi][schedule];
    if (count >= MAX_SCHEDULE_SAMPLES) return false;
    if (fixture_hash_seen[mi][schedule][fixture] &&
        fixture_hashes[mi][schedule][fixture] != hash)
        return false;
    fixture_hash_seen[mi][schedule][fixture] = true;
    fixture_hashes[mi][schedule][fixture] = hash;
    sample_ticks[mi][schedule][count] = ticks;
    sample_counts[mi][schedule] = (uint8_t)(count + 1u);
    return true;
}

static uint32_t median_ticks(const uint32_t *values, unsigned count)
{
    uint32_t sorted[MAX_SCHEDULE_SAMPLES];
    if (!count || count > MAX_SCHEDULE_SAMPLES) return 0;
    memcpy(sorted, values, count * sizeof(sorted[0]));
    for (unsigned i = 1; i < count; ++i) {
        uint32_t value = sorted[i];
        unsigned j = i;
        while (j && sorted[j - 1u] > value) {
            sorted[j] = sorted[j - 1u];
            --j;
        }
        sorted[j] = value;
    }
    if (count & 1u) return sorted[count / 2u];
    return (uint32_t)(((uint64_t)sorted[count / 2u - 1u] + sorted[count / 2u] + 1u) / 2u);
}

static uint32_t zero_output_hash(unsigned m)
{
    int32_t zeros[T64MP_MAX_POSITIONS * T64MP_ROWS] = {0};
    return t64q6mb_hash_i32_be(zeros, m * T64MP_ROWS);
}

static void build_mailbox_summary(t64q6_mailbox_summary_t *summary, bool oracle_ok,
                                  bool candidate_ok, bool sample_outputs_ok)
{
    static const unsigned expected_counts[M_COUNT][SCHEDULE_COUNT] = {
        {8, 8, 16}, {8, 8, 16}, {8, 8, 16}, {8, 8, 16},
    };
    static const unsigned m_values[M_COUNT] = {1, 2, 4, 8};
    bool fixtures_complete = true;
    bool schedules_complete = true;
    bool output_digests_ok = sample_outputs_ok;
    unsigned total_samples = 0;

    const uint64_t run_token = summary->run_token;
    uint32_t addresses[T64Q6_MBOX_ADDRESS_COUNT];
    memcpy(addresses, summary->addresses_physical24, sizeof(addresses));
    memset(summary, 0, sizeof(*summary));
    summary->run_token = run_token;
    memcpy(summary->addresses_physical24, addresses, sizeof(addresses));
    summary->cp0_count = TICKS_READ();
    for (unsigned mi = 0; mi < M_COUNT; ++mi) {
        for (unsigned schedule = 0; schedule < SCHEDULE_COUNT; ++schedule) {
            const unsigned count = sample_counts[mi][schedule];
            bool schedule_fixtures_complete = true;
            total_samples += count;
            if (count != expected_counts[mi][schedule]) schedules_complete = false;
            if (count) summary->median_ticks[mi][schedule] =
                median_ticks(sample_ticks[mi][schedule], count);

            uint32_t hashes[FIXTURE_COUNT];
            for (unsigned fixture = 0; fixture < FIXTURE_COUNT; ++fixture) {
                if (!fixture_hash_seen[mi][schedule][fixture]) {
                    fixtures_complete = false;
                    schedule_fixtures_complete = false;
                    hashes[fixture] = 0;
                    continue;
                }
                hashes[fixture] = fixture_hashes[mi][schedule][fixture];
            }
            if (schedule_fixtures_complete)
                summary->output_digest[mi][schedule] = t64q6mb_aggregate_hashes(hashes);
        }

        for (unsigned fixture = 0; fixture < FIXTURE_COUNT; ++fixture) {
            const uint32_t expected_zero = zero_output_hash(m_values[mi]);
            if (!fixture_hash_seen[mi][SCHEDULE_A][fixture] ||
                !fixture_hash_seen[mi][SCHEDULE_S][fixture] ||
                !fixture_hash_seen[mi][SCHEDULE_N][fixture] ||
                fixture_hashes[mi][SCHEDULE_A][fixture] != fixture_hashes[mi][SCHEDULE_S][fixture] ||
                fixture_hashes[mi][SCHEDULE_N][fixture] != expected_zero)
                output_digests_ok = false;
        }
    }

    summary->sample_count = total_samples;
    if (total_samples == 128u) summary->status_flags |= T64Q6_MBOX_STATUS_COMPLETE;
    if (output_digests_ok) summary->status_flags |= T64Q6_MBOX_STATUS_OUTPUTS_MATCHED;
    if (fixtures_complete) summary->status_flags |= T64Q6_MBOX_STATUS_FIXTURES_COMPLETE;
    if (schedules_complete) summary->status_flags |= T64Q6_MBOX_STATUS_SCHEDULES_COMPLETE;

    if (!oracle_ok) summary->failure_code = T64Q6_MBOX_FAIL_ORACLE;
    else if (!candidate_ok) summary->failure_code = T64Q6_MBOX_FAIL_CANDIDATE;
    else if (!fixtures_complete || !schedules_complete) summary->failure_code = T64Q6_MBOX_FAIL_INCOMPLETE;
    else if (!output_digests_ok) summary->failure_code = T64Q6_MBOX_FAIL_OUTPUT_DIGEST;
    else summary->failure_code = T64Q6_MBOX_FAIL_NONE;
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
    data_cache_hit_writeback_invalidate(production_raw, sizeof(production_raw));
    for (unsigned p = 0; p < m; ++p) {
        rspq_write(production_overlay, COMMAND_PRODUCTION_BATCH,
                   physical24(codes), physical24(act_positions[p]),
                   physical24(production_raw[p]), T64MP_ROWS,
                   physical24(scales), physical24(sums[p]), T64MP_GROUPS, 0);
    }
    rspq_flush();
    rspq_wait();
    data_cache_hit_invalidate(production_raw, sizeof(production_raw));

    for (unsigned p = 0; p < m; ++p)
        if (!t64mp_unpack_production_output(production_raw[p], T64MP_ROWS, production[p])) {
            debugf("T64MPQ,FAIL,reason=production_output_layout,position=%u\n", p);
            return false;
        }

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
                          unsigned trial, uint32_t *ticks_out, uint32_t *hash_out)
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

    const uint32_t output_hash = t64q6mb_hash_i32_be(&result[0][0], m * T64MP_OUTPUT_BYTES / sizeof(int32_t));
    *hash_out = output_hash;
    debugf("T64MPQ,SAMPLE,fixture=%u,m=%u,schedule=%c,trial=%u,commands=8,ticks=%" PRIu32
           ",hash=%08" PRIx32 ",errors=%u\n", fixture, m,
           schedule == SCHEDULE_A ? 'A' : schedule == SCHEDULE_S ? 'S' : 'N',
           trial, elapsed, output_hash, errors);
    return errors == 0;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("rsp_multipos_q6", "");
    debug_init_usblog();
    sc64aux_init(NULL);
    wait_ms(Q6_BOOT_LISTENER_WAIT_MS);
    debugf("T64MPQ,BOOT,stage=pre_mailbox\n");

    t64q6_mailbox_summary_t mailbox_summary = {0};
    physical_buffer_addresses(mailbox_summary.addresses_physical24);
    if (!t64q6mb_begin_run(&mailbox_summary)) {
        debugf("T64MPQ,FAIL,reason=mailbox_start_invalidate\n");
        (void)t64q6mb_write_sram_failure(&mailbox_summary, T64Q6_MBOX_FAIL_SC64_CONFIG);
        for (;;) { sc64aux_poll(); wait_ms(10); }
    }
    debugf("T64MPQ,BOOT,stage=post_mailbox\n");

    rspq_init();
    production_overlay = rspq_overlay_register(&rsp_scaled_i4_prod);
    multipos_overlay = rspq_overlay_register(&rsp_multipos_q6);
    debugf("T64MPQ,BOOT,stage=post_rspq_overlays\n");
    debugf("T64MPQ,START,version=2,rows=32,columns=512,k_groups=8,group_columns=64,"
           "fixtures=4,m_values=1:2:4:8,trials=4,commands_per_sample=8,"
           "timer=modular_cp0_count,scope=first_rspq_write_through_rspq_wait_after_output_dma,"
           "run_token=%016" PRIx64 ",addr_codes=%06" PRIx32 ",addr_scales=%06" PRIx32 ",addr_acts=%06" PRIx32 ","
           "addr_metadata=%06" PRIx32 ",addr_outputs=%06" PRIx32 "\n",
           mailbox_summary.run_token,
           mailbox_summary.addresses_physical24[0], mailbox_summary.addresses_physical24[1],
           mailbox_summary.addresses_physical24[2], mailbox_summary.addresses_physical24[3],
           mailbox_summary.addresses_physical24[4]);

    bool ok = true;
    bool oracle_ok = true;
    bool candidate_ok = true;
    const unsigned m_values[] = { 1, 2, 4, 8 };
    const unsigned abba[] = { SCHEDULE_A, SCHEDULE_S, SCHEDULE_S, SCHEDULE_A };
    for (unsigned fixture = 0; fixture < FIXTURE_COUNT; ++fixture) {
        t64mp_build_fixture(fixture, codes, scales, act_positions, sums);
        build_group_activations();
        if (!verify_oracle_and_serial_production(T64MP_MAX_POSITIONS)) {
            oracle_ok = false;
            ok = false;
            break;
        }
        prewarm_candidate_overlay();
        for (unsigned mi = 0; mi < sizeof(m_values) / sizeof(m_values[0]); ++mi) {
            const unsigned m = m_values[mi];
            for (unsigned trial = 0; trial < TRIAL_COUNT; ++trial) {
                uint32_t ticks = 0, hash = 0;
                const unsigned schedule_a = abba[trial];
                const bool a_ok = run_candidate(fixture, m, schedule_a, trial, &ticks, &hash);
                const bool a_recorded = record_sample(fixture, m, schedule_a, ticks, hash);
                candidate_ok &= a_ok;
                ok &= a_ok && a_recorded;
                uint32_t n_ticks = 0, n_hash = 0;
                const bool n_ok = run_candidate(fixture, m, SCHEDULE_N, trial, &n_ticks, &n_hash);
                const bool n_recorded = record_sample(fixture, m, SCHEDULE_N, n_ticks, n_hash);
                candidate_ok &= n_ok;
                ok &= n_ok && n_recorded;
            }
        }
    }

    build_mailbox_summary(&mailbox_summary, oracle_ok, candidate_ok, ok);
    bool mailbox_written = t64q6mb_write_both(&mailbox_summary);
    if (!mailbox_written) {
        debugf("T64MPQ,FAIL,reason=mailbox_write\n");
        (void)t64q6mb_write_sram_failure(&mailbox_summary, T64Q6_MBOX_FAIL_SC64_CONFIG);
    }
    debugf("T64MPQ,DONE,ok=%u,samples=%" PRIu32 ",mailbox=%u\n",
           (unsigned)(ok && mailbox_summary.status_flags == T64Q6_MBOX_STATUS_SUCCESS),
           mailbox_summary.sample_count, (unsigned)mailbox_written);
    if (mailbox_written) debugf("T64BENCH,SAVE_DMA_COMPLETE,DONE\n");
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
