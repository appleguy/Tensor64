/* T7/T8 discriminating probe ROM for the Q6 RSP candidate kernel.
 *
 * T7: packed weight nibbles all 8 (centered zero), nonzero activations.
 *     Correct unpack/dot => exactly 0 in every row at every M.
 * T8: every 64-column activation group sums to zero, scale=512.
 *     Correction is exactly zero and scale identity => output == raw dot.
 *
 * The host generator (gen_q6_probe_fixtures.c) writes the same fixture bytes
 * and prints the oracle hashes; this ROM rebuilds them from
 * q6_probe_fixtures.h and prints the same EXPECT lines before each run so a
 * physical capture can be checked line-for-line.
 */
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
#include "q6_probe_fixtures.h"
#include "q6_mailbox_wire.h"

DEFINE_RSP_UCODE(rsp_multipos_q6);

enum { COMMAND_MULTIPOS_GROUP = 0 };
enum { SCHEDULE_A = 0, SCHEDULE_S = 1 };
enum { M_COUNT = 4 };
enum { Q6_BOOT_LISTENER_WAIT_MS = 3000u };

static uint32_t multipos_overlay;
static uint8_t codes[T64MP_CODE_BYTES] __attribute__((aligned(16)));
static uint8_t scales[T64MP_SCALE_BYTES] __attribute__((aligned(16)));
static int16_t act_positions[T64MP_MAX_POSITIONS][T64MP_COLS] __attribute__((aligned(16)));
static int16_t act_groups[T64MP_GROUPS][T64MP_MAX_POSITIONS][T64MP_GROUP] __attribute__((aligned(16)));
static int32_t sums[T64MP_MAX_POSITIONS][T64MP_GROUPS] __attribute__((aligned(16)));
static uint8_t metadata[64 + T64MP_GROUPS * T64MP_MAX_POSITIONS * 4] __attribute__((aligned(16)));
static int32_t oracle[T64MP_MAX_POSITIONS][T64MP_ROWS] __attribute__((aligned(16)));
static uint8_t output_planes[T64MP_MAX_POSITIONS * T64MP_ROWS * 4] __attribute__((aligned(16)));

static uint32_t physical24(const void *p)
{
    return (uint32_t)PhysicalAddr(p) & 0x00ffffffu;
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
    rspq_wait(); /* The eighth command drains both output-plane SP-DMAs. */
}

static void prewarm_candidate_overlay(void)
{
    const unsigned m = T64MP_MAX_POSITIONS;
    build_metadata(m);
    data_cache_hit_writeback(codes, sizeof(codes));
    data_cache_hit_writeback(metadata, sizeof(metadata));
    data_cache_hit_writeback(act_groups, sizeof(act_groups));
    data_cache_hit_writeback_invalidate(output_planes, sizeof(output_planes));
    submit_candidate_commands(m, SCHEDULE_A);
    data_cache_hit_invalidate(output_planes, sizeof(output_planes));
}

static bool run_probe(unsigned kind, unsigned m, unsigned schedule,
                      uint32_t *ticks_out, uint32_t *hash_out, unsigned *errors_out)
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
    for (unsigned p = 0; p < m; ++p)
        for (unsigned r = 0; r < T64MP_ROWS; ++r)
            errors += result[p][r] != oracle[p][r];

    const uint32_t output_hash = t64q6mb_hash_i32_be(&result[0][0], m * T64MP_ROWS);
    *hash_out = output_hash;
    *errors_out = errors;
    debugf("T64MPQ,SAMPLE,fixture=%s,m=%u,schedule=%c,commands=8,ticks=%" PRIu32
           ",hash=%08" PRIx32 ",errors=%u\n",
           kind == T64MP_PROBE_T7 ? "t7" : "t8", m,
           schedule == SCHEDULE_A ? 'A' : 'S', elapsed, output_hash, errors);
    return errors == 0;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("rsp_multipos_q6_probe", "");
    debug_init_usblog();
    sc64aux_init(NULL);
    wait_ms(Q6_BOOT_LISTENER_WAIT_MS);
    debugf("T64MPQ,BOOT,stage=pre_rspq\n");

    rspq_init();
    multipos_overlay = rspq_overlay_register(&rsp_multipos_q6);
    debugf("T64MPQ,BOOT,stage=post_rspq_overlays\n");
    debugf("T64MPQ,START,version=1,rows=32,columns=512,k_groups=8,group_columns=64,"
           "fixtures=t7:t8,m_values=1:2:4:8,schedules=A:S,commands_per_sample=8,"
           "timer=modular_cp0_count,scope=first_rspq_write_through_rspq_wait_after_output_dma\n");

    bool ok = true;
    const unsigned m_values[] = { 1, 2, 4, 8 };
    for (unsigned kind = 0; kind < T64MP_PROBE_COUNT; ++kind) {
        const char *name = kind == T64MP_PROBE_T7 ? "t7" : "t8";
        t64mp_build_probe_fixture(kind, codes, scales, act_positions, sums);
        build_group_activations();
        prewarm_candidate_overlay();

        for (unsigned mi = 0; mi < sizeof(m_values) / sizeof(m_values[0]); ++mi) {
            const unsigned m = m_values[mi];
            for (unsigned p = 0; p < m; ++p) {
                if (!t64mp_oracle(codes, scales, act_positions[p], oracle[p])) {
                    debugf("T64MPQ,FAIL,reason=oracle_int32_overflow,fixture=%s,position=%u\n",
                           name, p);
                    ok = false;
                }
            }
            const uint32_t expected = t64q6mb_hash_i32_be(&oracle[0][0], m * T64MP_ROWS);
            debugf("T64MPQ,EXPECT,fixture=%s,m=%u,hash=%08" PRIx32
                   ",row0=%" PRId32 ",row1=%" PRId32 ",row2=%" PRId32 ",row3=%" PRId32 "\n",
                   name, m, expected, oracle[0][0], oracle[0][1], oracle[0][2], oracle[0][3]);

            const unsigned schedules[] = { SCHEDULE_A, SCHEDULE_S };
            for (unsigned si = 0; si < 2; ++si) {
                uint32_t ticks = 0, hash = 0;
                unsigned errors = 0;
                const bool run_ok = run_probe(kind, m, schedules[si], &ticks, &hash, &errors);
                if (!run_ok || hash != expected) {
                    debugf("T64MPQ,MISMATCH,fixture=%s,m=%u,schedule=%c,"
                           "expected=%08" PRIx32 ",actual=%08" PRIx32 ",errors=%u\n",
                           name, m, schedules[si] == SCHEDULE_A ? 'A' : 'S',
                           expected, hash, errors);
                    ok = false;
                }
            }
        }
    }

    debugf("T64MPQ,DONE,ok=%u,fixtures=%u,m_values=4,schedules=2\n",
           (unsigned)ok, (unsigned)T64MP_PROBE_COUNT);
    debugf("T64BENCH,SAVE_DMA_COMPLETE,DONE\n");
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
