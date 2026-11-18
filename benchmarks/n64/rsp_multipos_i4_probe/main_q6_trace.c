#include <inttypes.h>
#include <libdragon.h>
#include <rspq.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"
#include "q6_contract.h"
#include "q6_mailbox_wire.h"
#include "q6_trace_support.h"

DEFINE_RSP_UCODE(rsp_multipos_q6_trace);

#define T64_Q6_TRACE_INPUT_MANIFEST_SHA256 \
    "f787c541b16af3ad99f1391f694a901cfced14ac86941eb869c2f74663894adf"

enum {
    COMMAND_MULTIPOS_GROUP_TRACE = 0,
    SCHEDULE_A = 0,
    SCHEDULE_S = 1,
    TRACE_GROUPS = T64MP_GROUPS,
    TRACE_M_COUNT = 2,
    TRACE_REPEAT_COUNT = 2,
    TRACE_POSITIONS = 2,
    TRACE_SELECTED_VALUES = 8,
    Q6_TRACE_BOOT_LISTENER_WAIT_MS = 3000u,
};

static uint32_t multipos_overlay;
static uint8_t codes[T64MP_CODE_BYTES] __attribute__((aligned(16)));
static uint8_t scales[T64MP_SCALE_BYTES] __attribute__((aligned(16)));
static int16_t act_positions[T64MP_MAX_POSITIONS][T64MP_COLS] __attribute__((aligned(16)));
static int16_t act_groups[T64MP_GROUPS][T64MP_MAX_POSITIONS][T64MP_GROUP] __attribute__((aligned(16)));
static int32_t sums[T64MP_MAX_POSITIONS][T64MP_GROUPS] __attribute__((aligned(16)));
static uint8_t metadata[64 + T64MP_GROUPS * TRACE_POSITIONS * 4] __attribute__((aligned(16)));
static uint8_t output_planes[TRACE_POSITIONS * T64MP_ROWS * 4] __attribute__((aligned(16)));
static uint8_t trace_states[TRACE_GROUPS][T64MP_Q6_TRACE_STATE_BYTES] __attribute__((aligned(16)));
static int32_t oracle_group_values[TRACE_POSITIONS][T64MP_GROUPS][T64MP_ROWS];
static int32_t oracle_prefix_values[TRACE_POSITIONS][T64MP_GROUPS][T64MP_ROWS];
static uint32_t first_hash[2][TRACE_M_COUNT][TRACE_GROUPS];
static bool first_hash_seen[2][TRACE_M_COUNT][TRACE_GROUPS];

static uint32_t physical24(const void *p)
{
    return (uint32_t)PhysicalAddr(p) & 0x00ffffffu;
}

static unsigned schedule_index(unsigned schedule)
{
    return schedule == SCHEDULE_A ? 0u : 1u;
}

static unsigned m_index(unsigned m)
{
    return m == 1u ? 0u : 1u;
}

static void build_group_activations(void)
{
    for (unsigned g = 0; g < T64MP_GROUPS; ++g)
        for (unsigned p = 0; p < TRACE_POSITIONS; ++p)
            for (unsigned c = 0; c < T64MP_GROUP; ++c)
                act_groups[g][p][c] = act_positions[p][g * T64MP_GROUP + c];
}

static void build_metadata(unsigned m)
{
    memcpy(metadata, scales, sizeof(scales));
    for (unsigned g = 0; g < T64MP_GROUPS; ++g)
        for (unsigned p = 0; p < m; ++p)
            t64mp_be32(metadata + 64u + (g * m + p) * 4u, (uint32_t)sums[p][g]);
}

static int64_t oracle_group(unsigned p, unsigned g, unsigned row)
{
    int64_t dot = 0;
    for (unsigned j = 0; j < T64MP_GROUP; ++j) {
        const unsigned column = g * T64MP_GROUP + j;
        dot += (int64_t)t64mp_load_code(codes, row, column) * act_positions[p][column];
    }
    const size_t scale_offset = ((size_t)g * (T64MP_ROWS / 8u) + row / 8u) * 2u;
    const uint16_t scale = t64mp_read_be16(scales + scale_offset);
    return t64mp_floor_div_512(dot * scale);
}

static void prepare_oracle(unsigned m)
{
    for (unsigned p = 0; p < m; ++p) {
        for (unsigned g = 0; g < T64MP_GROUPS; ++g) {
            for (unsigned row = 0; row < T64MP_ROWS; ++row) {
                const int64_t piece = oracle_group(p, g, row);
                oracle_group_values[p][g][row] = (int32_t)piece;
                oracle_prefix_values[p][g][row] = (int32_t)(piece +
                    (g ? oracle_prefix_values[p][g - 1u][row] : 0));
            }
        }
    }
}

static int64_t trace_model_group(const uint8_t *state, unsigned m, unsigned p,
                                 unsigned g, unsigned row, int64_t *raw_dot_out,
                                 int64_t *activation_sum_out, int32_t *metadata_sum_out)
{
    int64_t raw_dot = 0;
    int64_t activation_sum = 0;
    for (unsigned j = 0; j < T64MP_GROUP; ++j) {
        const int16_t activation = t64mp_q6trace_activation(state, p, j);
        const int weight = t64mp_q6trace_weight(state, row, j);
        raw_dot += (int64_t)(weight + 8) * activation;
        activation_sum += activation;
    }
    const uint16_t scale = t64mp_q6trace_scale(state, g, row);
    const int32_t metadata_sum = t64mp_q6trace_sum(state, g, p, m);
    *raw_dot_out = raw_dot;
    *activation_sum_out = activation_sum;
    *metadata_sum_out = metadata_sum;
    return t64mp_floor_div_512((raw_dot - (int64_t)metadata_sum * 8) * scale);
}

static int append_ints(char *buffer, size_t capacity, size_t *used,
                       const int32_t *values, unsigned count)
{
    for (unsigned i = 0; i < count; ++i) {
        const int n = snprintf(buffer + *used, capacity - *used, "%s%" PRId32,
                               i ? "," : "", values[i]);
        if (n < 0 || (size_t)n >= capacity - *used) return 0;
        *used += (size_t)n;
    }
    return 1;
}

static void print_inputs(const uint8_t *state, unsigned m, unsigned schedule,
                         unsigned repeat, unsigned group)
{
    char acts[2][128] = {{0}};
    char weights[128] = {0};
    for (unsigned p = 0; p < m; ++p) {
        size_t used = 0;
        int32_t selected[TRACE_SELECTED_VALUES];
        for (unsigned c = 0; c < TRACE_SELECTED_VALUES; ++c)
            selected[c] = t64mp_q6trace_activation(state, p, c);
        if (!append_ints(acts[p], sizeof(acts[p]), &used, selected, TRACE_SELECTED_VALUES))
            return;
    }
    {
        size_t used = 0;
        int32_t selected[TRACE_SELECTED_VALUES];
        for (unsigned c = 0; c < TRACE_SELECTED_VALUES; ++c)
            selected[c] = t64mp_q6trace_weight(state, 0, c);
        if (!append_ints(weights, sizeof(weights), &used, selected, TRACE_SELECTED_VALUES))
            return;
    }
    debugf("T64MPQTRACE,INPUT,m=%u,schedule=%c,repeat=%u,g=%u,scale_r0=%u,sum_p0=%" PRId32
           ",sum_p1=%" PRId32 ",act_p0_c0_7=%s,act_p1_c0_7=%s,w_r0_c0_7=%s\n",
           m, schedule == SCHEDULE_A ? 'A' : 'S', repeat, group,
           (unsigned)t64mp_q6trace_scale(state, group, 0),
           t64mp_q6trace_sum(state, group, 0, m),
           m > 1u ? t64mp_q6trace_sum(state, group, 1, m) : 0,
           acts[0], m > 1u ? acts[1] : "-", weights);
}

static void print_final_values(const uint8_t *state, unsigned m,
                               unsigned schedule, unsigned repeat,
                               unsigned group, unsigned position)
{
    int32_t candidate[T64MP_ROWS];
    int32_t oracle[T64MP_ROWS];
    char candidate_text[384] = {0};
    char oracle_text[384] = {0};
    size_t candidate_used = 0, oracle_used = 0;
    for (unsigned row = 0; row < T64MP_ROWS; ++row) {
        candidate[row] = t64mp_q6trace_output(state, position, row);
        oracle[row] = oracle_prefix_values[position][group][row];
    }
    if (!append_ints(candidate_text, sizeof(candidate_text), &candidate_used,
                     candidate, T64MP_ROWS) ||
        !append_ints(oracle_text, sizeof(oracle_text), &oracle_used,
                     oracle, T64MP_ROWS)) {
        debugf("T64MPQTRACE,FAIL,reason=final_row_format_overflow\n");
        return;
    }
    debugf("T64MPQTRACE,FINAL,m=%u,schedule=%c,repeat=%u,g=%u,p=%u,which=candidate,rows=%s\n",
           m, schedule == SCHEDULE_A ? 'A' : 'S', repeat, group, position, candidate_text);
    debugf("T64MPQTRACE,FINAL,m=%u,schedule=%c,repeat=%u,g=%u,p=%u,which=oracle,rows=%s\n",
           m, schedule == SCHEDULE_A ? 'A' : 'S', repeat, group, position, oracle_text);
}

static void inspect_group(const uint8_t *state, unsigned m, unsigned schedule,
                          unsigned repeat, const char *mode, unsigned group,
                          int32_t prior[TRACE_POSITIONS][T64MP_ROWS])
{
    int32_t candidate_flat[TRACE_POSITIONS * T64MP_ROWS];
    int32_t oracle_flat[TRACE_POSITIONS * T64MP_ROWS];
    unsigned errors = 0;
    int first_position = -1;
    int first_row = -1;

    for (unsigned p = 0; p < m; ++p) {
        for (unsigned row = 0; row < T64MP_ROWS; ++row) {
            const int32_t candidate = t64mp_q6trace_output(state, p, row);
            const int32_t oracle = oracle_prefix_values[p][group][row];
            candidate_flat[p * T64MP_ROWS + row] = candidate;
            oracle_flat[p * T64MP_ROWS + row] = oracle;
            if (candidate != oracle) {
                ++errors;
                if (first_position < 0) {
                    first_position = (int)p;
                    first_row = (int)row;
                }
            }
        }
    }

    const unsigned selected_p = first_position < 0 ? 0u : (unsigned)first_position;
    const unsigned selected_row = first_row < 0 ? 0u : (unsigned)first_row;
    const int32_t candidate_after = t64mp_q6trace_output(state, selected_p, selected_row);
    const int32_t oracle_after = oracle_prefix_values[selected_p][group][selected_row];
    const int64_t candidate_piece = (int64_t)candidate_after - prior[selected_p][selected_row];
    const int32_t expected_piece = oracle_group_values[selected_p][group][selected_row];
    int64_t raw_dot = 0;
    int64_t activation_sum = 0;
    int32_t metadata_sum = 0;
    const int64_t dmem_piece = trace_model_group(state, m, selected_p, group,
                                                 selected_row, &raw_dot,
                                                 &activation_sum, &metadata_sum);
    const uint32_t candidate_hash = t64q6mb_hash_i32_be(candidate_flat, m * T64MP_ROWS);
    const uint32_t oracle_hash = t64q6mb_hash_i32_be(oracle_flat, m * T64MP_ROWS);
    const unsigned si = schedule_index(schedule);
    const unsigned mi = m_index(m);
    const char *repeat_match = "na";

    if (repeat == 0u) {
        first_hash[si][mi][group] = candidate_hash;
        first_hash_seen[si][mi][group] = true;
    } else {
        repeat_match = first_hash_seen[si][mi][group] &&
                       first_hash[si][mi][group] == candidate_hash ? "yes" : "no";
    }

    debugf("T64MPQTRACE,GROUP,mode=%s,m=%u,schedule=%c,repeat=%u,g=%u,errors=%u,"
           "first_p=%d,first_r=%d,hash_c=%08" PRIx32 ",hash_o=%08" PRIx32
           ",repeat_match=%s,selected_p=%u,row=%u,cand_after=%" PRId32
           ",oracle_after=%" PRId32 ",cand_partial=%" PRId64 ",oracle_partial=%" PRId32
           ",dmem_partial=%" PRId64 ",raw_dot=%" PRId64 ",act_sum=%" PRId64
           ",meta_sum=%" PRId32 ",scale=%u\n",
           mode, m, schedule == SCHEDULE_A ? 'A' : 'S', repeat, group, errors,
           first_position, first_row, candidate_hash, oracle_hash,
           repeat_match, selected_p, selected_row, candidate_after,
           oracle_after, candidate_piece, expected_piece, dmem_piece, raw_dot,
           activation_sum, metadata_sum,
           (unsigned)t64mp_q6trace_scale(state, group, selected_row));

    if (repeat == 0u || strcmp(mode, "single") == 0)
        print_inputs(state, m, schedule, repeat, group);
    if (group + 1u == T64MP_GROUPS || strcmp(mode, "single") == 0)
        for (unsigned p = 0; p < m; ++p)
            print_final_values(state, m, schedule, repeat, group, p);

    for (unsigned p = 0; p < m; ++p)
        for (unsigned row = 0; row < T64MP_ROWS; ++row)
            prior[p][row] = t64mp_q6trace_output(state, p, row);
}

static void emit_dmem_snapshot(const uint8_t *state, unsigned m,
                               unsigned schedule, unsigned repeat,
                               unsigned group)
{
    static const char hex[] = "0123456789abcdef";
    char encoded[129];
    for (unsigned offset = 0; offset < T64MP_Q6_TRACE_STATE_BYTES; offset += 64u) {
        const unsigned count = T64MP_Q6_TRACE_STATE_BYTES - offset < 64u
            ? T64MP_Q6_TRACE_STATE_BYTES - offset : 64u;
        for (unsigned i = 0; i < count; ++i) {
            encoded[i * 2u] = hex[state[offset + i] >> 4];
            encoded[i * 2u + 1u] = hex[state[offset + i] & 15u];
        }
        encoded[count * 2u] = '\0';
        debugf("T64MPQTRACE,DMEM,fixture=0,m=%u,schedule=%c,repeat=%u,g=%u,"
               "offset=%u,hex=%s\n", m,
               schedule == SCHEDULE_A ? 'A' : 'S', repeat, group, offset, encoded);
    }
}

static void prepare_run(unsigned m)
{
    build_metadata(m);
    data_cache_hit_writeback(codes, sizeof(codes));
    data_cache_hit_writeback(scales, sizeof(scales));
    data_cache_hit_writeback(metadata, 64u + T64MP_GROUPS * m * 4u);
    data_cache_hit_writeback(act_groups, sizeof(act_groups));
    data_cache_hit_writeback_invalidate(output_planes, sizeof(output_planes));
    data_cache_hit_writeback_invalidate(trace_states, sizeof(trace_states));
}

static void submit_trace_group(unsigned m, unsigned schedule, unsigned group)
{
    rspq_write(multipos_overlay, COMMAND_MULTIPOS_GROUP_TRACE,
               physical24(codes + group * 1024u),
               physical24(&act_groups[group][0][0]), physical24(metadata),
               physical24(output_planes), m, schedule, group,
               physical24(trace_states[group]));
}

static void run_single_command(unsigned m, unsigned schedule)
{
    int32_t prior[TRACE_POSITIONS][T64MP_ROWS] = {{0}};
    prepare_run(m);
    submit_trace_group(m, schedule, 0u);
    rspq_flush();
    rspq_wait();
    data_cache_hit_invalidate(trace_states, sizeof(trace_states));
    inspect_group(trace_states[0], m, schedule, 0u, "single", 0u, prior);
}

static void run_sequence(unsigned m, unsigned schedule, unsigned repeat)
{
    int32_t prior[TRACE_POSITIONS][T64MP_ROWS] = {{0}};
    prepare_run(m);
    for (unsigned group = 0; group < TRACE_GROUPS; ++group)
        submit_trace_group(m, schedule, group);
    rspq_flush();
    rspq_wait();
    data_cache_hit_invalidate(trace_states, sizeof(trace_states));
    for (unsigned group = 0; group < TRACE_GROUPS; ++group) {
        inspect_group(trace_states[group], m, schedule, repeat, "sequence", group, prior);
        emit_dmem_snapshot(trace_states[group], m, schedule, repeat, group);
    }
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("rsp_multipos_q6_trace", "");
    debug_init_usblog();
    sc64aux_init(NULL);
    wait_ms(Q6_TRACE_BOOT_LISTENER_WAIT_MS);
    debugf("T64MPQTRACE,BOOT,stage=pre_rspq\n");

    rspq_init();
    multipos_overlay = rspq_overlay_register(&rsp_multipos_q6_trace);
    debugf("T64MPQTRACE,BOOT,stage=post_rspq_overlay\n");
    debugf("T64MPQTRACE,START,scope=diagnostic_only,fixture=0,m_values=1:2,"
           "single_command=group0,sequence=groups0_to7,repeats=2,"
           "dmem_snapshot_bytes=%u,input_manifest_sha256=%s,timing_claim=false\n",
           (unsigned)T64MP_Q6_TRACE_STATE_BYTES,
           T64_Q6_TRACE_INPUT_MANIFEST_SHA256);

    t64mp_build_fixture(0u, codes, scales, act_positions, sums);
    build_group_activations();
    for (unsigned m = 1u; m <= 2u; ++m) {
        prepare_oracle(m);
        for (unsigned schedule = SCHEDULE_A; schedule <= SCHEDULE_S; ++schedule) {
            debugf("T64MPQTRACE,CASE,m=%u,schedule=%c\n",
                   m, schedule == SCHEDULE_A ? 'A' : 'S');
            run_single_command(m, schedule);
            for (unsigned repeat = 0; repeat < TRACE_REPEAT_COUNT; ++repeat)
                run_sequence(m, schedule, repeat);
        }
    }

    debugf("T64MPQTRACE,DONE,ok=1,physical_performance_claim=false\n");
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
