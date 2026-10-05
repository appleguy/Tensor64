#include <libdragon.h>

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "hardware_telemetry.h"
#include "layer_archetype_probe.h"
#include "rsp/gemv_i4.h"
#include "rsp/mamba_scan.h"

#define LA_ASSET "codesign_experts.bin"
#define LA_HIDDEN 512u
#define LA_INTERMEDIATE 512u
#define LA_WEIGHT_BYTES ((LA_HIDDEN * LA_INTERMEDIATE) / 2u)
#define LA_PROJECTIONS 3u
#define LA_TOTAL_STREAM_BYTES (LA_WEIGHT_BYTES * LA_PROJECTIONS)
#define LA_REC_ROWS 256u
#define LA_REC_WIDTH 64u
#define LA_LOOP_REPEATS 4u
#define LA_TOTAL_CASES 5u

#define LA_PI_DRAM_REG (*(volatile uint32_t *)UINT32_C(0xA4600000))
#define LA_PI_CART_REG (*(volatile uint32_t *)UINT32_C(0xA4600004))
#define LA_PI_WR_LEN_REG (*(volatile uint32_t *)UINT32_C(0xA460000C))
#define LA_PI_STATUS_REG (*(volatile uint32_t *)UINT32_C(0xA4600010))

typedef struct {
    uint64_t lower_ticks;
    uint64_t upper_ticks;
    uint32_t hash;
} la_pi_stats_t;

static uint32_t la_hash_bytes(const void *data, uint32_t bytes, uint32_t hash)
{
    const uint8_t *p = data;
    for (uint32_t i = 0; i < bytes; ++i)
        hash = (hash ^ p[i]) * 16777619u;
    return hash;
}

static bool la_pi_wait_idle(uint32_t timeout_ticks)
{
    uint32_t start = TICKS_READ();
    while (LA_PI_STATUS_REG & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > timeout_ticks) {
            LA_PI_STATUS_REG = 3u;
            return false;
        }
    }
    return true;
}

static bool la_pi_read(uint8_t *dst, uint32_t cart_addr, uint32_t bytes,
    uint32_t *pre, uint32_t *post, uint32_t *done)
{
    if (!dst || !bytes || (cart_addr & 1u))
        return false;
    if (!la_pi_wait_idle((uint32_t)TICKS_PER_SECOND))
        return false;

    LA_PI_DRAM_REG = (uint32_t)(uintptr_t)dst & UINT32_C(0x1FFFFFFF);
    LA_PI_CART_REG = cart_addr & UINT32_C(0x1FFFFFFF);
    uint32_t t0 = TICKS_READ();
    LA_PI_WR_LEN_REG = bytes - 1u;
    uint32_t t1 = TICKS_READ();
    while (LA_PI_STATUS_REG & 3u) {
        if ((uint32_t)(TICKS_READ() - t1) > (uint32_t)TICKS_PER_SECOND) {
            LA_PI_STATUS_REG = 3u;
            return false;
        }
    }
    uint32_t t2 = TICKS_READ();
    if (pre) *pre = t0;
    if (post) *post = t1;
    if (done) *done = t2;
    return true;
}

static bool la_stream_weights(uint8_t *weights, uint32_t cart_addr,
    la_pi_stats_t *stats)
{
    uint32_t pre = 0, post = 0, done = 0;
    if (!la_pi_read(weights, cart_addr, LA_WEIGHT_BYTES, &pre, &post, &done))
        return false;
    stats->lower_ticks += (uint32_t)(done - post);
    stats->upper_ticks += (uint32_t)(done - pre);
    stats->hash = la_hash_bytes(weights, LA_WEIGHT_BYTES, stats->hash);
    return true;
}

static int16_t la_clamp_i16(int64_t x)
{
    if (x > 32767) return 32767;
    if (x < -32768) return -32768;
    return (int16_t)x;
}

static void la_integer_gate(const int32_t *gate, const int32_t *up,
    int16_t *hidden, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i) {
        int32_t g = gate[i] >> 5;
        int32_t u = up[i] >> 5;
        if (g < -128) g = -128;
        if (g > 127) g = 127;
        if (u < -512) u = -512;
        if (u > 511) u = 511;
        int32_t sigmoid_q8 = g + 128;
        int32_t silu = (g * sigmoid_q8) >> 8;
        hidden[i] = la_clamp_i16(((int64_t)silu * u) >> 5);
    }
}

static bool la_gated_ffn(uint32_t asset_base, uint32_t asset_bytes)
{
    if (asset_bytes < LA_TOTAL_STREAM_BYTES)
        return false;

    uint8_t *weights = malloc_uncached(LA_WEIGHT_BYTES);
    int16_t *input = malloc_uncached(LA_HIDDEN * sizeof(int16_t));
    int16_t *hidden = malloc_uncached(LA_INTERMEDIATE * sizeof(int16_t));
    int32_t *gate = malloc_uncached(LA_INTERMEDIATE * sizeof(int32_t));
    int32_t *up = malloc_uncached(LA_INTERMEDIATE * sizeof(int32_t));
    int32_t *output = malloc_uncached(LA_HIDDEN * sizeof(int32_t));
    if (!weights || !input || !hidden || !gate || !up || !output) {
        if (weights) free_uncached(weights);
        if (input) free_uncached(input);
        if (hidden) free_uncached(hidden);
        if (gate) free_uncached(gate);
        if (up) free_uncached(up);
        if (output) free_uncached(output);
        t64_hwtelemetry_logf("STATUS,layer_archetype_gated_ffn,failed\n");
        return false;
    }

    for (uint32_t i = 0; i < LA_HIDDEN; ++i)
        input[i] = (int16_t)((int32_t)((i * 37u + 11u) & 255u) - 127);

    la_pi_stats_t pi = {
        .lower_ticks = 0,
        .upper_ticks = 0,
        .hash = 2166136261u,
    };
    uint64_t rsp_ticks = 0u;
    uint64_t cpu_ticks = 0u;
    bool ok = true;

    t64_hwtelemetry_show_status("Stage 5: streamed gated FFN", 1, LA_TOTAL_CASES);
    uint32_t wall_start = TICKS_READ();

    ok &= la_stream_weights(weights, asset_base, &pi);
    uint32_t t0 = TICKS_READ();
    if (ok) {
        gemv_i4_submit(weights, input, gate, LA_HIDDEN, LA_INTERMEDIATE);
        rspq_wait();
    }
    rsp_ticks += (uint32_t)(TICKS_READ() - t0);

    ok &= la_stream_weights(weights, asset_base + LA_WEIGHT_BYTES, &pi);
    t0 = TICKS_READ();
    if (ok) {
        gemv_i4_submit(weights, input, up, LA_HIDDEN, LA_INTERMEDIATE);
        rspq_wait();
    }
    rsp_ticks += (uint32_t)(TICKS_READ() - t0);

    t0 = TICKS_READ();
    if (ok)
        la_integer_gate(gate, up, hidden, LA_INTERMEDIATE);
    cpu_ticks += (uint32_t)(TICKS_READ() - t0);

    ok &= la_stream_weights(weights, asset_base + 2u * LA_WEIGHT_BYTES, &pi);
    t0 = TICKS_READ();
    if (ok) {
        gemv_i4_submit(weights, hidden, output, LA_INTERMEDIATE, LA_HIDDEN);
        rspq_wait();
    }
    rsp_ticks += (uint32_t)(TICKS_READ() - t0);

    uint32_t wall_ticks = TICKS_READ() - wall_start;
    uint32_t checksum = ok ? la_hash_bytes(output,
        LA_HIDDEN * sizeof(int32_t), pi.hash) : 0u;
    uint32_t peak_scratch = LA_WEIGHT_BYTES +
        (LA_HIDDEN + LA_INTERMEDIATE) * sizeof(int16_t) +
        2u * LA_INTERMEDIATE * sizeof(int32_t) +
        LA_HIDDEN * sizeof(int32_t);

    t64_hwtelemetry_logf(
        "LAYER_ARCHETYPE,name=gated_ffn_i4,hidden=%u,intermediate=%u,"
        "projections=%u,streamed_bytes=%u,pi_lower_ticks=%" PRIu64
        ",pi_upper_ticks=%" PRIu64 ",rsp_ticks=%" PRIu64
        ",cpu_epilogue_ticks=%" PRIu64 ",wall_ticks=%" PRIu32
        ",peak_scratch_bytes=%u,weight_hash=%08" PRIx32
        ",checksum=%08" PRIx32
        ",overlap_mode=serial_baseline,"
        "scope=real_pi_real_rsp_integer_gate_reference,status=%s\n",
        (unsigned)LA_HIDDEN, (unsigned)LA_INTERMEDIATE,
        (unsigned)LA_PROJECTIONS, (unsigned)LA_TOTAL_STREAM_BYTES,
        pi.lower_ticks, pi.upper_ticks, rsp_ticks, cpu_ticks, wall_ticks,
        peak_scratch, pi.hash, checksum, ok ? "passed" : "failed");

    free_uncached(weights);
    free_uncached(input);
    free_uncached(hidden);
    free_uncached(gate);
    free_uncached(up);
    free_uncached(output);

    t64_hwtelemetry_logf("STATUS,layer_archetype_gated_ffn,%s\n",
        ok ? "passed" : "failed");
    return ok;
}


static bool la_recurrent_block(uint32_t asset_base, uint32_t asset_bytes)
{
    const uint32_t matrix_offset = 0x60000u;
    if (matrix_offset + LA_WEIGHT_BYTES > asset_bytes)
        return false;

    uint8_t *weights = malloc_uncached(LA_WEIGHT_BYTES);
    int16_t *input = malloc_uncached(LA_HIDDEN * sizeof(int16_t));
    int32_t *projected = malloc_uncached(LA_HIDDEN * sizeof(int32_t));
    int16_t *state = malloc_uncached(
        LA_REC_ROWS * LA_REC_WIDTH * sizeof(int16_t));
    int16_t *bc = malloc_uncached(2u * LA_REC_WIDTH * sizeof(int16_t));
    int16_t *rc = malloc_uncached(LA_REC_ROWS * 2u * sizeof(int16_t));
    int32_t *dots = malloc_uncached(LA_REC_ROWS * sizeof(int32_t));
    if (!weights || !input || !projected || !state || !bc || !rc || !dots) {
        if (weights) free_uncached(weights);
        if (input) free_uncached(input);
        if (projected) free_uncached(projected);
        if (state) free_uncached(state);
        if (bc) free_uncached(bc);
        if (rc) free_uncached(rc);
        if (dots) free_uncached(dots);
        t64_hwtelemetry_logf("STATUS,layer_archetype_recurrent,failed\n");
        return false;
    }

    for (uint32_t i = 0; i < LA_HIDDEN; ++i)
        input[i] = (int16_t)((int32_t)((i * 31u + 9u) & 255u) - 127);
    for (uint32_t i = 0; i < LA_REC_ROWS * LA_REC_WIDTH; ++i)
        state[i] = (int16_t)((int32_t)((i * 7u + 3u) & 127u) - 64);
    for (uint32_t row = 0; row < LA_REC_ROWS; ++row) {
        rc[row * 2u] = (int16_t)(29491 - (int32_t)(row & 31u));
        rc[row * 2u + 1u] = (int16_t)(1024 + (int32_t)(row & 63u));
    }

    t64_hwtelemetry_show_status("Stage 5: recurrent state block",
        2, LA_TOTAL_CASES);
    uint32_t wall_start = TICKS_READ();

    uint32_t pre = 0, post = 0, done = 0;
    bool ok = la_pi_read(weights, asset_base + matrix_offset,
        LA_WEIGHT_BYTES, &pre, &post, &done);
    uint32_t pi_lower = ok ? done - post : 0u;
    uint32_t pi_upper = ok ? done - pre : 0u;
    uint32_t weight_hash = ok ?
        la_hash_bytes(weights, LA_WEIGHT_BYTES, 2166136261u) : 0u;

    uint32_t gemv_start = TICKS_READ();
    if (ok) {
        gemv_i4_submit(weights, input, projected, LA_HIDDEN, LA_HIDDEN);
        rspq_wait();
    }
    uint32_t gemv_ticks = TICKS_READ() - gemv_start;

    uint32_t cpu_start = TICKS_READ();
    if (ok) {
        for (uint32_t i = 0; i < 2u * LA_REC_WIDTH; ++i) {
            int32_t x = projected[(i * 17u) & (LA_HIDDEN - 1u)] >> 8;
            bc[i] = la_clamp_i16(x);
        }
    }
    uint32_t cpu_setup_ticks = TICKS_READ() - cpu_start;

    uint32_t scan_start = TICKS_READ();
    if (ok) {
        mamba_scan_submit(state, bc, rc, dots, LA_REC_ROWS);
        rspq_wait();
    }
    uint32_t scan_ticks = TICKS_READ() - scan_start;
    uint32_t wall_ticks = TICKS_READ() - wall_start;

    uint32_t checksum = 0u;
    if (ok) {
        checksum = la_hash_bytes(state,
            LA_REC_ROWS * LA_REC_WIDTH * sizeof(int16_t), 2166136261u);
        checksum = la_hash_bytes(dots,
            LA_REC_ROWS * sizeof(int32_t), checksum);
    }

    uint32_t state_bytes =
        LA_REC_ROWS * LA_REC_WIDTH * sizeof(int16_t);
    uint32_t peak_scratch = LA_WEIGHT_BYTES +
        LA_HIDDEN * sizeof(int16_t) + LA_HIDDEN * sizeof(int32_t) +
        state_bytes + 2u * LA_REC_WIDTH * sizeof(int16_t) +
        LA_REC_ROWS * 2u * sizeof(int16_t) +
        LA_REC_ROWS * sizeof(int32_t);

    t64_hwtelemetry_logf(
        "LAYER_ARCHETYPE,name=recurrent_state_i4,hidden=%u,"
        "state_rows=%u,state_width=%u,streamed_bytes=%u,"
        "pi_lower_ticks=%" PRIu32 ",pi_upper_ticks=%" PRIu32
        ",gemv_rsp_ticks=%" PRIu32 ",scan_rsp_ticks=%" PRIu32
        ",cpu_setup_ticks=%" PRIu32 ",wall_ticks=%" PRIu32
        ",state_bytes=%u,peak_scratch_bytes=%u,weight_hash=%08" PRIx32
        ",checksum=%08" PRIx32
        ",scope=real_pi_real_rsp_projection_and_mamba_scan,status=%s\n",
        (unsigned)LA_HIDDEN, (unsigned)LA_REC_ROWS, (unsigned)LA_REC_WIDTH,
        (unsigned)LA_WEIGHT_BYTES, pi_lower, pi_upper, gemv_ticks,
        scan_ticks, cpu_setup_ticks, wall_ticks, state_bytes, peak_scratch,
        weight_hash, checksum, ok ? "passed" : "failed");

    free_uncached(weights);
    free_uncached(input);
    free_uncached(projected);
    free_uncached(state);
    free_uncached(bc);
    free_uncached(rc);
    free_uncached(dots);
    t64_hwtelemetry_logf("STATUS,layer_archetype_recurrent,%s\n",
        ok ? "passed" : "failed");
    return ok;
}

static void la_loop_quantize(const int32_t *output, int16_t *activation)
{
    for (uint32_t i = 0; i < LA_HIDDEN; ++i)
        activation[i] = la_clamp_i16((int64_t)output[i] >> 8);
}

static bool la_looped_depth_block(uint32_t asset_base, uint32_t asset_bytes)
{
    const uint32_t matrix_offset = 0x80000u;
    if (matrix_offset + LA_WEIGHT_BYTES > asset_bytes)
        return false;

    uint8_t *weights = malloc_uncached(LA_WEIGHT_BYTES);
    int16_t *activation = malloc_uncached(LA_HIDDEN * sizeof(int16_t));
    int32_t *output = malloc_uncached(LA_HIDDEN * sizeof(int32_t));
    if (!weights || !activation || !output) {
        if (weights) free_uncached(weights);
        if (activation) free_uncached(activation);
        if (output) free_uncached(output);
        t64_hwtelemetry_logf("STATUS,layer_archetype_looped_depth,failed\n");
        return false;
    }

    uint32_t reference_checksum = 0u;
    bool all_ok = true;
    for (uint32_t resident = 0; resident < 2u; ++resident) {
        for (uint32_t i = 0; i < LA_HIDDEN; ++i)
            activation[i] =
                (int16_t)((int32_t)((i * 43u + 5u) & 255u) - 127);

        t64_hwtelemetry_show_status(
            resident ? "Stage 5: looped depth resident" :
                "Stage 5: looped depth restream",
            3u + resident, LA_TOTAL_CASES);

        uint64_t pi_lower = 0u, pi_upper = 0u, rsp_ticks = 0u;
        uint64_t issued_bytes = 0u;
        uint32_t cpu_ticks = 0u;
        bool ok = true;
        uint32_t wall_start = TICKS_READ();

        if (resident) {
            uint32_t pre = 0, post = 0, done = 0;
            ok &= la_pi_read(weights, asset_base + matrix_offset,
                LA_WEIGHT_BYTES, &pre, &post, &done);
            if (ok) {
                pi_lower += done - post;
                pi_upper += done - pre;
                issued_bytes += LA_WEIGHT_BYTES;
            }
        }

        for (uint32_t loop = 0; loop < LA_LOOP_REPEATS && ok; ++loop) {
            if (!resident) {
                uint32_t pre = 0, post = 0, done = 0;
                ok &= la_pi_read(weights, asset_base + matrix_offset,
                    LA_WEIGHT_BYTES, &pre, &post, &done);
                if (!ok) break;
                pi_lower += done - post;
                pi_upper += done - pre;
                issued_bytes += LA_WEIGHT_BYTES;
            }

            uint32_t rsp_start = TICKS_READ();
            gemv_i4_submit(weights, activation, output,
                LA_HIDDEN, LA_HIDDEN);
            rspq_wait();
            rsp_ticks += (uint32_t)(TICKS_READ() - rsp_start);

            uint32_t cpu_start = TICKS_READ();
            la_loop_quantize(output, activation);
            cpu_ticks += (uint32_t)(TICKS_READ() - cpu_start);
        }
        uint32_t wall_ticks = TICKS_READ() - wall_start;
        uint32_t checksum = ok ? la_hash_bytes(activation,
            LA_HIDDEN * sizeof(int16_t), 2166136261u) : 0u;

        bool checksum_ok = true;
        if (!resident)
            reference_checksum = checksum;
        else
            checksum_ok = checksum == reference_checksum;
        ok &= checksum_ok;
        all_ok &= ok;

        t64_hwtelemetry_logf(
            "LAYER_ARCHETYPE,name=looped_depth_i4,mode=%s,hidden=%u,"
            "loops=%u,issued_bytes=%" PRIu64
            ",pi_lower_ticks=%" PRIu64 ",pi_upper_ticks=%" PRIu64
            ",rsp_ticks=%" PRIu64 ",cpu_epilogue_ticks=%" PRIu32
            ",wall_ticks=%" PRIu32 ",peak_scratch_bytes=%u,"
            "checksum=%08" PRIx32 ",reference_checksum=%08" PRIx32
            ",scope=real_pi_real_rsp_recurrent_activation,status=%s\n",
            resident ? "resident_once" : "restream_each_loop",
            (unsigned)LA_HIDDEN, (unsigned)LA_LOOP_REPEATS, issued_bytes,
            pi_lower, pi_upper, rsp_ticks, cpu_ticks, wall_ticks,
            (unsigned)(LA_WEIGHT_BYTES + LA_HIDDEN * sizeof(int16_t) +
                LA_HIDDEN * sizeof(int32_t)),
            checksum, reference_checksum, ok ? "passed" : "failed");
    }

    free_uncached(weights);
    free_uncached(activation);
    free_uncached(output);
    t64_hwtelemetry_logf("STATUS,layer_archetype_looped_depth,%s\n",
        all_ok ? "passed" : "failed");
    return all_ok;
}


#define LA_HYBRID_Q_HEADS 8u
#define LA_HYBRID_KV_HEADS 2u
#define LA_HYBRID_HEAD_DIM 64u
#define LA_HYBRID_CONTEXT 128u

static int8_t la_clamp_i8(int32_t x)
{
    if (x > 127) return 127;
    if (x < -128) return -128;
    return (int8_t)x;
}

static bool la_hybrid_attention_recurrent(uint32_t asset_base,
    uint32_t asset_bytes)
{
    const uint32_t matrix_offset = 0xA0000u;
    const uint32_t q_count = LA_HYBRID_Q_HEADS * LA_HYBRID_HEAD_DIM;
    const uint32_t kv_count =
        LA_HYBRID_KV_HEADS * LA_HYBRID_CONTEXT * LA_HYBRID_HEAD_DIM;
    const uint32_t scale_count = LA_HYBRID_KV_HEADS * LA_HYBRID_CONTEXT;
    const uint32_t score_count = LA_HYBRID_Q_HEADS * LA_HYBRID_CONTEXT;
    if (matrix_offset + LA_WEIGHT_BYTES > asset_bytes)
        return false;

    uint8_t *weights = malloc_uncached(LA_WEIGHT_BYTES);
    int16_t *input = malloc_uncached(LA_HIDDEN * sizeof(int16_t));
    int32_t *projected = malloc_uncached(LA_HIDDEN * sizeof(int32_t));
    int8_t *query = malloc_uncached(q_count);
    int8_t *keys = malloc_uncached(kv_count);
    int8_t *values = malloc_uncached(kv_count);
    float *key_scale = malloc_uncached(scale_count * sizeof(float));
    float *value_scale = malloc_uncached(scale_count * sizeof(float));
    float *scores = malloc_uncached(score_count * sizeof(float));
    float *attn_output = malloc_uncached(q_count * sizeof(float));
    int16_t *state = malloc_uncached(
        LA_REC_ROWS * LA_REC_WIDTH * sizeof(int16_t));
    int16_t *bc = malloc_uncached(2u * LA_REC_WIDTH * sizeof(int16_t));
    int16_t *rc = malloc_uncached(LA_REC_ROWS * 2u * sizeof(int16_t));
    int32_t *dots = malloc_uncached(LA_REC_ROWS * sizeof(int32_t));

    bool allocated = weights && input && projected && query && keys &&
        values && key_scale && value_scale && scores && attn_output &&
        state && bc && rc && dots;
    if (!allocated) {
        if (weights) free_uncached(weights);
        if (input) free_uncached(input);
        if (projected) free_uncached(projected);
        if (query) free_uncached(query);
        if (keys) free_uncached(keys);
        if (values) free_uncached(values);
        if (key_scale) free_uncached(key_scale);
        if (value_scale) free_uncached(value_scale);
        if (scores) free_uncached(scores);
        if (attn_output) free_uncached(attn_output);
        if (state) free_uncached(state);
        if (bc) free_uncached(bc);
        if (rc) free_uncached(rc);
        if (dots) free_uncached(dots);
        t64_hwtelemetry_logf("STATUS,layer_archetype_hybrid,failed\n");
        return false;
    }

    for (uint32_t i = 0; i < LA_HIDDEN; ++i)
        input[i] = (int16_t)((int32_t)((i * 19u + 13u) & 255u) - 127);
    for (uint32_t i = 0; i < kv_count; ++i) {
        keys[i] = (int8_t)((int32_t)((i * 17u + 31u) % 255u) - 127);
        values[i] = (int8_t)((int32_t)((i * 43u + 11u) % 255u) - 127);
    }
    for (uint32_t i = 0; i < scale_count; ++i) {
        key_scale[i] = 1.0f / (64.0f + (float)(i & 15u));
        value_scale[i] = 1.0f / (48.0f + (float)(i & 7u));
    }
    for (uint32_t i = 0; i < LA_REC_ROWS * LA_REC_WIDTH; ++i)
        state[i] = (int16_t)((int32_t)((i * 5u + 17u) & 127u) - 64);
    for (uint32_t row = 0; row < LA_REC_ROWS; ++row) {
        rc[row * 2u] = (int16_t)(29491 - (int32_t)(row & 31u));
        rc[row * 2u + 1u] = (int16_t)(1024 + (int32_t)(row & 63u));
    }
    memset(attn_output, 0, q_count * sizeof(float));

    t64_hwtelemetry_show_status(
        "Stage 5: parallel attention + recurrence", 5, LA_TOTAL_CASES);
    uint32_t wall_start = TICKS_READ();

    uint32_t pre = 0, post = 0, done = 0;
    bool ok = la_pi_read(weights, asset_base + matrix_offset,
        LA_WEIGHT_BYTES, &pre, &post, &done);
    uint32_t pi_lower = ok ? done - post : 0u;
    uint32_t pi_upper = ok ? done - pre : 0u;

    uint32_t gemv_start = TICKS_READ();
    if (ok) {
        gemv_i4_submit(weights, input, projected, LA_HIDDEN, LA_HIDDEN);
        rspq_wait();
    }
    uint32_t gemv_ticks = TICKS_READ() - gemv_start;

    uint32_t setup_start = TICKS_READ();
    if (ok) {
        for (uint32_t i = 0; i < q_count; ++i)
            query[i] = la_clamp_i8(projected[i] >> 8);
        for (uint32_t i = 0; i < 2u * LA_REC_WIDTH; ++i)
            bc[i] = la_clamp_i16(
                (int64_t)projected[(i * 17u) & (LA_HIDDEN - 1u)] >> 8);
    }
    uint32_t cpu_setup_ticks = TICKS_READ() - setup_start;

    uint32_t parallel_start = TICKS_READ();
    if (ok)
        mamba_scan_submit(state, bc, rc, dots, LA_REC_ROWS);

    uint32_t dot_start = TICKS_READ();
    if (ok) {
        for (uint32_t qh = 0; qh < LA_HYBRID_Q_HEADS; ++qh) {
            uint32_t kvh =
                (qh * LA_HYBRID_KV_HEADS) / LA_HYBRID_Q_HEADS;
            const int8_t *q = query + qh * LA_HYBRID_HEAD_DIM;
            for (uint32_t t = 0; t < LA_HYBRID_CONTEXT; ++t) {
                const int8_t *k = keys +
                    ((size_t)kvh * LA_HYBRID_CONTEXT + t) *
                    LA_HYBRID_HEAD_DIM;
                int32_t dot = 0;
                for (uint32_t d = 0; d < LA_HYBRID_HEAD_DIM; ++d)
                    dot += (int32_t)q[d] * k[d];
                scores[qh * LA_HYBRID_CONTEXT + t] =
                    (float)dot *
                    key_scale[kvh * LA_HYBRID_CONTEXT + t] *
                    (1.0f / 8.0f);
            }
        }
    }
    uint32_t dot_ticks = TICKS_READ() - dot_start;

    uint32_t softmax_start = TICKS_READ();
    if (ok) {
        for (uint32_t qh = 0; qh < LA_HYBRID_Q_HEADS; ++qh) {
            float *row = scores + qh * LA_HYBRID_CONTEXT;
            float maximum = row[0];
            for (uint32_t t = 1; t < LA_HYBRID_CONTEXT; ++t)
                if (row[t] > maximum) maximum = row[t];
            float sum = 0.0f;
            for (uint32_t t = 0; t < LA_HYBRID_CONTEXT; ++t) {
                row[t] = expf(row[t] - maximum);
                sum += row[t];
            }
            float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (uint32_t t = 0; t < LA_HYBRID_CONTEXT; ++t)
                row[t] *= inv;
        }
    }
    uint32_t softmax_ticks = TICKS_READ() - softmax_start;

    uint32_t value_start = TICKS_READ();
    if (ok) {
        for (uint32_t qh = 0; qh < LA_HYBRID_Q_HEADS; ++qh) {
            uint32_t kvh =
                (qh * LA_HYBRID_KV_HEADS) / LA_HYBRID_Q_HEADS;
            float *out = attn_output + qh * LA_HYBRID_HEAD_DIM;
            const float *prob = scores + qh * LA_HYBRID_CONTEXT;
            for (uint32_t t = 0; t < LA_HYBRID_CONTEXT; ++t) {
                const int8_t *v = values +
                    ((size_t)kvh * LA_HYBRID_CONTEXT + t) *
                    LA_HYBRID_HEAD_DIM;
                float p = prob[t] *
                    value_scale[kvh * LA_HYBRID_CONTEXT + t];
                for (uint32_t d = 0; d < LA_HYBRID_HEAD_DIM; ++d)
                    out[d] += p * (float)v[d];
            }
        }
    }
    uint32_t value_ticks = TICKS_READ() - value_start;
    uint32_t attention_ticks = dot_ticks + softmax_ticks + value_ticks;

    uint32_t wait_start = TICKS_READ();
    if (ok)
        rspq_wait();
    uint32_t post_attention_rsp_wait_ticks = TICKS_READ() - wait_start;
    uint32_t parallel_wall_ticks = TICKS_READ() - parallel_start;
    uint32_t wall_ticks = TICKS_READ() - wall_start;

    uint32_t attention_hash = ok ? la_hash_bytes(attn_output,
        q_count * sizeof(float), 2166136261u) : 0u;
    uint32_t recurrent_hash = 0u;
    if (ok) {
        recurrent_hash = la_hash_bytes(state,
            LA_REC_ROWS * LA_REC_WIDTH * sizeof(int16_t), 2166136261u);
        recurrent_hash = la_hash_bytes(dots,
            LA_REC_ROWS * sizeof(int32_t), recurrent_hash);
    }
    uint32_t checksum = attention_hash ^
        ((recurrent_hash << 7) | (recurrent_hash >> 25));

    uint32_t resident_kv_bytes =
        2u * kv_count + 2u * scale_count * sizeof(float);
    uint32_t logical_kv_read_bytes =
        LA_HYBRID_Q_HEADS * LA_HYBRID_CONTEXT *
        (2u * LA_HYBRID_HEAD_DIM + 2u * sizeof(float));
    uint32_t recurrent_state_bytes =
        LA_REC_ROWS * LA_REC_WIDTH * sizeof(int16_t);
    uint32_t peak_scratch =
        LA_WEIGHT_BYTES + LA_HIDDEN * sizeof(int16_t) +
        LA_HIDDEN * sizeof(int32_t) +
        q_count + 2u * kv_count +
        2u * scale_count * sizeof(float) +
        score_count * sizeof(float) + q_count * sizeof(float) +
        recurrent_state_bytes + 2u * LA_REC_WIDTH * sizeof(int16_t) +
        LA_REC_ROWS * 2u * sizeof(int16_t) +
        LA_REC_ROWS * sizeof(int32_t);

    t64_hwtelemetry_logf(
        "LAYER_ARCHETYPE,name=hybrid_gqa_recurrent_i4,hidden=%u,"
        "q_heads=%u,kv_heads=%u,head_dim=%u,context=%u,"
        "streamed_bytes=%u,pi_lower_ticks=%" PRIu32
        ",pi_upper_ticks=%" PRIu32 ",projection_rsp_ticks=%" PRIu32
        ",cpu_setup_ticks=%" PRIu32 ",attention_dot_ticks=%" PRIu32
        ",attention_softmax_ticks=%" PRIu32 ",attention_value_ticks=%" PRIu32
        ",attention_ticks=%" PRIu32 ",parallel_wall_ticks=%" PRIu32
        ",post_attention_rsp_wait_ticks=%" PRIu32 ",wall_ticks=%" PRIu32
        ",resident_kv_bytes=%u,logical_kv_read_bytes=%u,"
        "recurrent_state_bytes=%u,peak_scratch_bytes=%u,"
        "attention_checksum=%08" PRIx32 ",recurrent_checksum=%08" PRIx32
        ",checksum=%08" PRIx32
        ",scope=real_pi_real_rsp_mamba_cpu_gqa_parallel,status=%s\n",
        (unsigned)LA_HIDDEN, (unsigned)LA_HYBRID_Q_HEADS,
        (unsigned)LA_HYBRID_KV_HEADS, (unsigned)LA_HYBRID_HEAD_DIM,
        (unsigned)LA_HYBRID_CONTEXT, (unsigned)LA_WEIGHT_BYTES,
        pi_lower, pi_upper, gemv_ticks, cpu_setup_ticks, dot_ticks,
        softmax_ticks, value_ticks, attention_ticks, parallel_wall_ticks,
        post_attention_rsp_wait_ticks, wall_ticks, resident_kv_bytes,
        logical_kv_read_bytes, recurrent_state_bytes, peak_scratch,
        attention_hash, recurrent_hash, checksum, ok ? "passed" : "failed");

    free_uncached(weights);
    free_uncached(input);
    free_uncached(projected);
    free_uncached(query);
    free_uncached(keys);
    free_uncached(values);
    free_uncached(key_scale);
    free_uncached(value_scale);
    free_uncached(scores);
    free_uncached(attn_output);
    free_uncached(state);
    free_uncached(bc);
    free_uncached(rc);
    free_uncached(dots);
    t64_hwtelemetry_logf("STATUS,layer_archetype_hybrid,%s\n",
        ok ? "passed" : "failed");
    return ok;
}

bool t64_layer_archetype_probe_run(bool expansion_pak)
{
    int ret = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base = ret == DFS_ESUCCESS ? dfs_rom_addr(LA_ASSET) : 0u;
    int asset_size = ret == DFS_ESUCCESS ? dfs_rom_size(LA_ASSET) : 0;

    t64_hwtelemetry_logf(
        "META,schema=13,kind=layer_archetype_probe,ticks_per_second=%" PRIu32
        ",rdram_bytes=%d,expansion_pak=%u,compiler=%s\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(),
        (unsigned)expansion_pak, __VERSION__);
    t64_hwtelemetry_logf(
        "NOTE,stage5=composed_archetypes;PI_is_issue_to_completion_bracket;"
        "RSP_is_submit_plus_wait;integer_gate_is_reference_not_final_numerics;"
        "looped_modes_require_matching_final_checksum\n");

    if (!base || asset_size < (int)LA_TOTAL_STREAM_BYTES) {
        t64_hwtelemetry_logf(
            "LAYER_ARCHETYPE,status=asset_missing,dfs=%d,base=%08" PRIx32
            ",asset_bytes=%d,required=%u\n",
            ret, base, asset_size, (unsigned)LA_TOTAL_STREAM_BYTES);
        t64_hwtelemetry_logf("STATUS,layer_archetypes,failed\n");
        return false;
    }

    bool gated_ok = la_gated_ffn(base, (uint32_t)asset_size);
    bool recurrent_ok = la_recurrent_block(base, (uint32_t)asset_size);
    bool looped_ok = la_looped_depth_block(base, (uint32_t)asset_size);
    bool hybrid_ok = la_hybrid_attention_recurrent(
        base, (uint32_t)asset_size);
    bool ok = gated_ok && recurrent_ok && looped_ok && hybrid_ok;
    t64_hwtelemetry_logf("STATUS,layer_archetypes,%s\n",
        ok ? "passed" : "failed");
    return ok;
}
