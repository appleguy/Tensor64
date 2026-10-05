#include <libdragon.h>

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "hardware_telemetry.h"
#include "rdram_integrated_probe.h"
#include "rdram_tuning.h"
#include "rsp/gemv_i4.h"

#ifndef T64_RDRAM_TUNING_DIRECTION
#define T64_RDRAM_TUNING_DIRECTION (-1)
#endif
#ifndef T64_RDRAM_TUNING_MAX_STEPS
#define T64_RDRAM_TUNING_MAX_STEPS 3
#endif
#ifndef T64_RDRAM_TUNING_REQUIRE_ARM
#define T64_RDRAM_TUNING_REQUIRE_ARM 1
#endif

#define RT_PI_ASSET "pi_blob.bin"
#define RT_SCRATCH_BYTES (64u * 1024u)
#define RT_PI_BUFFER_BYTES (512u * 1024u)
#define RT_MODEL_HIDDEN 512u
#define RT_MODEL_WEIGHT_BYTES ((RT_MODEL_HIDDEN * RT_MODEL_HIDDEN) / 2u)
#define RT_MODEL_STREAM_BYTES (3u * RT_MODEL_WEIGHT_BYTES)

#define RT_PI_DRAM_REG (*(volatile uint32_t *)UINT32_C(0xA4600000))
#define RT_PI_CART_REG (*(volatile uint32_t *)UINT32_C(0xA4600004))
#define RT_PI_WR_LEN_REG (*(volatile uint32_t *)UINT32_C(0xA460000C))
#define RT_PI_STATUS_REG (*(volatile uint32_t *)UINT32_C(0xA4600010))

enum {
    RT_CK_BASELINE = 1,
    RT_CK_CANDIDATE_BEGIN = 2,
    RT_CK_APPLIED = 3,
    RT_CK_RAM = 4,
    RT_CK_PI = 5,
    RT_CK_OVERLAP = 6,
    RT_CK_MODEL = 7,
    RT_CK_RESTORE = 8,
    RT_CK_DONE = 9,
};

typedef struct {
    uint32_t bytes;
    uint32_t offset;
    uint32_t reference_crc;
} rt_pi_case_t;

static rt_pi_case_t g_pi_cases[] = {
    {4096u,   0x00001000u, 0u},
    {65536u,  0x00020000u, 0u},
    {524288u, 0x00040000u, 0u},
};

typedef struct {
    uint32_t pi_asset_base;
    uint32_t pi_asset_bytes;
    uint8_t *scratch;
    uint8_t *pi_buffer;
    uint8_t *rsp_weights;
    int16_t *rsp_activation;
    int32_t *rsp_output;
    int16_t *model_hidden;
    int32_t *model_gate;
    int32_t *model_up;
    int32_t *model_output;
    uint32_t baseline_overlap_checksum;
    uint32_t baseline_model_checksum;
} rt_context_t;

static uint32_t rt_hash_bytes(const void *data, uint32_t bytes, uint32_t hash)
{
    const uint8_t *p = data;
    for (uint32_t i = 0; i < bytes; ++i)
        hash = (hash ^ p[i]) * 16777619u;
    return hash;
}

static uint32_t rt_crc32(const uint8_t *data, uint32_t size)
{
    uint32_t crc = UINT32_MAX;
    for (uint32_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (UINT32_C(0xEDB88320) &
                (uint32_t)-(int32_t)(crc & 1u));
    }
    return ~crc;
}

static uint32_t rt_pack_detail(uint32_t phase, uint32_t baseline, uint32_t candidate)
{
    return ((phase & 0xFFu) << 24) |
        ((baseline & 0xFFu) << 8) | (candidate & 0xFFu);
}

static void rt_checkpoint(uint32_t phase, uint32_t current, uint32_t total,
    uint32_t baseline, uint32_t candidate)
{
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, current, total,
        rt_pack_detail(phase, baseline, candidate));
}

static uint32_t rt_latency_raw(void)
{
    t64_rdram_tuning_snapshot_t s;
    t64_rdram_capture_snapshot(&s);
    return s.ri.latency;
}

static uint32_t rt_error_raw(void)
{
    t64_rdram_tuning_snapshot_t s;
    t64_rdram_capture_snapshot(&s);
    return s.ri.rerror;
}

static bool rt_pi_wait_idle(uint32_t timeout_ticks)
{
    uint32_t start = TICKS_READ();
    while (RT_PI_STATUS_REG & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > timeout_ticks) {
            RT_PI_STATUS_REG = 3u;
            return false;
        }
    }
    return true;
}

static bool rt_pi_start(void *dst, uint32_t cart_addr, uint32_t bytes,
    uint32_t *pre, uint32_t *post)
{
    if (!dst || !bytes || (cart_addr & 1u))
        return false;
    if (!rt_pi_wait_idle((uint32_t)TICKS_PER_SECOND))
        return false;
    RT_PI_DRAM_REG = (uint32_t)(uintptr_t)dst & UINT32_C(0x1FFFFFFF);
    RT_PI_CART_REG = cart_addr & UINT32_C(0x1FFFFFFF);
    uint32_t t0 = TICKS_READ();
    RT_PI_WR_LEN_REG = bytes - 1u;
    uint32_t t1 = TICKS_READ();
    if (pre) *pre = t0;
    if (post) *post = t1;
    return true;
}

static bool rt_pi_finish(uint32_t post, uint32_t *done)
{
    while (RT_PI_STATUS_REG & 3u) {
        if ((uint32_t)(TICKS_READ() - post) > (uint32_t)TICKS_PER_SECOND) {
            RT_PI_STATUS_REG = 3u;
            return false;
        }
    }
    if (done) *done = TICKS_READ();
    return true;
}

static bool rt_pi_read(void *dst, uint32_t cart_addr, uint32_t bytes,
    uint32_t *pre, uint32_t *post, uint32_t *done)
{
    uint32_t t1 = 0;
    if (!rt_pi_start(dst, cart_addr, bytes, pre, &t1))
        return false;
    if (post) *post = t1;
    return rt_pi_finish(t1, done);
}

static bool rt_ram_probe(rt_context_t *ctx, uint32_t latency, const char *phase)
{
    const t64_rdram_pattern_t patterns[] = {
        T64_RDRAM_PATTERN_ADDRESS,
        T64_RDRAM_PATTERN_PRNG,
    };
    const size_t words = RT_SCRATCH_BYTES / sizeof(uint32_t);
    bool ok = true;
    for (uint32_t i = 0; i < 2u; ++i) {
        uint32_t seed = UINT32_C(0x52414D00) ^ (latency << 8) ^ i;
        t64_rdram_fill_pattern((volatile uint32_t *)ctx->scratch,
            words, patterns[i], seed);
        t64_rdram_check_result_t r = t64_rdram_check_pattern(
            (const volatile uint32_t *)ctx->scratch, words, patterns[i], seed);
        t64_hwtelemetry_logf(
            "RDRAM_TUNE_RAM,phase=%s,latency=%" PRIu32
            ",pattern=%u,passed=%u,crc=%08" PRIx32
            ",first_bad=%lu,expected=%08" PRIx32 ",actual=%08" PRIx32 "\n",
            phase, latency, (unsigned)patterns[i], r.passed ? 1u : 0u,
            r.crc32, (unsigned long)r.first_bad_word, r.expected, r.actual);
        ok &= r.passed;
    }
    return ok;
}

static bool rt_pi_probe(rt_context_t *ctx, uint32_t latency,
    const char *phase, bool establish_reference)
{
    bool ok = true;
    for (uint32_t ci = 0; ci < 3u; ++ci) {
        rt_pi_case_t *c = &g_pi_cases[ci];
        uint64_t lower_sum = 0, upper_sum = 0;
        uint32_t min_lower = UINT32_MAX, max_upper = 0;
        uint32_t crc = 0;
        bool case_ok = true;
        for (uint32_t sample = 0; sample < 8u; ++sample) {
            uint32_t pre = 0, post = 0, done = 0;
            if (!rt_pi_read(ctx->pi_buffer,
                    ctx->pi_asset_base + c->offset, c->bytes,
                    &pre, &post, &done)) {
                case_ok = false;
                break;
            }
            crc = rt_crc32(ctx->pi_buffer, c->bytes);
            if (establish_reference && sample == 0)
                c->reference_crc = crc;
            if (!c->reference_crc || crc != c->reference_crc) {
                case_ok = false;
                break;
            }
            uint32_t lower = done - post;
            uint32_t upper = done - pre;
            lower_sum += lower;
            upper_sum += upper;
            if (lower < min_lower) min_lower = lower;
            if (upper > max_upper) max_upper = upper;
        }
        t64_hwtelemetry_logf(
            "RDRAM_TUNE_PI,phase=%s,latency=%" PRIu32 ",bytes=%" PRIu32
            ",samples=8,passed=%u,lower_sum_ticks=%" PRIu64
            ",upper_sum_ticks=%" PRIu64 ",min_lower_ticks=%" PRIu32
            ",max_upper_ticks=%" PRIu32 ",crc=%08" PRIx32 "\n",
            phase, latency, c->bytes, case_ok ? 1u : 0u,
            lower_sum, upper_sum,
            min_lower == UINT32_MAX ? 0u : min_lower, max_upper, crc);
        ok &= case_ok;
    }
    return ok;
}

static void rt_fill_rsp_fixture(rt_context_t *ctx)
{
    for (uint32_t row = 0; row < RT_MODEL_HIDDEN; ++row) {
        for (uint32_t col = 0; col < RT_MODEL_HIDDEN; col += 2u) {
            uint32_t i0 = row * RT_MODEL_HIDDEN + col;
            uint32_t i1 = i0 + 1u;
            int8_t q0 = (int8_t)((int32_t)((i0 * 13u + 7u) & 15u) - 8);
            int8_t q1 = (int8_t)((int32_t)((i1 * 13u + 7u) & 15u) - 8);
            ctx->rsp_weights[i0 >> 1] =
                ((uint8_t)q0 & 0xFu) | (((uint8_t)q1 & 0xFu) << 4);
        }
    }
    for (uint32_t i = 0; i < RT_MODEL_HIDDEN; ++i)
        ctx->rsp_activation[i] =
            (int16_t)((int32_t)((i * 37u + 11u) & 255u) - 127);
}

static bool rt_overlap_probe(rt_context_t *ctx, uint32_t latency,
    const char *phase, bool establish_reference)
{
    /*
     * rt_model_probe() reuses rsp_weights as its streamed matrix buffer.
     * Rebuild the resident overlap fixture every time so baseline/candidates
     * exercise identical RSP inputs independent of preceding phases.
     */
    rt_fill_rsp_fixture(ctx);
    uint32_t pre = 0, post = 0;
    if (!rt_pi_start(ctx->pi_buffer,
            ctx->pi_asset_base + g_pi_cases[2].offset,
            g_pi_cases[2].bytes, &pre, &post))
        return false;

    uint32_t rsp_start = TICKS_READ();
    gemv_i4_submit(ctx->rsp_weights, ctx->rsp_activation,
        ctx->rsp_output, RT_MODEL_HIDDEN, RT_MODEL_HIDDEN);
    rspq_wait();
    uint32_t rsp_done = TICKS_READ();

    uint32_t pi_done = 0;
    bool pi_ok = rt_pi_finish(post, &pi_done);
    uint32_t both_done = TICKS_READ();
    uint32_t checksum = rt_hash_bytes(ctx->rsp_output,
        RT_MODEL_HIDDEN * sizeof(int32_t), 2166136261u);

    bool checksum_ok = true;
    if (establish_reference)
        ctx->baseline_overlap_checksum = checksum;
    else
        checksum_ok = checksum == ctx->baseline_overlap_checksum;

    bool ok = pi_ok && checksum_ok;
    t64_hwtelemetry_logf(
        "RDRAM_TUNE_OVERLAP,phase=%s,latency=%" PRIu32
        ",pi_bytes=%u,passed=%u,rsp_ticks=%" PRIu32
        ",post_rsp_pi_wait_ticks=%" PRIu32
        ",both_wall_ticks=%" PRIu32
        ",pi_done_observed_ticks=%" PRIu32
        ",checksum=%08" PRIx32 ",reference_checksum=%08" PRIx32
        ",note=pi_done_is_observed_after_rsp_not_isolated_service\n",
        phase, latency, (unsigned)g_pi_cases[2].bytes, ok ? 1u : 0u,
        rsp_done - rsp_start,
        pi_done > rsp_done ? pi_done - rsp_done : 0u,
        both_done - pre, pi_done - post, checksum,
        ctx->baseline_overlap_checksum);
    return ok;
}

static int16_t rt_clamp_i16(int64_t x)
{
    if (x > 32767) return 32767;
    if (x < -32768) return -32768;
    return (int16_t)x;
}

static void rt_model_gate(const int32_t *gate, const int32_t *up,
    int16_t *hidden)
{
    for (uint32_t i = 0; i < RT_MODEL_HIDDEN; ++i) {
        int32_t g = gate[i] >> 5;
        int32_t u = up[i] >> 5;
        if (g < -128) g = -128;
        if (g > 127) g = 127;
        if (u < -512) u = -512;
        if (u > 511) u = 511;
        int32_t sigmoid_q8 = g + 128;
        int32_t silu = (g * sigmoid_q8) >> 8;
        hidden[i] = rt_clamp_i16(((int64_t)silu * u) >> 5);
    }
}

static bool rt_model_probe(rt_context_t *ctx, uint32_t latency,
    const char *phase, bool establish_reference)
{
    const uint32_t offsets[3] = {0u, 0x20000u, 0x40000u};
    int32_t *outputs[3] = {
        ctx->model_gate, ctx->model_up, ctx->model_output
    };
    const int16_t *activations[3] = {
        ctx->rsp_activation, ctx->rsp_activation, ctx->model_hidden
    };
    uint64_t pi_lower = 0, pi_upper = 0, rsp_ticks = 0;
    uint32_t cpu_ticks = 0;
    bool ok = true;
    uint32_t wall_start = TICKS_READ();

    for (uint32_t projection = 0; projection < 3u; ++projection) {
        uint32_t pre = 0, post = 0, done = 0;
        if (!rt_pi_read(ctx->rsp_weights,
                ctx->pi_asset_base + offsets[projection],
                RT_MODEL_WEIGHT_BYTES, &pre, &post, &done)) {
            ok = false;
            break;
        }
        pi_lower += (uint32_t)(done - post);
        pi_upper += (uint32_t)(done - pre);

        uint32_t rsp_start = TICKS_READ();
        gemv_i4_submit(ctx->rsp_weights, activations[projection],
            outputs[projection], RT_MODEL_HIDDEN, RT_MODEL_HIDDEN);
        rspq_wait();
        rsp_ticks += (uint32_t)(TICKS_READ() - rsp_start);

        if (projection == 1u) {
            uint32_t cpu_start = TICKS_READ();
            rt_model_gate(ctx->model_gate, ctx->model_up,
                ctx->model_hidden);
            cpu_ticks += (uint32_t)(TICKS_READ() - cpu_start);
        }
    }

    uint32_t wall_ticks = TICKS_READ() - wall_start;
    uint32_t checksum = ok ? rt_hash_bytes(ctx->model_output,
        RT_MODEL_HIDDEN * sizeof(int32_t), 2166136261u) : 0u;
    bool checksum_ok = true;
    if (establish_reference)
        ctx->baseline_model_checksum = checksum;
    else
        checksum_ok = checksum == ctx->baseline_model_checksum;
    ok &= checksum_ok;

    t64_hwtelemetry_logf(
        "RDRAM_TUNE_MODEL,phase=%s,latency=%" PRIu32
        ",streamed_bytes=%u,passed=%u,pi_lower_ticks=%" PRIu64
        ",pi_upper_ticks=%" PRIu64 ",rsp_ticks=%" PRIu64
        ",cpu_epilogue_ticks=%" PRIu32 ",wall_ticks=%" PRIu32
        ",checksum=%08" PRIx32 ",reference_checksum=%08" PRIx32
        ",schedule=serial_pi_rsp_gated_ffn\n",
        phase, latency, (unsigned)RT_MODEL_STREAM_BYTES, ok ? 1u : 0u,
        pi_lower, pi_upper, rsp_ticks, cpu_ticks, wall_ticks,
        checksum, ctx->baseline_model_checksum);
    return ok;
}

static bool rt_measure_profile(rt_context_t *ctx, uint32_t latency,
    const char *phase, bool establish_reference, uint32_t current,
    uint32_t total, uint32_t baseline)
{
    bool ok = true;
    rt_checkpoint(RT_CK_RAM, current, total, baseline, latency);
    ok &= rt_ram_probe(ctx, latency, phase);
    if (!ok) return false;

    rt_checkpoint(RT_CK_PI, current, total, baseline, latency);
    ok &= rt_pi_probe(ctx, latency, phase, establish_reference);
    if (!ok) return false;

    rt_checkpoint(RT_CK_OVERLAP, current, total, baseline, latency);
    ok &= rt_overlap_probe(ctx, latency, phase, establish_reference);
    if (!ok) return false;

    rt_checkpoint(RT_CK_MODEL, current, total, baseline, latency);
    ok &= rt_model_probe(ctx, latency, phase, establish_reference);
    return ok;
}

static bool rt_wait_for_arm(void)
{
#if !T64_RDRAM_TUNING_REQUIRE_ARM
    return true;
#else
    t64_hwtelemetry_show_status(
        "RI_LATENCY writes: hold Z + START for 2 seconds", 0, 0);
    t64_hwtelemetry_logf("RDRAM_TUNING,arm=waiting_for_z_start\n");
    t64_hwtelemetry_flush(false);
    joypad_init();
    unsigned held_ms = 0;
    for (;;) {
        joypad_poll();
        joypad_buttons_t b = joypad_get_buttons(JOYPAD_PORT_1);
        if (b.z && b.start) {
            held_ms += 20;
            if (held_ms >= 2000) {
                t64_hwtelemetry_logf("RDRAM_TUNING,arm=confirmed\n");
                t64_hwtelemetry_flush(false);
                return true;
            }
        } else {
            held_ms = 0;
        }
        wait_ms(20);
    }
#endif
}

static bool rt_alloc_context(rt_context_t *ctx)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->scratch = malloc_uncached(RT_SCRATCH_BYTES);
    ctx->pi_buffer = malloc_uncached(RT_PI_BUFFER_BYTES);
    ctx->rsp_weights = malloc_uncached(RT_MODEL_WEIGHT_BYTES);
    ctx->rsp_activation = malloc_uncached(RT_MODEL_HIDDEN * sizeof(int16_t));
    ctx->rsp_output = malloc_uncached(RT_MODEL_HIDDEN * sizeof(int32_t));
    ctx->model_hidden = malloc_uncached(RT_MODEL_HIDDEN * sizeof(int16_t));
    ctx->model_gate = malloc_uncached(RT_MODEL_HIDDEN * sizeof(int32_t));
    ctx->model_up = malloc_uncached(RT_MODEL_HIDDEN * sizeof(int32_t));
    ctx->model_output = malloc_uncached(RT_MODEL_HIDDEN * sizeof(int32_t));
    return ctx->scratch && ctx->pi_buffer && ctx->rsp_weights &&
        ctx->rsp_activation && ctx->rsp_output && ctx->model_hidden &&
        ctx->model_gate && ctx->model_up && ctx->model_output;
}

static void rt_free_context(rt_context_t *ctx)
{
    if (ctx->scratch) free_uncached(ctx->scratch);
    if (ctx->pi_buffer) free_uncached(ctx->pi_buffer);
    if (ctx->rsp_weights) free_uncached(ctx->rsp_weights);
    if (ctx->rsp_activation) free_uncached(ctx->rsp_activation);
    if (ctx->rsp_output) free_uncached(ctx->rsp_output);
    if (ctx->model_hidden) free_uncached(ctx->model_hidden);
    if (ctx->model_gate) free_uncached(ctx->model_gate);
    if (ctx->model_up) free_uncached(ctx->model_up);
    if (ctx->model_output) free_uncached(ctx->model_output);
}

bool t64_rdram_integrated_probe_run(bool expansion_pak)
{
    t64_hwtelemetry_logf(
        "META,schema=11,kind=rdram_tuning,ticks_per_second=%" PRIu32
        ",rdram_bytes=%d,expansion_pak=%u,compiler=%s\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(),
        (unsigned)expansion_pak, __VERSION__);

    const t64_tune_param_t *param =
        t64_rdram_tune_param(T64_TUNE_PARAM_RI_LATENCY);
    if (!param) {
        t64_hwtelemetry_logf("STATUS,rdram_tuning,failed\n");
        return false;
    }

    t64_rdram_tuning_snapshot_t boot;
    t64_rdram_capture_snapshot(&boot);
    uint32_t baseline = t64_rdram_field_value(param, boot.ri.latency);
    t64_tune_candidate_t candidates[16];
    uint32_t max_steps = T64_RDRAM_TUNING_MAX_STEPS;
    if (max_steps > 16u) max_steps = 16u;
    size_t count = t64_rdram_build_field_sweep(param, boot.ri.latency,
        T64_RDRAM_TUNING_DIRECTION, max_steps, candidates, 16u);

    t64_hwtelemetry_logf(
        "RDRAM_TUNING,boot_latency_reg=%08" PRIx32
        ",boot_latency_field=%" PRIu32 ",boot_rerror_raw=%08" PRIx32
        ",direction=%d,candidates=%lu,max_steps=%" PRIu32 "\n",
        boot.ri.latency, baseline, boot.ri.rerror,
        T64_RDRAM_TUNING_DIRECTION, (unsigned long)count, max_steps);

    if (!count) {
        t64_hwtelemetry_logf("STATUS,rdram_tuning,failed_no_candidates\n");
        return false;
    }

    rt_context_t ctx;
    if (!rt_alloc_context(&ctx)) {
        rt_free_context(&ctx);
        t64_hwtelemetry_logf("STATUS,rdram_tuning,failed_allocation\n");
        return false;
    }

    int dfs = dfs_init(DFS_DEFAULT_LOCATION);
    ctx.pi_asset_base = dfs == DFS_ESUCCESS ?
        dfs_rom_addr(RT_PI_ASSET) : 0u;
    int asset_size = dfs == DFS_ESUCCESS ? dfs_rom_size(RT_PI_ASSET) : 0;
    ctx.pi_asset_bytes = asset_size > 0 ? (uint32_t)asset_size : 0u;
    if (!ctx.pi_asset_base ||
        ctx.pi_asset_bytes < 0x60000u + RT_MODEL_WEIGHT_BYTES) {
        t64_hwtelemetry_logf(
            "RDRAM_TUNING,asset_failed,dfs=%d,base=%08" PRIx32
            ",bytes=%" PRIu32 "\n",
            dfs, ctx.pi_asset_base, ctx.pi_asset_bytes);
        rt_free_context(&ctx);
        t64_hwtelemetry_logf("STATUS,rdram_tuning,failed_asset\n");
        return false;
    }

    rt_fill_rsp_fixture(&ctx);

    if (!t64_rdram_ri_clear_errors()) {
        t64_hwtelemetry_logf(
            "RDRAM_TUNING,error_clear_failed,raw=%08" PRIx32 "\n",
            rt_error_raw());
        rt_free_context(&ctx);
        t64_hwtelemetry_logf("STATUS,rdram_tuning,failed_error_clear\n");
        return false;
    }

    rt_checkpoint(RT_CK_BASELINE, 0u, (uint32_t)count, baseline, baseline);
    bool baseline_ok = rt_measure_profile(&ctx, baseline, "baseline", true,
        0u, (uint32_t)count, baseline);
    uint32_t baseline_errors = t64_rdram_ri_error_status();
    baseline_ok &= baseline_errors == 0u;
    t64_hwtelemetry_logf(
        "RDRAM_TUNING_RESULT,index=0,kind=baseline,latency=%" PRIu32
        ",passed=%u,ri_errors=%" PRIu32 ",raw_errors=%08" PRIx32 "\n",
        baseline, baseline_ok ? 1u : 0u, baseline_errors, rt_error_raw());
    t64_hwtelemetry_logf("STATUS,rdram_tuning_baseline,%s\n",
        baseline_ok ? "passed" : "failed");
    t64_hwtelemetry_flush(false);
    if (!baseline_ok) {
        rt_free_context(&ctx);
        t64_hwtelemetry_logf("STATUS,rdram_tuning,failed\n");
        return false;
    }

    if (!rt_wait_for_arm()) {
        rt_free_context(&ctx);
        t64_hwtelemetry_logf("STATUS,rdram_tuning,failed_arm\n");
        return false;
    }

    bool all_ok = true;
    for (size_t i = 0; i < count; ++i) {
        uint32_t index = (uint32_t)i + 1u;
        uint32_t field = candidates[i].field_value;
        t64_hwtelemetry_show_status("Integrated RI_LATENCY candidate",
            index, (uint32_t)count);

        bool restored_before = t64_rdram_restore_register(param, boot.ri.latency);
        uint32_t before = rt_latency_raw();
        bool baseline_readback =
            t64_rdram_field_value(param, before) == baseline;
        if (!restored_before || !baseline_readback) {
            t64_hwtelemetry_logf(
                "RDRAM_TUNING_RESULT,index=%" PRIu32
                ",kind=candidate,latency=%" PRIu32
                ",passed=0,reason=baseline_restore_before,readback=%08" PRIx32 "\n",
                index, field, before);
            all_ok = false;
            break;
        }

        t64_hwtelemetry_logf(
            "RDRAM_TUNING_CANDIDATE,begin,index=%" PRIu32
            ",field=%" PRIu32 ",register=%08" PRIx32 "\n",
            index, field, candidates[i].register_value);
        t64_hwtelemetry_flush(false);
        rt_checkpoint(RT_CK_CANDIDATE_BEGIN, index, (uint32_t)count,
            baseline, field);

        if (!t64_rdram_ri_clear_errors()) {
            t64_hwtelemetry_logf(
                "RDRAM_TUNING_RESULT,index=%" PRIu32
                ",kind=candidate,latency=%" PRIu32
                ",passed=0,reason=error_clear,raw_errors=%08" PRIx32 "\n",
                index, field, rt_error_raw());
            all_ok = false;
            break;
        }

        bool applied = t64_rdram_apply_candidate(param, &candidates[i]);
        uint32_t applied_raw = rt_latency_raw();
        bool readback_ok =
            t64_rdram_field_value(param, applied_raw) == field;
        rt_checkpoint(RT_CK_APPLIED, index, (uint32_t)count,
            baseline, field);

        bool workload_ok = applied && readback_ok;
        if (workload_ok)
            workload_ok = rt_measure_profile(&ctx, field, "candidate",
                false, index, (uint32_t)count, baseline);

        uint32_t ri_errors = t64_rdram_ri_error_status();
        uint32_t ri_errors_raw = rt_error_raw();
        workload_ok &= ri_errors == 0u;

        rt_checkpoint(RT_CK_RESTORE, index, (uint32_t)count,
            baseline, field);
        bool restored = t64_rdram_restore_register(param, boot.ri.latency);
        uint32_t restored_raw = rt_latency_raw();
        bool restore_readback =
            t64_rdram_field_value(param, restored_raw) == baseline;
        bool passed = workload_ok && restored && restore_readback;

        t64_hwtelemetry_logf(
            "RDRAM_TUNING_RESULT,index=%" PRIu32
            ",kind=candidate,latency=%" PRIu32
            ",passed=%u,applied=%u,applied_reg=%08" PRIx32
            ",ri_errors=%" PRIu32 ",raw_errors=%08" PRIx32
            ",restored=%u,restored_reg=%08" PRIx32 "\n",
            index, field, passed ? 1u : 0u, applied ? 1u : 0u,
            applied_raw, ri_errors, ri_errors_raw,
            (restored && restore_readback) ? 1u : 0u, restored_raw);
        t64_hwtelemetry_logf("STATUS,rdram_tuning_candidate_%" PRIu32 ",%s\n",
            index, passed ? "passed" : "failed");
        t64_hwtelemetry_flush(false);

        if (!passed) {
            all_ok = false;
            break;
        }
    }

    bool final_restored = t64_rdram_restore_register(param, boot.ri.latency);
    uint32_t final_raw = rt_latency_raw();
    bool final_readback =
        t64_rdram_field_value(param, final_raw) == baseline;
    rt_checkpoint(RT_CK_DONE, (uint32_t)count, (uint32_t)count,
        baseline, baseline);
    t64_hwtelemetry_logf(
        "RDRAM_TUNING_FINAL,baseline=%" PRIu32 ",final_reg=%08" PRIx32
        ",restored=%u,ri_errors=%" PRIu32 ",status=%s\n",
        baseline, final_raw,
        (final_restored && final_readback) ? 1u : 0u,
        t64_rdram_ri_error_status(),
        (all_ok && final_restored && final_readback) ? "passed" : "failed");

    bool ok = all_ok && final_restored && final_readback;
    t64_hwtelemetry_logf("STATUS,rdram_tuning,%s\n",
        ok ? "passed" : "failed");
    rt_free_context(&ctx);
    return ok;
}
