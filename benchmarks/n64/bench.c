#include <libdragon.h>
#include <math.h>
#include <malloc.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>

#ifndef T64_MODEL_HARDWARE_TELEMETRY
#define T64_MODEL_HARDWARE_TELEMETRY 0
#endif
#ifndef T64_MODEL_RESOURCE_OVERLAP
#define T64_MODEL_RESOURCE_OVERLAP 0
#endif
#ifndef T64_MODEL_COST_PRIMITIVES
#define T64_MODEL_COST_PRIMITIVES 0
#endif
#ifndef T64_COST_PRIMITIVE_SCOPE
#define T64_COST_PRIMITIVE_SCOPE 0
#endif
#ifndef T64_U05_RSP_DIAGNOSTICS
#define T64_U05_RSP_DIAGNOSTICS 0
#endif
#define T64_COST_SCOPE_ALL 0
#define T64_COST_SCOPE_PI_SMALL 1
#define T64_COST_SCOPE_PI_LARGE 2
#define T64_COST_SCOPE_SP_IN 3
#define T64_COST_SCOPE_SP_OUT 4
#define T64_COST_SCOPE_CPU_RSP 5
#define T64_COST_SCOPE_RSP_COMPUTE 6
#ifndef T64_COST_KERNEL_ID
#define T64_COST_KERNEL_ID "t64:kernel:v1:000000000000000000000000"
#endif
#ifndef T64_SC64_DEV_RELAUNCH
#define T64_SC64_DEV_RELAUNCH 0
#endif
#ifndef T64_CRASH_RECOVERY_SELFTEST
#define T64_CRASH_RECOVERY_SELFTEST 0
#endif

#include "rsp/vec.h"
#include "rsp/gemv.h"
#include "rsp/gemv_i4.h"
#include "rsp/gemv_i4v_probe.h"
#include "rsp/mamba_scan.h"
#include "model_trace.h"
#include "model_residency.h"
#include "model_decoder.h"
#include "smol_stream_probe.h"
#include "smol_layer_probe.h"
#include "smol_block_probe.h"
#include "smol_decoder.h"
#include "falcon_decoder.h"
#include "codesign_probe.h"
#include "layer_archetype_probe.h"
#include "grouped_stream_probe.h"
#include "rdram_integrated_probe.h"
#include "pi_calibration.h"
#include "u23_q1_probe.h"
#include "ternary_rsp_probe.h"
#include "sd_engram_probe.h"
#include "sd_streaming_probe.h"
#include "engram_microbench.h"
#include "t64_q1_decoder.h"
#if T64_SC64_DEV_RELAUNCH
#include "sc64aux.h"
#endif
#include "crash_recovery.h"
#include "common/t64_status.h"
#include "common/t64_pwd0.h"
#if T64_MODEL_HARDWARE_TELEMETRY
#include "hardware_telemetry.h"
#undef debugf
#define debugf t64_hwtelemetry_logf
#else
#define t64_hwtelemetry_logf(...) ((void)0)
#endif

#ifndef T64_MODEL_LIFECYCLE
#define T64_MODEL_LIFECYCLE 0
#endif
#ifndef T64_MODEL_TRACE_ONLY
#define T64_MODEL_TRACE_ONLY 0
#endif
#ifndef T64_MODEL_INTERACTIVE_UI
#define T64_MODEL_INTERACTIVE_UI 0
#endif
#ifndef T64_MODEL_SMOL_STREAM_PROBE
#define T64_MODEL_SMOL_STREAM_PROBE 0
#endif
#ifndef T64_MODEL_SMOL_LAYER_PROBE
#define T64_MODEL_SMOL_LAYER_PROBE 0
#endif
#ifndef T64_MODEL_SMOL_BLOCK_PROBE
#define T64_MODEL_SMOL_BLOCK_PROBE 0
#endif
#ifndef T64_MODEL_FALCON_DECODER
#define T64_MODEL_FALCON_DECODER 0
#endif
#ifndef T64_MODEL_CODESIGN_PROBES
#define T64_MODEL_CODESIGN_PROBES 0
#endif
#ifndef T64_MODEL_LAYER_ARCHETYPES
#define T64_MODEL_LAYER_ARCHETYPES 0
#endif
#ifndef T64_MODEL_GROUPED_STREAM_PROBE
#define T64_MODEL_GROUPED_STREAM_PROBE 0
#endif
#ifndef T64_GROUPED_PI_SP
#define T64_GROUPED_PI_SP 0
#endif
#ifndef T64_GROUPED_RSP_COMPUTE
#define T64_GROUPED_RSP_COMPUTE 0
#endif
#ifndef T64_GROUPED_I4_PI
#define T64_GROUPED_I4_PI 0
#endif
#ifndef T64_MODEL_RDRAM_TUNING
#define T64_MODEL_RDRAM_TUNING 0
#endif
#ifndef T64_MODEL_U23_Q1_PROBE
#define T64_MODEL_U23_Q1_PROBE 0
#endif
#ifndef T64_MODEL_SD_ENGRAM_PROBE
#define T64_MODEL_SD_ENGRAM_PROBE 0
#endif
#ifndef T64_MODEL_SD_STREAMING_PROBE
#define T64_MODEL_SD_STREAMING_PROBE 0
#endif
#ifndef T64_MODEL_ENGRAM_MICROBENCH
#define T64_MODEL_ENGRAM_MICROBENCH 0
#endif
#ifndef T64_MODEL_TERNARY_RSP_PROBE
#define T64_MODEL_TERNARY_RSP_PROBE 0
#endif
#ifndef T64_MODEL_PI_CALIBRATION
#define T64_MODEL_PI_CALIBRATION 0
#endif
#ifndef T64_MODEL_PI_RESEARCH
#define T64_MODEL_PI_RESEARCH 0
#endif
#ifndef T64_MODEL_COUNT_CALIBRATION
#define T64_MODEL_COUNT_CALIBRATION 0
#endif
#ifndef T64_CALIBRATION_AUTORUN_DELAY_MS
#define T64_CALIBRATION_AUTORUN_DELAY_MS 0
#endif
#ifndef T64_PI_CALIBRATION_QUIET
#define T64_PI_CALIBRATION_QUIET 1
#endif
#ifndef T64_PI_CALIBRATION_STRESS
#define T64_PI_CALIBRATION_STRESS 0
#endif
#ifndef T64_BENCH_PI_LAT
#define T64_BENCH_PI_LAT -1
#endif
#ifndef T64_BENCH_PI_PWD
#define T64_BENCH_PI_PWD -1
#endif
#ifndef T64_BENCH_PI_PGS
#define T64_BENCH_PI_PGS -1
#endif
#ifndef T64_BENCH_PI_RLS
#define T64_BENCH_PI_RLS -1
#endif
#ifndef T64_MODEL_SMOL_DECODER
#define T64_MODEL_SMOL_DECODER 0
#endif
#include "swiglu.h"

#define MAX_DOT_ELEMENTS 65536u
#define DOT_TARGET_ELEMENTS 65536u
#define DOT_SAMPLES 5u
#define PI_SAMPLES 5u
#define RSP_SAMPLES 5u
#define CPU_RSP_OVERLAP_SAMPLES 3u
#define PI_ASSET_BYTES (1u << 20)
#define RSP_SLOTS 16u
#define RSP_VECTORS (RSP_SLOTS * 2u)
#define RSP_TRANSFORM_REPEATS 64u
#define RSP_MATRIX_SLOT 30u
#define GEMV_SAMPLES 5u
#define RDRAM_CONTENTION_MAX_BYTES (128u * 1024u)
#define RDRAM_CONTENTION_LEVELS 3u
#define RDRAM_CONTENTION_SAMPLES 5u

typedef struct {
    uint32_t working_set_bytes;
    uint32_t rsp_repeats;
} rdram_contention_level_t;

static const rdram_contention_level_t rdram_contention_levels[RDRAM_CONTENTION_LEVELS] = {
    {4u * 1024u, 8u},
    {32u * 1024u, 32u},
    {128u * 1024u, 64u},
};

#define PI_SP_CONTENTION_LEVELS 2u
#define PI_SP_CONTENTION_SAMPLES 5u
#define PI_SP_CONTENTION_MAX_BYTES (16u * 1024u)

typedef struct {
    uint32_t pi_bytes;
    uint32_t rsp_repeats;
} pi_sp_contention_level_t;

static const pi_sp_contention_level_t pi_sp_contention_levels[PI_SP_CONTENTION_LEVELS] = {
    {4u * 1024u, 8u},
    {16u * 1024u, 32u},
};

#define CPU_PI_CONTENTION_LEVELS 9u
#define CPU_PI_CONTENTION_SAMPLES 3u
#define CPU_PI_CONTENTION_MAX_BYTES (256u * 1024u)

typedef enum {
    CPU_PI_WORKLOAD_ALU = 0,
    CPU_PI_WORKLOAD_CACHED_LOAD = 1,
    CPU_PI_WORKLOAD_UNCACHED_STREAM = 2,
} cpu_pi_workload_t;

typedef struct {
    uint32_t pi_bytes;
    cpu_pi_workload_t workload;
    const char *workload_name;
    const char *feature_kind;
    uint32_t feature_value;
    uint32_t param;
} cpu_pi_contention_level_t;

static const cpu_pi_contention_level_t cpu_pi_contention_levels[CPU_PI_CONTENTION_LEVELS] = {
    /* 16 KiB PI DMA transfers (~1.36 ms / ~64,000 ticks) */
    {16u * 1024u, CPU_PI_WORKLOAD_ALU, "alu", "iterations", 5000u, 5000u},
    {16u * 1024u, CPU_PI_WORKLOAD_CACHED_LOAD, "cached_load", "bytes_read", 1024u * 4u * 30u, 30u},
    {16u * 1024u, CPU_PI_WORKLOAD_UNCACHED_STREAM, "uncached_stream", "bytes_rw", 2048u * 4u * 2u, 2048u},

    /* 64 KiB PI DMA transfers (~5.46 ms / ~256,000 ticks) */
    {64u * 1024u, CPU_PI_WORKLOAD_ALU, "alu", "iterations", 20000u, 20000u},
    {64u * 1024u, CPU_PI_WORKLOAD_CACHED_LOAD, "cached_load", "bytes_read", 1024u * 4u * 120u, 120u},
    {64u * 1024u, CPU_PI_WORKLOAD_UNCACHED_STREAM, "uncached_stream", "bytes_rw", 8192u * 4u * 2u, 8192u},

    /* 256 KiB PI DMA transfers (~21.8 ms / ~1,024,000 ticks) */
    {256u * 1024u, CPU_PI_WORKLOAD_ALU, "alu", "iterations", 80000u, 80000u},
    {256u * 1024u, CPU_PI_WORKLOAD_CACHED_LOAD, "cached_load", "bytes_read", 1024u * 4u * 480u, 480u},
    {256u * 1024u, CPU_PI_WORKLOAD_UNCACHED_STREAM, "uncached_stream", "bytes_rw", 32768u * 4u * 2u, 32768u},
};

static void t64_terminal_idle_loop(void)
{
    for (;;) {
#if T64_SC64_DEV_RELAUNCH
        sc64aux_poll();
#endif
        wait_ms(10);
    }
}

#if T64_MODEL_HARDWARE_TELEMETRY
#define T64_BENCH_PI_STATUS (*(volatile uint32_t *)UINT32_C(0xA4600010))
#define T64_BENCH_PI_DRAM_REG (*(volatile uint32_t *)UINT32_C(0xA4600000))
#define T64_BENCH_PI_CART_REG (*(volatile uint32_t *)UINT32_C(0xA4600004))
#define T64_BENCH_PI_WR_LEN_REG (*(volatile uint32_t *)UINT32_C(0xA460000C))
#define T64_BENCH_PI_LAT_REG (*(volatile uint32_t *)UINT32_C(0xA4600014))
#define T64_BENCH_PI_PWD_REG (*(volatile uint32_t *)UINT32_C(0xA4600018))
#define T64_BENCH_PI_PGS_REG (*(volatile uint32_t *)UINT32_C(0xA460001C))
#define T64_BENCH_PI_RLS_REG (*(volatile uint32_t *)UINT32_C(0xA4600020))
#define T64_BENCH_RI_MODE_REG (*(volatile uint32_t *)UINT32_C(0xA4700000))
#define T64_BENCH_RI_CONFIG_REG (*(volatile uint32_t *)UINT32_C(0xA4700004))
#define T64_BENCH_RI_SELECT_REG (*(volatile uint32_t *)UINT32_C(0xA470000C))
#define T64_BENCH_RI_REFRESH_REG (*(volatile uint32_t *)UINT32_C(0xA4700010))
#define T64_BENCH_RI_LATENCY_REG (*(volatile uint32_t *)UINT32_C(0xA4700014))

static bool t64_apply_bench_pi_profile(void)
{
    const bool requested =
        T64_BENCH_PI_LAT >= 0 || T64_BENCH_PI_PWD >= 0 ||
        T64_BENCH_PI_PGS >= 0 || T64_BENCH_PI_RLS >= 0;
    if (!requested)
        return true;

    uint32_t start = TICKS_READ();
    while (T64_BENCH_PI_STATUS & 3u) {
        if ((uint32_t)(TICKS_READ() - start) >
                (uint32_t)(TICKS_PER_SECOND / 2u)) {
            t64_hwtelemetry_logf(
                "T64BENCH,PI_PROFILE,apply=failed,reason=pi_busy,"
                "requested_lat=%d,requested_pwd=%d,requested_pgs=%d,"
                "requested_rls=%d\n",
                T64_BENCH_PI_LAT, T64_BENCH_PI_PWD,
                T64_BENCH_PI_PGS, T64_BENCH_PI_RLS);
            return false;
        }
    }

    if (T64_BENCH_PI_PWD == 0 && !t64_pwd0_arm()) {
        t64_hwtelemetry_logf("T64BENCH,PI_PROFILE,apply=failed,reason=pwd0_arm\n");
        return false;
    }
    if (T64_BENCH_PI_LAT >= 0)
        T64_BENCH_PI_LAT_REG = (uint32_t)T64_BENCH_PI_LAT;
    if (T64_BENCH_PI_PWD >= 0)
        T64_BENCH_PI_PWD_REG = (uint32_t)T64_BENCH_PI_PWD;
    if (T64_BENCH_PI_PGS >= 0)
        T64_BENCH_PI_PGS_REG = (uint32_t)T64_BENCH_PI_PGS;
    if (T64_BENCH_PI_RLS >= 0)
        T64_BENCH_PI_RLS_REG = (uint32_t)T64_BENCH_PI_RLS;

    uint32_t lat = T64_BENCH_PI_LAT_REG & 0xFFu;
    uint32_t pwd = T64_BENCH_PI_PWD_REG & 0xFFu;
    uint32_t pgs = T64_BENCH_PI_PGS_REG & 0x0Fu;
    uint32_t rls = T64_BENCH_PI_RLS_REG & 0x03u;
    bool ok =
        (T64_BENCH_PI_LAT < 0 || lat == (uint32_t)T64_BENCH_PI_LAT) &&
        (T64_BENCH_PI_PWD < 0 || pwd == (uint32_t)T64_BENCH_PI_PWD) &&
        (T64_BENCH_PI_PGS < 0 || pgs == (uint32_t)T64_BENCH_PI_PGS) &&
        (T64_BENCH_PI_RLS < 0 || rls == (uint32_t)T64_BENCH_PI_RLS);
    if (!ok && T64_BENCH_PI_PWD == 0)
        t64_pwd0_restore();

    t64_hwtelemetry_logf(
        "T64BENCH,PI_PROFILE,apply=%s,requested_lat=%d,requested_pwd=%d,"
        "requested_pgs=%d,requested_rls=%d,actual_lat=%" PRIu32
        ",actual_pwd=%" PRIu32 ",actual_pgs=%" PRIu32
        ",actual_rls=%" PRIu32 "\n",
        ok ? "passed" : "failed",
        T64_BENCH_PI_LAT, T64_BENCH_PI_PWD,
        T64_BENCH_PI_PGS, T64_BENCH_PI_RLS,
        lat, pwd, pgs, rls);
    return ok;
}

static uint32_t t64_read_cp0_prid(void)
{
    uint32_t value;
    __asm__ volatile("mfc0 %0,$15" : "=r"(value));
    return value;
}

static uint32_t t64_read_cp1_fcr0(void)
{
    uint32_t value;
    __asm__ volatile("cfc1 %0,$0" : "=r"(value));
    return value;
}

static void t64_log_bench_runtime_profile(void)
{
    uint32_t lat = T64_BENCH_PI_LAT_REG & 0xFFu;
    uint32_t pwd = T64_BENCH_PI_PWD_REG & 0xFFu;
    uint32_t pgs = T64_BENCH_PI_PGS_REG & 0x0Fu;
    uint32_t rls = T64_BENCH_PI_RLS_REG & 0x03u;
    uint32_t ri_mode = T64_BENCH_RI_MODE_REG;
    uint32_t ri_config = T64_BENCH_RI_CONFIG_REG;
    uint32_t ri_select = T64_BENCH_RI_SELECT_REG;
    uint32_t ri_refresh = T64_BENCH_RI_REFRESH_REG;
    uint32_t ri_latency = T64_BENCH_RI_LATENCY_REG;
    uint32_t cp0_prid = t64_read_cp0_prid();
    uint32_t cp1_fcr0 = t64_read_cp1_fcr0();
    t64_hwtelemetry_logf(
        "META,hardware_profile_capture=runtime_registers_v2,"
        "dom1_lat=%" PRIu32 ",dom1_pwd=%" PRIu32
        ",dom1_pgs=%" PRIu32 ",dom1_rls=%" PRIu32
        ",ri_mode=0x%08" PRIx32 ",ri_config=0x%08" PRIx32
        ",ri_select=0x%08" PRIx32 ",ri_refresh=0x%08" PRIx32
        ",ri_latency=0x%08" PRIx32
        ",cp0_prid=0x%08" PRIx32 ",cp1_fcr0=0x%08" PRIx32
        ",count_clock_domain=cp0_count"
        ",count_rate_source=nominal_unverified"
        ",count_nominal_ticks_per_second=%" PRIu32
        ",count_calibration_id=none\n",
        lat, pwd, pgs, rls, ri_mode, ri_config, ri_select, ri_refresh,
        ri_latency, cp0_prid, cp1_fcr0, (uint32_t)TICKS_PER_SECOND);
}
#endif

static int8_t dot_weights[MAX_DOT_ELEMENTS] __attribute__((aligned(16)));
static int8_t dot_activations[MAX_DOT_ELEMENTS] __attribute__((aligned(16)));
static vec_slot_t *input_slots;
static vec_slot_t *output_slots;
static vec_mtx_t *matrix_slots;
static float initial_vectors[RSP_VECTORS * 4];
static float output_vectors[RSP_VECTORS * 4];
static volatile int32_t dot_sink;
static volatile float float_sink;

static const uint32_t dot_sizes[] = {256, 1024, 4096, 16384, 65536};
static const uint32_t rsp_dma_slots[] = {1, 2, 4, 8, 16};
static const uint32_t pi_sizes[] = {4096, 16384, 65536, 163840, 262144, 1048576};

typedef struct {
    const char *role;
    uint32_t k;
    uint32_t rows;
} gemv_shape_t;

static const gemv_shape_t gemv_shapes[] = {
    {"projection_64", 64, 64},
    {"qkv_128", 128, 384},
    {"ffn_expand_128", 128, 512},
    {"ffn_contract_128", 512, 128},
    {"projection_256", 256, 256},
    {"lm_head_8k_256", 256, 8192},
};

static const float matrix_values[16] = {
    0.50f, 0.25f, 0.125f, 0.125f,
    0.125f, 0.50f, 0.25f, 0.125f,
    0.125f, 0.125f, 0.50f, 0.25f,
    0.25f, 0.125f, 0.125f, 0.50f,
};

static __attribute__((noinline)) int32_t dot_i8(const int8_t *weights, const int8_t *activations, uint32_t n)
{
    int32_t acc = 0;
    for (uint32_t i = 0; i < n; ++i)
        acc += (int16_t)weights[i] * (int16_t)activations[i];
    return acc;
}

static __attribute__((noinline)) void gemv_i8_scalar(const int8_t *weights,
    const int8_t *activation, int32_t *output, uint32_t rows, uint32_t k)
{
    for (uint32_t row = 0; row < rows; ++row) {
        int32_t acc = 0;
        const int8_t *weight_row = weights + row * k;
        for (uint32_t col = 0; col < k; ++col)
            acc += (int16_t)weight_row[col] * (int16_t)activation[col];
        output[row] = acc;
    }
}

static __attribute__((noinline)) void gemv_i16_scalar(const int16_t *weights,
    const int16_t *activation, int32_t *output, uint32_t rows, uint32_t k)
{
    for (uint32_t row = 0; row < rows; ++row) {
        int32_t acc = 0;
        const int16_t *weight_row = weights + row * k;
        for (uint32_t col = 0; col < k; ++col)
            acc += (int32_t)weight_row[col] * (int32_t)activation[col];
        output[row] = acc;
    }
}

static __attribute__((noinline)) void gemv_i16_unrolled4(const int16_t *weights,
    const int16_t *activation, int32_t *output, uint32_t rows, uint32_t k)
{
    for (uint32_t row = 0; row < rows; ++row) {
        const int16_t *weight_row = weights + row * k;
        int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        uint32_t col = 0;
        for (; col + 3 < k; col += 4) {
            acc0 += (int32_t)weight_row[col + 0] * activation[col + 0];
            acc1 += (int32_t)weight_row[col + 1] * activation[col + 1];
            acc2 += (int32_t)weight_row[col + 2] * activation[col + 2];
            acc3 += (int32_t)weight_row[col + 3] * activation[col + 3];
        }
        for (; col < k; ++col)
            acc0 += (int32_t)weight_row[col] * activation[col];
        output[row] = (acc0 + acc1) + (acc2 + acc3);
    }
}

static void gemv_i64_reference(const int8_t *weights, const int8_t *activation,
    int32_t *output, uint32_t rows, uint32_t k)
{
    for (uint32_t row = 0; row < rows; ++row) {
        int64_t acc = 0;
        for (uint32_t col = 0; col < k; ++col)
            acc += (int64_t)weights[(size_t)row * k + col] * activation[col];
        output[row] = (int32_t)acc;
    }
}

static uint32_t gemv_checksum(const int32_t *values, uint32_t count)
{
    uint32_t hash = 2166136261u;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t value = (uint32_t)values[i];
        for (uint32_t byte = 0; byte < 4; ++byte) {
            hash = (hash ^ (uint8_t)(value >> (byte * 8))) * 16777619u;
        }
    }
    return hash;
}

static uint32_t gemv_mismatch_count(const int32_t *expected, const int32_t *actual,
    uint32_t count, uint32_t *max_abs_error)
{
    uint32_t mismatches = 0;
    uint32_t max_error = 0;
    for (uint32_t i = 0; i < count; ++i) {
        int64_t delta = (int64_t)expected[i] - actual[i];
        if (delta < 0)
            delta = -delta;
        if (delta != 0)
            ++mismatches;
        if ((uint64_t)delta > max_error)
            max_error = (uint32_t)delta;
    }
    *max_abs_error = max_error;
    return mismatches;
}

static int8_t gemv_pattern_value(uint32_t index, uint32_t sample, uint32_t salt)
{
    uint32_t value = (index * 73u + sample * 29u + salt * 101u) & 0xFFu;
    return (int8_t)((int32_t)value - 128);
}

static void gemv_i4_pack(uint8_t *packed, uint32_t rows, uint32_t k,
    uint32_t sample)
{
    size_t count = (size_t)rows * k;
    memset(packed, 0, count / 2);
    for (size_t i = 0; i < count; ++i) {
        int32_t value;
        if (sample >= 3) {
            value = -8;
        } else {
            uint32_t nibble = (uint32_t)(i * 7u + sample * 3u + 11u) & 0xFu;
            value = nibble < 8 ? (int32_t)nibble : (int32_t)nibble - 16;
        }
        uint8_t nibble = (uint8_t)value & 0xFu;
        if (i & 1u)
            packed[i >> 1] |= (uint8_t)(nibble << 4);
        else
            packed[i >> 1] = nibble;
    }
}

static int8_t gemv_i4_unpack_cpu(const uint8_t *packed, size_t index)
{
    uint8_t byte = packed[index >> 1];
    uint8_t nibble = (index & 1u) ? byte >> 4 : byte & 0xFu;
    return nibble < 8 ? (int8_t)nibble : (int8_t)(nibble - 16);
}

static __attribute__((noinline)) void gemv_i4_cpu(const uint8_t *weights_packed,
    const int8_t *activation, int32_t *output, uint32_t rows, uint32_t k)
{
    for (uint32_t row = 0; row < rows; ++row) {
        int32_t acc = 0;
        size_t row_offset = (size_t)row * k;
        for (uint32_t col = 0; col < k; ++col)
            acc += (int16_t)gemv_i4_unpack_cpu(weights_packed, row_offset + col) *
                (int16_t)activation[col];
        output[row] = acc;
    }
}

static void gemv_i4_i64_reference(const uint8_t *weights_packed,
    const int8_t *activation, int32_t *output, uint32_t rows, uint32_t k)
{
    for (uint32_t row = 0; row < rows; ++row) {
        int64_t acc = 0;
        size_t row_offset = (size_t)row * k;
        for (uint32_t col = 0; col < k; ++col) {
            uint8_t byte = weights_packed[(row_offset + col) >> 1];
            uint8_t nibble = ((row_offset + col) & 1u) ? byte >> 4 : byte & 0xFu;
            int32_t weight = (nibble & 8u) ? (int32_t)nibble - 16 : nibble;
            acc += (int64_t)weight * activation[col];
        }
        output[row] = (int32_t)acc;
    }
}

static int32_t gemv_round_ties_even_f32(float value, uint32_t *tie_count)
{
    int32_t sign = value < 0.0f ? -1 : 1;
    float magnitude = fabsf(value);
    float lower_f = floorf(magnitude);
    int32_t lower = (int32_t)lower_f;
    float fraction = magnitude - lower_f;
    bool round_up = fraction > 0.5f ||
        (fraction == 0.5f && (lower & 1));
    if (fraction == 0.5f && tie_count)
        ++*tie_count;
    return sign * (lower + (round_up ? 1 : 0));
}

static int8_t gemv_quantize_symmetric_f32(float value, float scale,
    int32_t limit, uint32_t *tie_count)
{
    int32_t quantized = gemv_round_ties_even_f32(value / scale, tie_count);
    if (quantized > limit)
        quantized = limit;
    else if (quantized < -limit)
        quantized = -limit;
    return (int8_t)quantized;
}

static float gemv_scaled_source_weight(uint32_t row, uint32_t col,
    uint32_t k)
{
    if (row % 113u == 0)
        return 0.0f;

    int32_t max_quarters = row % 3u == 0 ? 7 : row % 3u == 1 ? 14 : 28;
    int32_t pattern_span = max_quarters * 2 + 1;
    int32_t quarter_units = (int32_t)((row * 37u + col * 19u + 17u) %
        (uint32_t)pattern_span) - max_quarters;
    if (col == row % k)
        quarter_units = (row & 1u) ? -max_quarters : max_quarters;
    return (float)quarter_units * 0.25f;
}

static void gemv_scaled_prepare_activation(const float *source,
    int8_t *quantized, int16_t *quantized_i16, uint32_t k,
    float activation_scale, uint32_t *tie_count)
{
    data_cache_hit_invalidate(CachedAddr(quantized), k * sizeof(*quantized));
    if (quantized_i16)
        data_cache_hit_invalidate(CachedAddr(quantized_i16),
            k * sizeof(*quantized_i16));
    for (uint32_t i = 0; i < k; ++i) {
        int8_t value = gemv_quantize_symmetric_f32(source[i],
            activation_scale, 127, tie_count);
        quantized[i] = value;
        if (quantized_i16)
            quantized_i16[i] = value;
    }
}

static void gemv_scaled_epilogue_f32(const int32_t *dot,
    const float *weight_scale, float activation_scale, const float *bias,
    float *output, uint32_t rows)
{
    for (uint32_t row = 0; row < rows; ++row) {
        float scaled_dot = (float)dot[row] * weight_scale[row];
        float scaled_activation = scaled_dot * activation_scale;
        output[row] = scaled_activation + bias[row];
    }
}

static uint32_t gemv_scaled_output_checksum(const float *output,
    uint32_t rows)
{
    uint32_t hash = 2166136261u;
    for (uint32_t row = 0; row < rows; ++row) {
        union { float f; uint32_t u; } bits = { .f = output[row] };
        hash = (hash ^ (uint8_t)bits.u) * 16777619u;
        hash = (hash ^ (uint8_t)(bits.u >> 8)) * 16777619u;
        hash = (hash ^ (uint8_t)(bits.u >> 16)) * 16777619u;
        hash = (hash ^ (uint8_t)(bits.u >> 24)) * 16777619u;
    }
    return hash;
}

static uint64_t gemv_abs_error_micro(double error)
{
    double scaled = fabs(error) * 1000000.0;
    return scaled >= (double)UINT64_MAX ? UINT64_MAX : (uint64_t)(scaled + 0.5);
}

static void gemv_scaled_error_metrics(const float *source_weights,
    const float *source_activation, const int32_t *dot,
    const float *weight_scale, float activation_scale, const float *bias,
    const float *output, uint32_t rows, uint32_t k,
    uint64_t *max_fp32_error_micro, uint64_t *max_quant_error_micro)
{
    uint64_t max_fp32_error = 0;
    uint64_t max_quant_error = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        double original = bias[row];
        for (uint32_t col = 0; col < k; ++col)
            original += (double)source_weights[(size_t)row * k + col] *
                (double)source_activation[col];
        double quantized = (double)dot[row] * (double)weight_scale[row] *
            (double)activation_scale + (double)bias[row];
        uint64_t fp32_error = gemv_abs_error_micro((double)output[row] - quantized);
        uint64_t quant_error = gemv_abs_error_micro(quantized - original);
        if (fp32_error > max_fp32_error)
            max_fp32_error = fp32_error;
        if (quant_error > max_quant_error)
            max_quant_error = quant_error;
    }
    *max_fp32_error_micro = max_fp32_error;
    *max_quant_error_micro = max_quant_error;
}

typedef struct {
    float *weights_f32;
    float *activation_f32;
    float *scale_i4;
    float *scale_i8;
    float *bias;
    float *output_i4_cpu_f32;
    float *output_i4_rsp_f32;
    float *output_i8_rsp_f32;
    uint8_t *weights_i4;
    int8_t *weights_i8;
    int16_t *weights_i8_i16;
    int8_t *activation_i8;
    int16_t *activation_i16;
    int32_t *dot_i4_cpu;
    int32_t *dot_i4_rsp;
    int32_t *dot_i8_rsp;
    int32_t *expected_i4;
    int32_t *expected_i8;
} scaled_gemv_buffers_t;

static void scaled_gemv_buffers_free(scaled_gemv_buffers_t *buffers)
{
    if (buffers->weights_f32) free(buffers->weights_f32);
    if (buffers->activation_f32) free(buffers->activation_f32);
    if (buffers->scale_i4) free(buffers->scale_i4);
    if (buffers->scale_i8) free(buffers->scale_i8);
    if (buffers->bias) free(buffers->bias);
    if (buffers->output_i4_cpu_f32) free(buffers->output_i4_cpu_f32);
    if (buffers->output_i4_rsp_f32) free(buffers->output_i4_rsp_f32);
    if (buffers->output_i8_rsp_f32) free(buffers->output_i8_rsp_f32);
    if (buffers->weights_i4) free_uncached(buffers->weights_i4);
    if (buffers->weights_i8) free_uncached(buffers->weights_i8);
    if (buffers->weights_i8_i16) free_uncached(buffers->weights_i8_i16);
    if (buffers->activation_i8) free_uncached(buffers->activation_i8);
    if (buffers->activation_i16) free_uncached(buffers->activation_i16);
    if (buffers->dot_i4_cpu) free_uncached(buffers->dot_i4_cpu);
    if (buffers->dot_i4_rsp) free_uncached(buffers->dot_i4_rsp);
    if (buffers->dot_i8_rsp) free_uncached(buffers->dot_i8_rsp);
    if (buffers->expected_i4) free_uncached(buffers->expected_i4);
    if (buffers->expected_i8) free_uncached(buffers->expected_i8);
}

static void benchmark_tiled_gemv(bool memory_expanded)
{
    debugf("T64BENCH,GEMV_INT8_SEMANTICS,weights_and_activations_signed_int8_values,"
        "rsp_and_i16_paths_widened_to_int16,accumulator=int32_no_saturation,"
        "cpu_paths=uncached_and_cached_alias,cache_aliases_invalidated_at_ownership_boundaries,"
        "rsp_dma_buffers=uncached\n");

    for (uint32_t shape_index = 0;
         shape_index < sizeof(gemv_shapes) / sizeof(gemv_shapes[0]);
         ++shape_index) {
        const gemv_shape_t *shape = &gemv_shapes[shape_index];
        if (!memory_expanded && shape->rows > 4096) {
            debugf("T64BENCH,GEMV_SKIP,%s,requires_expansion_pak\n", shape->role);
            continue;
        }
        uint32_t count = shape->rows * shape->k;
        size_t bytes_i8 = (size_t)count * sizeof(int8_t);
        size_t bytes_i16 = (size_t)count * sizeof(int16_t);
        int8_t *weights_i8 = malloc_uncached(bytes_i8);
        int16_t *weights_i16 = malloc_uncached(bytes_i16);
        int8_t *activation_i8 = malloc_uncached(shape->k * sizeof(int8_t));
        int16_t *activation_i16 = malloc_uncached(shape->k * sizeof(int16_t));
        int32_t *output_i8 = malloc_uncached(shape->rows * sizeof(int32_t));
        int32_t *output_i16 = malloc_uncached(shape->rows * sizeof(int32_t));
        int32_t *output_unrolled = malloc_uncached(shape->rows * sizeof(int32_t));
        int32_t *output_rsp = malloc_uncached(shape->rows * sizeof(int32_t));
        int32_t *output_expected = malloc_uncached(shape->rows * sizeof(int32_t));
        int32_t *output_i8_cached = malloc(shape->rows * sizeof(int32_t));
        int32_t *output_i16_cached = malloc(shape->rows * sizeof(int32_t));
        int32_t *output_unrolled_cached = malloc(shape->rows * sizeof(int32_t));

        if (!weights_i8 || !weights_i16 || !activation_i8 || !activation_i16 ||
            !output_i8 || !output_i16 || !output_unrolled || !output_rsp ||
            !output_expected || !output_i8_cached || !output_i16_cached ||
            !output_unrolled_cached) {
            debugf("T64BENCH,GEMV_SKIP,%s,allocation_failed\n", shape->role);
            if (weights_i8) free_uncached(weights_i8);
            if (weights_i16) free_uncached(weights_i16);
            if (activation_i8) free_uncached(activation_i8);
            if (activation_i16) free_uncached(activation_i16);
            if (output_i8) free_uncached(output_i8);
            if (output_i16) free_uncached(output_i16);
            if (output_unrolled) free_uncached(output_unrolled);
            if (output_rsp) free_uncached(output_rsp);
            if (output_expected) free_uncached(output_expected);
            if (output_i8_cached) free(output_i8_cached);
            if (output_i16_cached) free(output_i16_cached);
            if (output_unrolled_cached) free(output_unrolled_cached);
            continue;
        }

        for (uint32_t i = 0; i < count; ++i)
            weights_i8[i] = gemv_pattern_value(i, 0, 7);

        uint32_t start = TICKS_READ();
        for (uint32_t i = 0; i < count; ++i)
            weights_i16[i] = (int16_t)weights_i8[i];
        uint32_t widen_weight_ticks = TICKS_READ() - start;
        debugf("T64BENCH,GEMV_WEIGHT_WIDEN,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
            shape->role, shape->rows, shape->k, widen_weight_ticks);
        data_cache_hit_invalidate(CachedAddr(weights_i8), bytes_i8);
        data_cache_hit_invalidate(CachedAddr(weights_i16), bytes_i16);

        memset(activation_i8, 0, shape->k * sizeof(int8_t));
        memset(activation_i16, 0, shape->k * sizeof(int16_t));
        memset(output_rsp, 0, shape->rows * sizeof(int32_t));

        debugf("T64BENCH,GEMV_EXTREME_BOUND,%s,%" PRIu32 ",%" PRId32 ",%" PRId32 "\n",
            shape->role, shape->k, (int32_t)(shape->k * 16384u),
            (int32_t)(shape->k * -16256));

        uint32_t segment_rows = shape->rows > 4096 ? 256 : shape->rows;
        uint32_t block_count = shape->rows / segment_rows;
        rspq_block_t *blocks[32];
        if (block_count > sizeof(blocks) / sizeof(blocks[0])) {
            debugf("T64BENCH,GEMV_SKIP,%s,invalid_segment_count\n", shape->role);
            free_uncached(weights_i8);
            free_uncached(weights_i16);
            free_uncached(activation_i8);
            free_uncached(activation_i16);
            free_uncached(output_i8);
            free_uncached(output_i16);
            free_uncached(output_unrolled);
            free_uncached(output_rsp);
            free_uncached(output_expected);
            free(output_i8_cached);
            free(output_i16_cached);
            free(output_unrolled_cached);
            continue;
        }
        uint32_t blocks_created = 0;
        for (uint32_t segment = 0; segment < block_count; ++segment) {
            size_t weight_offset = (size_t)segment * segment_rows * shape->k;
            size_t output_offset = (size_t)segment * segment_rows;
            blocks[segment] = gemv_make_block(weights_i16 + weight_offset,
                activation_i16, output_rsp + output_offset,
                shape->k, segment_rows);
            if (!blocks[segment])
                break;
            ++blocks_created;
        }
        if (blocks_created != block_count) {
            debugf("T64BENCH,GEMV_SKIP,%s,command_allocation_failed\n", shape->role);
            for (uint32_t segment = 0; segment < blocks_created; ++segment)
                rspq_block_free(blocks[segment]);
            free_uncached(weights_i8);
            free_uncached(weights_i16);
            free_uncached(activation_i8);
            free_uncached(activation_i16);
            free_uncached(output_i8);
            free_uncached(output_i16);
            free_uncached(output_unrolled);
            free_uncached(output_rsp);
            free_uncached(output_expected);
            free(output_i8_cached);
            free(output_i16_cached);
            free(output_unrolled_cached);
            continue;
        }
        debugf("T64BENCH,GEMV_RSP_SEGMENTING,%s,%" PRIu32 ",%" PRIu32 "\n",
            shape->role, segment_rows, block_count);
        /* Load the overlay and exercise every segment before timing. */
        for (uint32_t segment = 0; segment < block_count; ++segment) {
            rspq_block_run(blocks[segment]);
            rspq_wait();
        }

        for (uint32_t sample = 0; sample < GEMV_SAMPLES; ++sample) {
            if (sample >= 3) {
                /* The previous samples read both operands through cached aliases.
                 * Invalidate those lines before the next uncached writes. */
                data_cache_hit_invalidate(CachedAddr(weights_i8), bytes_i8);
                data_cache_hit_invalidate(CachedAddr(weights_i16), bytes_i16);
                for (uint32_t i = 0; i < count; ++i)
                    weights_i8[i] = -128;
                start = TICKS_READ();
                for (uint32_t i = 0; i < count; ++i)
                    weights_i16[i] = -128;
                debugf("T64BENCH,GEMV_WEIGHT_WIDEN_STRESS,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                    shape->role, sample, shape->rows, shape->k,
                    TICKS_READ() - start);
            }
            /* The preceding sample read these same buffers via cached aliases. */
            data_cache_hit_invalidate(CachedAddr(activation_i8),
                shape->k * sizeof(int8_t));
            data_cache_hit_invalidate(CachedAddr(activation_i16),
                shape->k * sizeof(int16_t));
            for (uint32_t i = 0; i < shape->k; ++i) {
                if (sample == 3)
                    activation_i8[i] = -128;
                else if (sample == 4)
                    activation_i8[i] = 127;
                else
                    activation_i8[i] = gemv_pattern_value(i, sample, 13);
            }

            if (sample < 3) {
                /* Ensure each mixed correctness pattern includes both endpoints. */
                activation_i8[0] = -128;
                activation_i8[1] = 127;
                activation_i8[2] = sample == 1 ? -128 : 127;
            }
            for (uint32_t i = 0; i < shape->k; ++i)
                activation_i16[i] = (int16_t)activation_i8[i];

            start = TICKS_READ();
            gemv_i8_scalar(weights_i8, activation_i8, output_i8,
                shape->rows, shape->k);
            uint32_t i8_ticks = TICKS_READ() - start;

            start = TICKS_READ();
            gemv_i16_scalar(weights_i16, activation_i16, output_i16,
                shape->rows, shape->k);
            uint32_t i16_ticks = TICKS_READ() - start;

            start = TICKS_READ();
            gemv_i16_unrolled4(weights_i16, activation_i16, output_unrolled,
                shape->rows, shape->k);
            uint32_t unrolled_ticks = TICKS_READ() - start;

            /* Run explicit cached-alias CPU variants. Updates use the uncached
             * aliases and invalidate cached lines before ownership changes. */
            data_cache_hit_invalidate(CachedAddr(activation_i8),
                shape->k * sizeof(int8_t));
            data_cache_hit_invalidate(CachedAddr(activation_i16),
                shape->k * sizeof(int16_t));

            start = TICKS_READ();
            gemv_i8_scalar(CachedAddr(weights_i8), CachedAddr(activation_i8),
                output_i8_cached, shape->rows, shape->k);
            uint32_t i8_cached_ticks = TICKS_READ() - start;

            start = TICKS_READ();
            gemv_i16_scalar(CachedAddr(weights_i16), CachedAddr(activation_i16),
                output_i16_cached, shape->rows, shape->k);
            uint32_t i16_cached_ticks = TICKS_READ() - start;

            start = TICKS_READ();
            gemv_i16_unrolled4(CachedAddr(weights_i16), CachedAddr(activation_i16),
                output_unrolled_cached, shape->rows, shape->k);
            uint32_t unrolled_cached_ticks = TICKS_READ() - start;

            uint32_t rsp_total_start = TICKS_READ();
            uint32_t activation_widen_start = TICKS_READ();
            /* The cached CPU path just read activation_i16; invalidate before
             * writing its uncached alias for the RSP DMA source. */
            data_cache_hit_invalidate(CachedAddr(activation_i16),
                shape->k * sizeof(int16_t));
            for (uint32_t i = 0; i < shape->k; ++i)
                activation_i16[i] = (int16_t)activation_i8[i];
            uint32_t activation_widen_ticks = TICKS_READ() - activation_widen_start;

            start = TICKS_READ();
            for (uint32_t segment = 0; segment < block_count; ++segment) {
                rspq_block_run(blocks[segment]);
                rspq_wait();
            }
            uint32_t rsp_ticks = TICKS_READ() - start;
            uint32_t rsp_total_ticks = TICKS_READ() - rsp_total_start;

            /* Independent wider-accumulator oracle; maximum magnitude is bounded
             * by K*16384 (K<=512), safely inside signed int32. */
            gemv_i64_reference(weights_i8, activation_i8, output_expected,
                shape->rows, shape->k);
            uint32_t i8_error = 0;
            uint32_t i16_error = 0;
            uint32_t unrolled_error = 0;
            uint32_t rsp_error = 0;
            uint32_t i8_cached_error = 0;
            uint32_t i16_cached_error = 0;
            uint32_t unrolled_cached_error = 0;
            uint32_t i8_mismatches = gemv_mismatch_count(output_expected,
                output_i8, shape->rows, &i8_error);
            uint32_t i16_mismatches = gemv_mismatch_count(output_expected,
                output_i16, shape->rows, &i16_error);
            uint32_t unrolled_mismatches = gemv_mismatch_count(output_expected,
                output_unrolled, shape->rows, &unrolled_error);
            uint32_t rsp_mismatches = gemv_mismatch_count(output_expected,
                output_rsp, shape->rows, &rsp_error);
            uint32_t i8_cached_mismatches = gemv_mismatch_count(output_expected,
                output_i8_cached, shape->rows, &i8_cached_error);
            uint32_t i16_cached_mismatches = gemv_mismatch_count(output_expected,
                output_i16_cached, shape->rows, &i16_cached_error);
            uint32_t unrolled_cached_mismatches = gemv_mismatch_count(output_expected,
                output_unrolled_cached, shape->rows, &unrolled_cached_error);
            uint32_t checksum = gemv_checksum(output_expected, shape->rows);
            uint32_t macs = count;

            debugf("T64BENCH,GEMV_CPU_I8_UNCACHED,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample, i8_ticks, checksum);
            debugf("T64BENCH,GEMV_CPU_I16_SCALAR_UNCACHED,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample, i16_ticks, gemv_checksum(output_i16, shape->rows));
            debugf("T64BENCH,GEMV_CPU_I16_UNROLL4_UNCACHED,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample, unrolled_ticks, gemv_checksum(output_unrolled, shape->rows));
            debugf("T64BENCH,GEMV_CPU_I8_CACHED_ALIAS,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample, i8_cached_ticks, gemv_checksum(output_i8_cached, shape->rows));
            debugf("T64BENCH,GEMV_CPU_I16_SCALAR_CACHED_ALIAS,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample, i16_cached_ticks, gemv_checksum(output_i16_cached, shape->rows));
            debugf("T64BENCH,GEMV_CPU_I16_UNROLL4_CACHED_ALIAS,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample, unrolled_cached_ticks, gemv_checksum(output_unrolled_cached, shape->rows));
            debugf("T64BENCH,GEMV_RSP_I16_COMMAND_SYNC,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample, rsp_ticks, gemv_checksum(output_rsp, shape->rows));
            debugf("T64BENCH,GEMV_RSP_I16_INVOCATION,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample, rsp_total_ticks, gemv_checksum(output_rsp, shape->rows));
            debugf("T64BENCH,GEMV_ACTIVATION_PREP,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                shape->role, shape->k, sample, activation_widen_ticks);
            debugf("T64BENCH,GEMV_CORRECTNESS,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ","
                "%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, sample,
                i8_mismatches, i16_mismatches, unrolled_mismatches, rsp_mismatches,
                i8_cached_mismatches, i16_cached_mismatches,
                unrolled_cached_mismatches, checksum);
            if (i8_error || i16_error || unrolled_error || rsp_error ||
                i8_cached_error || i16_cached_error || unrolled_cached_error)
                debugf("T64BENCH,GEMV_MAX_ABS_ERROR,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                    shape->role, sample, i8_error, i16_error, unrolled_error,
                    rsp_error, i8_cached_error, i16_cached_error,
                    unrolled_cached_error);
        }

        for (uint32_t segment = 0; segment < block_count; ++segment)
            rspq_block_free(blocks[segment]);
        free_uncached(weights_i8);
        free_uncached(weights_i16);
        free_uncached(activation_i8);
        free_uncached(activation_i16);
        free_uncached(output_i8);
        free_uncached(output_i16);
        free_uncached(output_unrolled);
        free_uncached(output_rsp);
        free_uncached(output_expected);
        free(output_i8_cached);
        free(output_i16_cached);
        free(output_unrolled_cached);
    }
}

static void benchmark_packed_i4_gemv(void)
{
    debugf("T64BENCH,GEMV_I4_SEMANTICS,weights=twos_complement_int4_minus8_to7,"
        "lower_column_in_low_nibble,activations=signed_int8_widened_to_int16,"
        "accumulator=int32_no_saturation,scale=not_yet_applied,"
        "rsp=512_byte_packed_tiles,large_head_segmented_at_256_rows\n");

    for (uint32_t shape_index = 0;
         shape_index < sizeof(gemv_shapes) / sizeof(gemv_shapes[0]);
         ++shape_index) {
        const gemv_shape_t *shape = &gemv_shapes[shape_index];

        size_t count = (size_t)shape->rows * shape->k;
        size_t bytes_packed = count / 2;
        uint8_t *weights_packed = malloc_uncached(bytes_packed);
        int8_t *activation_i8 = malloc_uncached(shape->k * sizeof(int8_t));
        int16_t *activation_i16 = malloc_uncached(shape->k * sizeof(int16_t));
        int32_t *output_cpu = malloc_uncached(shape->rows * sizeof(int32_t));
        int32_t *output_rsp = malloc_uncached(shape->rows * sizeof(int32_t));
        int32_t *output_expected = malloc_uncached(shape->rows * sizeof(int32_t));
        if (!weights_packed || !activation_i8 || !activation_i16 ||
            !output_cpu || !output_rsp || !output_expected) {
            debugf("T64BENCH,GEMV_I4_SKIP,%s,allocation_failed\n", shape->role);
            if (weights_packed) free_uncached(weights_packed);
            if (activation_i8) free_uncached(activation_i8);
            if (activation_i16) free_uncached(activation_i16);
            if (output_cpu) free_uncached(output_cpu);
            if (output_rsp) free_uncached(output_rsp);
            if (output_expected) free_uncached(output_expected);
            continue;
        }

        uint32_t segment_rows = shape->rows > 4096 ? 256 : shape->rows;
        uint32_t block_count = shape->rows / segment_rows;
        debugf("T64BENCH,GEMV_I4_SEGMENTING,%s,%" PRIu32 ",%" PRIu32 "\n",
            shape->role, segment_rows, block_count);
        rspq_block_t *blocks[32];
        if (block_count > sizeof(blocks) / sizeof(blocks[0])) {
            debugf("T64BENCH,GEMV_I4_SKIP,%s,invalid_shape\n", shape->role);
            free_uncached(weights_packed);
            free_uncached(activation_i8);
            free_uncached(activation_i16);
            free_uncached(output_cpu);
            free_uncached(output_rsp);
            free_uncached(output_expected);
            continue;
        }
        memset(output_rsp, 0, shape->rows * sizeof(int32_t));
        uint32_t blocks_created = 0;
        for (uint32_t segment = 0; segment < block_count; ++segment) {
            size_t packed_offset = (size_t)segment * segment_rows * shape->k / 2;
            size_t output_offset = (size_t)segment * segment_rows;
            blocks[segment] = gemv_i4_make_block(
                weights_packed + packed_offset, activation_i16,
                output_rsp + output_offset, shape->k, segment_rows);
            if (!blocks[segment])
                break;
            ++blocks_created;
        }
        if (blocks_created != block_count) {
            debugf("T64BENCH,GEMV_I4_SKIP,%s,command_allocation_failed\n", shape->role);
            for (uint32_t segment = 0; segment < blocks_created; ++segment)
                rspq_block_free(blocks[segment]);
            free_uncached(weights_packed);
            free_uncached(activation_i8);
            free_uncached(activation_i16);
            free_uncached(output_cpu);
            free_uncached(output_rsp);
            free_uncached(output_expected);
            continue;
        }

        for (uint32_t sample = 0; sample < GEMV_SAMPLES; ++sample) {
            gemv_i4_pack(weights_packed, shape->rows, shape->k, sample);
            for (uint32_t i = 0; i < shape->k; ++i) {
                if (sample == 3)
                    activation_i8[i] = -128;
                else if (sample == 4)
                    activation_i8[i] = 127;
                else
                    activation_i8[i] = gemv_pattern_value(i, sample, 17);
            }
            if (sample < 3) {
                activation_i8[0] = -128;
                activation_i8[1] = 127;
                activation_i8[2] = sample == 1 ? -128 : 127;
            }
            for (uint32_t i = 0; i < shape->k; ++i)
                activation_i16[i] = (int16_t)activation_i8[i];

            uint32_t start = TICKS_READ();
            gemv_i4_cpu(weights_packed, activation_i8, output_cpu,
                shape->rows, shape->k);
            uint32_t cpu_ticks = TICKS_READ() - start;

            uint32_t rsp_total_start = TICKS_READ();
            data_cache_hit_invalidate(CachedAddr(activation_i16),
                shape->k * sizeof(int16_t));
            for (uint32_t i = 0; i < shape->k; ++i)
                activation_i16[i] = (int16_t)activation_i8[i];
            uint32_t activation_prep_ticks = TICKS_READ() - rsp_total_start;

            start = TICKS_READ();
            for (uint32_t segment = 0; segment < block_count; ++segment) {
                rspq_block_run(blocks[segment]);
                rspq_wait();
            }
            uint32_t command_sync_ticks = TICKS_READ() - start;
            uint32_t invocation_ticks = TICKS_READ() - rsp_total_start;

            gemv_i4_i64_reference(weights_packed, activation_i8,
                output_expected, shape->rows, shape->k);
            uint32_t cpu_error = 0;
            uint32_t rsp_error = 0;
            uint32_t cpu_mismatches = gemv_mismatch_count(output_expected,
                output_cpu, shape->rows, &cpu_error);
            uint32_t rsp_mismatches = gemv_mismatch_count(output_expected,
                output_rsp, shape->rows, &rsp_error);
            uint32_t checksum = gemv_checksum(output_expected, shape->rows);
            uint32_t macs = (uint32_t)count;

            debugf("T64BENCH,GEMV_I4_CPU_PACKED_UNSCALED,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample, cpu_ticks,
                gemv_checksum(output_cpu, shape->rows));
            debugf("T64BENCH,GEMV_I4_RSP_COMMAND_SYNC,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample,
                command_sync_ticks, gemv_checksum(output_rsp, shape->rows));
            debugf("T64BENCH,GEMV_I4_RSP_INVOCATION,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, macs, sample,
                invocation_ticks, gemv_checksum(output_rsp, shape->rows));
            debugf("T64BENCH,GEMV_I4_ACTIVATION_PREP,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                shape->role, shape->k, sample, activation_prep_ticks);
            debugf("T64BENCH,GEMV_I4_CORRECTNESS,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, shape->rows, shape->k, sample, cpu_mismatches,
                rsp_mismatches, checksum);
            if (cpu_error || rsp_error)
                debugf("T64BENCH,GEMV_I4_MAX_ABS_ERROR,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                    shape->role, sample, cpu_error, rsp_error);
        }

        for (uint32_t segment = 0; segment < block_count; ++segment)
            rspq_block_free(blocks[segment]);
        free_uncached(weights_packed);
        free_uncached(activation_i8);
        free_uncached(activation_i16);
        free_uncached(output_cpu);
        free_uncached(output_rsp);
        free_uncached(output_expected);
    }
}

static void benchmark_scaled_gemv(void)
{
    static const gemv_shape_t shapes[] = {
        {"ffn_expand_128", 128, 512},
        {"ffn_contract_128", 512, 128},
    };
    const float activation_scale = 0.0078125f; /* 1/128; power-of-two input grid */
    static const float tie_inputs[] = {
        0.5f, 1.5f, 2.5f, 3.5f, -0.5f, -1.5f, -2.5f, -3.5f,
    };
    static const int32_t tie_expected[] = {0, 2, 2, 4, 0, -2, -2, -4};
    uint32_t tie_mismatches = 0;
    for (uint32_t i = 0; i < sizeof(tie_inputs) / sizeof(tie_inputs[0]); ++i)
        if (gemv_round_ties_even_f32(tie_inputs[i], NULL) != tie_expected[i])
            ++tie_mismatches;

    debugf("T64BENCH,GEMV_SCALED_SEMANTICS,weight_int4=symmetric_max_abs_over_7_clamp[-7,7],"
        "weight_int8=symmetric_max_abs_over_127_clamp[-127,127],rounding=nearest_ties_even,"
        "activation=signed_int8_common_scale_1_over_128_clamp[-127,127],"
        "all_zero_weight_row_scale=1,all_zero_activation_remains_zero,"
        "epilogue_order=(float(dot)*weight_scale)*activation_scale+bias,"
        "bias=float32,fp32_contraction=disabled_by_target_no_fused_multiply_add\n");
    debugf("T64BENCH,GEMV_SCALED_RNE_CHECK,%" PRIu32 ",%" PRIu32 "\n",
        tie_mismatches, (uint32_t)(sizeof(tie_inputs) / sizeof(tie_inputs[0])));

    for (uint32_t shape_index = 0;
         shape_index < sizeof(shapes) / sizeof(shapes[0]); ++shape_index) {
        const gemv_shape_t *shape = &shapes[shape_index];
        size_t count = (size_t)shape->rows * shape->k;
        scaled_gemv_buffers_t buffers = {0};
        buffers.weights_f32 = malloc(count * sizeof(float));
        buffers.activation_f32 = malloc(shape->k * sizeof(float));
        buffers.scale_i4 = malloc(shape->rows * sizeof(float));
        buffers.scale_i8 = malloc(shape->rows * sizeof(float));
        buffers.bias = malloc(shape->rows * sizeof(float));
        buffers.output_i4_cpu_f32 = malloc(shape->rows * sizeof(float));
        buffers.output_i4_rsp_f32 = malloc(shape->rows * sizeof(float));
        buffers.output_i8_rsp_f32 = malloc(shape->rows * sizeof(float));
        buffers.weights_i4 = malloc_uncached(count / 2);
        buffers.weights_i8 = malloc_uncached(count * sizeof(int8_t));
        buffers.weights_i8_i16 = malloc_uncached(count * sizeof(int16_t));
        buffers.activation_i8 = malloc_uncached(shape->k * sizeof(int8_t));
        buffers.activation_i16 = malloc_uncached(shape->k * sizeof(int16_t));
        buffers.dot_i4_cpu = malloc_uncached(shape->rows * sizeof(int32_t));
        buffers.dot_i4_rsp = malloc_uncached(shape->rows * sizeof(int32_t));
        buffers.dot_i8_rsp = malloc_uncached(shape->rows * sizeof(int32_t));
        buffers.expected_i4 = malloc_uncached(shape->rows * sizeof(int32_t));
        buffers.expected_i8 = malloc_uncached(shape->rows * sizeof(int32_t));

        if (!buffers.weights_f32 || !buffers.activation_f32 ||
            !buffers.scale_i4 || !buffers.scale_i8 || !buffers.bias ||
            !buffers.output_i4_cpu_f32 || !buffers.output_i4_rsp_f32 ||
            !buffers.output_i8_rsp_f32 || !buffers.weights_i4 ||
            !buffers.weights_i8 || !buffers.weights_i8_i16 ||
            !buffers.activation_i8 || !buffers.activation_i16 ||
            !buffers.dot_i4_cpu || !buffers.dot_i4_rsp ||
            !buffers.dot_i8_rsp || !buffers.expected_i4 ||
            !buffers.expected_i8) {
            debugf("T64BENCH,GEMV_SCALED_SKIP,%s,allocation_failed\n",
                shape->role);
            scaled_gemv_buffers_free(&buffers);
            continue;
        }

        for (uint32_t row = 0; row < shape->rows; ++row) {
            float max_abs = 0.0f;
            for (uint32_t col = 0; col < shape->k; ++col) {
                float value = gemv_scaled_source_weight(row, col, shape->k);
                buffers.weights_f32[(size_t)row * shape->k + col] = value;
                float abs_value = fabsf(value);
                if (abs_value > max_abs)
                    max_abs = abs_value;
            }
            buffers.scale_i4[row] = max_abs == 0.0f ? 1.0f : max_abs / 7.0f;
            buffers.scale_i8[row] = max_abs == 0.0f ? 1.0f : max_abs / 127.0f;
            buffers.bias[row] = ((int32_t)(row % 15u) - 7) * 0.015625f;
        }

        memset(buffers.weights_i4, 0, count / 2);
        uint32_t i4_ties = 0;
        uint32_t i8_ties = 0;
        uint32_t zero_rows = 0;
        uint32_t weight_setup_start = TICKS_READ();
        for (uint32_t row = 0; row < shape->rows; ++row) {
            if (row % 113u == 0)
                ++zero_rows;
            for (uint32_t col = 0; col < shape->k; ++col) {
                size_t index = (size_t)row * shape->k + col;
                int8_t q4 = gemv_quantize_symmetric_f32(
                    buffers.weights_f32[index], buffers.scale_i4[row],
                    7, &i4_ties);
                int8_t q8 = gemv_quantize_symmetric_f32(
                    buffers.weights_f32[index], buffers.scale_i8[row],
                    127, &i8_ties);
                uint8_t nibble = (uint8_t)q4 & 0xFu;
                if (col & 1u)
                    buffers.weights_i4[index >> 1] |= (uint8_t)(nibble << 4);
                else
                    buffers.weights_i4[index >> 1] = nibble;
                buffers.weights_i8[index] = q8;
                buffers.weights_i8_i16[index] = (int16_t)q8;
            }
        }
        uint32_t weight_setup_ticks = TICKS_READ() - weight_setup_start;

        rspq_block_t *block_i4 = gemv_i4_make_block(buffers.weights_i4,
            buffers.activation_i16, buffers.dot_i4_rsp, shape->k, shape->rows);
        rspq_block_t *block_i8 = gemv_make_block(buffers.weights_i8_i16,
            buffers.activation_i16, buffers.dot_i8_rsp, shape->k, shape->rows);
        if (!block_i4 || !block_i8) {
            debugf("T64BENCH,GEMV_SCALED_SKIP,%s,command_creation_failed\n",
                shape->role);
            if (block_i4) rspq_block_free(block_i4);
            if (block_i8) rspq_block_free(block_i8);
            scaled_gemv_buffers_free(&buffers);
            continue;
        }

        debugf("T64BENCH,GEMV_SCALED_META,%s,%" PRIu32 ",%" PRIu32 ","
            "i4_weight_bytes=%" PRIu32 ",i4_scale_bytes=%" PRIu32 ","
            "i8_source_bytes=%" PRIu32 ",i8_rsp_expanded_bytes=%" PRIu32 ","
            "i8_scale_bytes=%" PRIu32 ",zero_weight_rows=%" PRIu32 ","
            "i4_quant_ties=%" PRIu32 ",i8_quant_ties=%" PRIu32 ","
            "weight_setup_ticks=%" PRIu32 "\n",
            shape->role, shape->rows, shape->k,
            (uint32_t)(count / 2), shape->rows * sizeof(float),
            (uint32_t)count, (uint32_t)(count * sizeof(int16_t)),
            shape->rows * sizeof(float), zero_rows, i4_ties, i8_ties,
            weight_setup_ticks);

        memset(buffers.activation_i8, 0, shape->k * sizeof(int8_t));
        memset(buffers.activation_i16, 0, shape->k * sizeof(int16_t));
        rspq_block_run(block_i4);
        rspq_wait();
        rspq_block_run(block_i8);
        rspq_wait();

        for (uint32_t sample = 0; sample < GEMV_SAMPLES; ++sample) {
            for (uint32_t col = 0; col < shape->k; ++col) {
                int32_t q = sample == 4 ? 0 :
                    (int32_t)((col * 73u + sample * 29u + 19u) % 255u) - 127;
                buffers.activation_f32[col] = (float)q * activation_scale;
            }

            uint32_t full_start = TICKS_READ();
            uint32_t prep_start = TICKS_READ();
            gemv_scaled_prepare_activation(buffers.activation_f32,
                buffers.activation_i8, NULL, shape->k, activation_scale, NULL);
            uint32_t cpu_prep_ticks = TICKS_READ() - prep_start;
            uint32_t dot_start = TICKS_READ();
            gemv_i4_cpu(buffers.weights_i4, buffers.activation_i8,
                buffers.dot_i4_cpu, shape->rows, shape->k);
            uint32_t cpu_dot_ticks = TICKS_READ() - dot_start;
            uint32_t epilogue_start = TICKS_READ();
            gemv_scaled_epilogue_f32(
                buffers.dot_i4_cpu, buffers.scale_i4, activation_scale,
                buffers.bias, buffers.output_i4_cpu_f32, shape->rows);
            uint32_t cpu_epilogue_ticks = TICKS_READ() - epilogue_start;
            uint32_t consume_start = TICKS_READ();
            uint32_t cpu_i4_checksum = gemv_scaled_output_checksum(
                buffers.output_i4_cpu_f32, shape->rows);
            uint32_t cpu_consume_ticks = TICKS_READ() - consume_start;
            uint32_t cpu_full_ticks = TICKS_READ() - full_start;

            debugf("T64BENCH,GEMV_SCALED_TIMING,%s,cpu_i4,%" PRIu32 ","
                "%" PRIu32 ",%" PRIu32 ",0,0,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, sample, cpu_prep_ticks, cpu_dot_ticks,
                cpu_epilogue_ticks, cpu_consume_ticks, cpu_full_ticks,
                cpu_i4_checksum);

            full_start = TICKS_READ();
            prep_start = TICKS_READ();
            uint32_t i4_activation_ties = 0;
            gemv_scaled_prepare_activation(buffers.activation_f32,
                buffers.activation_i8, buffers.activation_i16, shape->k,
                activation_scale, &i4_activation_ties);
            uint32_t rsp_i4_prep_ticks = TICKS_READ() - prep_start;
            uint32_t coherency_start = TICKS_READ();
            data_cache_hit_invalidate(CachedAddr(buffers.dot_i4_rsp),
                shape->rows * sizeof(int32_t));
            uint32_t rsp_i4_pre_coherency_ticks = TICKS_READ() - coherency_start;
            uint32_t command_start = TICKS_READ();
            rspq_block_run(block_i4);
            rspq_wait();
            uint32_t rsp_i4_command_ticks = TICKS_READ() - command_start;
            coherency_start = TICKS_READ();
            data_cache_hit_invalidate(CachedAddr(buffers.dot_i4_rsp),
                shape->rows * sizeof(int32_t));
            uint32_t rsp_i4_post_coherency_ticks = TICKS_READ() - coherency_start;
            epilogue_start = TICKS_READ();
            gemv_scaled_epilogue_f32(
                buffers.dot_i4_rsp, buffers.scale_i4, activation_scale,
                buffers.bias, buffers.output_i4_rsp_f32, shape->rows);
            uint32_t rsp_i4_epilogue_ticks = TICKS_READ() - epilogue_start;
            consume_start = TICKS_READ();
            uint32_t rsp_i4_checksum = gemv_scaled_output_checksum(
                buffers.output_i4_rsp_f32, shape->rows);
            uint32_t rsp_i4_consume_ticks = TICKS_READ() - consume_start;
            uint32_t rsp_i4_full_ticks = TICKS_READ() - full_start;
            uint32_t rsp_i4_coherency_ticks = rsp_i4_pre_coherency_ticks +
                rsp_i4_post_coherency_ticks;

            debugf("T64BENCH,GEMV_SCALED_TIMING,%s,rsp_i4,%" PRIu32 ","
                "%" PRIu32 ",0,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, sample, rsp_i4_prep_ticks, rsp_i4_command_ticks,
                rsp_i4_coherency_ticks, rsp_i4_epilogue_ticks,
                rsp_i4_consume_ticks, rsp_i4_full_ticks, rsp_i4_checksum);

            full_start = TICKS_READ();
            prep_start = TICKS_READ();
            uint32_t i8_activation_ties = 0;
            gemv_scaled_prepare_activation(buffers.activation_f32,
                buffers.activation_i8, buffers.activation_i16, shape->k,
                activation_scale, &i8_activation_ties);
            uint32_t rsp_i8_prep_ticks = TICKS_READ() - prep_start;
            coherency_start = TICKS_READ();
            data_cache_hit_invalidate(CachedAddr(buffers.dot_i8_rsp),
                shape->rows * sizeof(int32_t));
            uint32_t rsp_i8_pre_coherency_ticks = TICKS_READ() - coherency_start;
            command_start = TICKS_READ();
            rspq_block_run(block_i8);
            rspq_wait();
            uint32_t rsp_i8_command_ticks = TICKS_READ() - command_start;
            coherency_start = TICKS_READ();
            data_cache_hit_invalidate(CachedAddr(buffers.dot_i8_rsp),
                shape->rows * sizeof(int32_t));
            uint32_t rsp_i8_post_coherency_ticks = TICKS_READ() - coherency_start;
            epilogue_start = TICKS_READ();
            gemv_scaled_epilogue_f32(
                buffers.dot_i8_rsp, buffers.scale_i8, activation_scale,
                buffers.bias, buffers.output_i8_rsp_f32, shape->rows);
            uint32_t rsp_i8_epilogue_ticks = TICKS_READ() - epilogue_start;
            consume_start = TICKS_READ();
            uint32_t rsp_i8_checksum = gemv_scaled_output_checksum(
                buffers.output_i8_rsp_f32, shape->rows);
            uint32_t rsp_i8_consume_ticks = TICKS_READ() - consume_start;
            uint32_t rsp_i8_full_ticks = TICKS_READ() - full_start;
            uint32_t rsp_i8_coherency_ticks = rsp_i8_pre_coherency_ticks +
                rsp_i8_post_coherency_ticks;

            debugf("T64BENCH,GEMV_SCALED_TIMING,%s,rsp_i8,%" PRIu32 ","
                "%" PRIu32 ",0,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                shape->role, sample, rsp_i8_prep_ticks, rsp_i8_command_ticks,
                rsp_i8_coherency_ticks, rsp_i8_epilogue_ticks,
                rsp_i8_consume_ticks, rsp_i8_full_ticks, rsp_i8_checksum);

            gemv_i4_i64_reference(buffers.weights_i4, buffers.activation_i8,
                buffers.expected_i4, shape->rows, shape->k);
            gemv_i64_reference(buffers.weights_i8, buffers.activation_i8,
                buffers.expected_i8, shape->rows, shape->k);
            uint32_t cpu_i4_error = 0;
            uint32_t rsp_i4_error = 0;
            uint32_t rsp_i8_error = 0;
            uint32_t cpu_i4_mismatches = gemv_mismatch_count(
                buffers.expected_i4, buffers.dot_i4_cpu, shape->rows,
                &cpu_i4_error);
            uint32_t rsp_i4_mismatches = gemv_mismatch_count(
                buffers.expected_i4, buffers.dot_i4_rsp, shape->rows,
                &rsp_i4_error);
            uint32_t rsp_i8_mismatches = gemv_mismatch_count(
                buffers.expected_i8, buffers.dot_i8_rsp, shape->rows,
                &rsp_i8_error);
            uint64_t i4_fp32_error = 0;
            uint64_t i4_quant_error = 0;
            uint64_t i8_fp32_error = 0;
            uint64_t i8_quant_error = 0;
            gemv_scaled_error_metrics(buffers.weights_f32,
                buffers.activation_f32, buffers.dot_i4_rsp,
                buffers.scale_i4, activation_scale, buffers.bias,
                buffers.output_i4_rsp_f32, shape->rows, shape->k,
                &i4_fp32_error, &i4_quant_error);
            gemv_scaled_error_metrics(buffers.weights_f32,
                buffers.activation_f32, buffers.dot_i8_rsp,
                buffers.scale_i8, activation_scale, buffers.bias,
                buffers.output_i8_rsp_f32, shape->rows, shape->k,
                &i8_fp32_error, &i8_quant_error);

            debugf("T64BENCH,GEMV_SCALED_CORRECTNESS,%s,%" PRIu32 ","
                "%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ","
                "%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                shape->role, sample, cpu_i4_mismatches, rsp_i4_mismatches,
                rsp_i8_mismatches, zero_rows, i4_ties, i8_ties,
                i4_activation_ties + i8_activation_ties);
            debugf("T64BENCH,GEMV_SCALED_ACCURACY,%s,%" PRIu32 ","
                "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                shape->role, sample, i4_fp32_error, i4_quant_error,
                i8_fp32_error, i8_quant_error);
            debugf("T64BENCH,GEMV_SCALED_OUTPUT_CHECKSUMS,%s,%" PRIu32 ","
                "%08" PRIx32 ",%08" PRIx32 ",%08" PRIx32 "\n",
                shape->role, sample, cpu_i4_checksum, rsp_i4_checksum,
                rsp_i8_checksum);
            if (cpu_i4_error || rsp_i4_error || rsp_i8_error)
                debugf("T64BENCH,GEMV_SCALED_MAX_DOT_ERROR,%s,%" PRIu32 ","
                    "%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                    shape->role, sample, cpu_i4_error, rsp_i4_error,
                    rsp_i8_error);
        }

        rspq_block_free(block_i4);
        rspq_block_free(block_i8);
        scaled_gemv_buffers_free(&buffers);
    }
}

static __attribute__((noinline)) void transform_vectors_f32(float *vectors, const float *matrix, uint32_t count)
{
    for (uint32_t v = 0; v < count; ++v) {
        float input[4] = {
            vectors[v * 4 + 0], vectors[v * 4 + 1],
            vectors[v * 4 + 2], vectors[v * 4 + 3],
        };
        /* libdragon's sample uses row vectors: out = input * matrix. */
        for (uint32_t col = 0; col < 4; ++col) {
            float sum = 0.0f;
            for (uint32_t row = 0; row < 4; ++row)
                sum += matrix[row * 4 + col] * input[row];
            vectors[v * 4 + col] = sum;
        }
    }
}

static rspq_block_t *make_load_block(uint32_t slots)
{
    rspq_block_begin();
    vec_load(0, input_slots, slots);
    return rspq_block_end();
}

static rspq_block_t *make_store_block(uint32_t slots)
{
    rspq_block_begin();
    vec_store(output_slots, 0, slots);
    return rspq_block_end();
}

static rspq_block_t *make_repeated_load_block(uint32_t slots, uint32_t repeats)
{
    rspq_block_begin();
    for (uint32_t repeat = 0; repeat < repeats; ++repeat)
        vec_load(0, input_slots, slots);
    return rspq_block_end();
}

static uint32_t sample_signature(const uint8_t *buffer, uint32_t len);

static uint32_t cpu_uncached_rdram_stream(volatile uint32_t *buffer, uint32_t words)
{
    uint32_t checksum = 2166136261u;
    for (uint32_t i = 0; i < words; ++i) {
        uint32_t value = buffer[i];
        value = (value ^ (i * 0x9E3779B1u)) + 0x7F4A7C15u;
        buffer[i] = value;
        checksum = (checksum ^ value) * 16777619u;
    }
    return checksum;
}

static void benchmark_rdram_contention(void)
{
    volatile uint32_t *buffer = malloc_uncached(RDRAM_CONTENTION_MAX_BYTES);
    if (!buffer) {
        t64_hwtelemetry_logf(
            "RDRAM_CONTENTION,status=allocation_failed,buffer_bytes=%u\n",
            (unsigned)RDRAM_CONTENTION_MAX_BYTES);
        return;
    }

    for (uint32_t level = 0; level < RDRAM_CONTENTION_LEVELS; ++level) {
        const uint32_t working_set_bytes =
            rdram_contention_levels[level].working_set_bytes;
        const uint32_t rsp_repeats = rdram_contention_levels[level].rsp_repeats;
        const uint32_t words = working_set_bytes / sizeof(uint32_t);
        const uint32_t cpu_bytes = working_set_bytes * 2u;
        const uint32_t sp_bytes =
            rsp_repeats * RSP_SLOTS * sizeof(vec_slot_t);

        for (uint32_t i = 0; i < words; ++i)
            buffer[i] = i * 0x85EBCA6Bu + 0xC2B2AE35u;

        rspq_block_t *load = make_repeated_load_block(RSP_SLOTS, rsp_repeats);
        rspq_block_run(load);
        rspq_wait();

        for (uint32_t sample = 0; sample < RDRAM_CONTENTION_SAMPLES; ++sample) {
            uint32_t start = TICKS_READ();
            uint32_t checksum = cpu_uncached_rdram_stream(buffer, words);
            uint32_t cpu_ticks = TICKS_READ() - start;
            dot_sink = (int32_t)checksum;
            t64_hwtelemetry_logf(
                "RDRAM_CONTENTION,mode=cpu_only,level=%" PRIu32
                ",working_set_bytes=%" PRIu32 ",rsp_repeats=%" PRIu32
                ",sample=%" PRIu32 ",cpu_bytes=%" PRIu32
                ",cpu_ticks=%" PRIu32 ",wall_ticks=%" PRIu32
                ",checksum=%08" PRIx32 "\n",
                level, working_set_bytes, rsp_repeats, sample, cpu_bytes,
                cpu_ticks, cpu_ticks, checksum);

            start = TICKS_READ();
            rspq_block_run(load);
            rspq_wait();
            uint32_t sp_ticks = TICKS_READ() - start;
            t64_hwtelemetry_logf(
                "RDRAM_CONTENTION,mode=sp_dma_only,level=%" PRIu32
                ",working_set_bytes=%" PRIu32 ",rsp_repeats=%" PRIu32
                ",sample=%" PRIu32 ",sp_bytes=%" PRIu32
                ",sp_ticks=%" PRIu32 ",wall_ticks=%" PRIu32 "\n",
                level, working_set_bytes, rsp_repeats, sample, sp_bytes,
                sp_ticks, sp_ticks);

            uint32_t wall_start = TICKS_READ();
            rspq_block_run(load);
            uint32_t cpu_start = TICKS_READ();
            checksum = cpu_uncached_rdram_stream(buffer, words);
            cpu_ticks = TICKS_READ() - cpu_start;
            rspq_wait();
            uint32_t wall_ticks = TICKS_READ() - wall_start;
            dot_sink = (int32_t)checksum;
            t64_hwtelemetry_logf(
                "RDRAM_CONTENTION,mode=cpu_plus_sp_dma,level=%" PRIu32
                ",working_set_bytes=%" PRIu32 ",rsp_repeats=%" PRIu32
                ",sample=%" PRIu32 ",cpu_bytes=%" PRIu32
                ",sp_bytes=%" PRIu32 ",cpu_ticks=%" PRIu32
                ",wall_ticks=%" PRIu32 ",checksum=%08" PRIx32 "\n",
                level, working_set_bytes, rsp_repeats, sample, cpu_bytes,
                sp_bytes, cpu_ticks, wall_ticks, checksum);
        }

        rspq_block_free(load);
    }

    free_uncached((void *)buffer);
}

static bool benchmark_pi_sp_contention(void)
{
    int ret = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base = ret == DFS_ESUCCESS ? dfs_rom_addr("pi_blob.bin") : 0u;
    int asset_size = ret == DFS_ESUCCESS ? dfs_rom_size("pi_blob.bin") : 0;
    if (!base || asset_size < (int)PI_SP_CONTENTION_MAX_BYTES) {
        t64_hwtelemetry_logf(
            "PI_SP_CONTENTION,status=asset_missing,dfs=%d,base=%08" PRIx32
            ",bytes=%d\n", ret, base, asset_size);
        return false;
    }

    uint32_t source_offset =
        (UINT32_C(0x10000) - (base & UINT32_C(0xFFFF))) & UINT32_C(0xFFFF);
    if (source_offset + PI_SP_CONTENTION_MAX_BYTES > (uint32_t)asset_size) {
        t64_hwtelemetry_logf(
            "PI_SP_CONTENTION,status=no_64k_safe_source,base=%08" PRIx32
            ",asset_bytes=%d,required_offset=%" PRIu32 ",required_bytes=%u\n",
            base, asset_size, source_offset, (unsigned)PI_SP_CONTENTION_MAX_BYTES);
        return false;
    }
    uint32_t source = base + source_offset;

    uint8_t *storage = malloc_uncached(PI_SP_CONTENTION_MAX_BYTES + 16u);
    uint8_t *buffer = storage ? storage + 8u : NULL;
    if (!buffer || (((uintptr_t)buffer) & 7u) != 0u) {
        t64_hwtelemetry_logf(
            "PI_SP_CONTENTION,status=allocation_failed,buffer_bytes=%u\n",
            (unsigned)PI_SP_CONTENTION_MAX_BYTES);
        if (storage)
            free_uncached(storage);
        return false;
    }
    bool ok = true;
    t64_hwtelemetry_logf(
        "PI_SP_CONTENTION_SETUP,source=%08" PRIx32
        ",source_offset=%" PRIu32 ",source_window_remaining=%" PRIu32
        ",buffer_alignment=%" PRIu32 "\n",
        source, source_offset, UINT32_C(0x10000) - (source & UINT32_C(0xFFFF)),
        (uint32_t)((uintptr_t)buffer & 7u));

    for (uint32_t level = 0; level < PI_SP_CONTENTION_LEVELS; ++level) {
        const uint32_t pi_bytes = pi_sp_contention_levels[level].pi_bytes;
        const uint32_t rsp_repeats = pi_sp_contention_levels[level].rsp_repeats;
        const uint32_t sp_bytes =
            rsp_repeats * RSP_SLOTS * sizeof(vec_slot_t);
        rspq_block_t *load = make_repeated_load_block(RSP_SLOTS, rsp_repeats);

        rspq_block_run(load);
        rspq_wait();
        memset(buffer - 8, 0xA5, 8u);
        memset(buffer + pi_bytes, 0xA5, 8u);
        dma_read(buffer, source, pi_bytes);

        for (uint32_t sample = 0; sample < PI_SP_CONTENTION_SAMPLES; ++sample) {
            memset(buffer - 8, 0xA5, 8u);
            memset(buffer + pi_bytes, 0xA5, 8u);
            uint32_t start = TICKS_READ();
            dma_read_async(buffer, source, pi_bytes);
            dma_wait();
            uint32_t pi_ticks = TICKS_READ() - start;
            bool guard_ok = true;
            for (uint32_t i = 0; i < 8u; ++i) {
                if (buffer[-8 + (int32_t)i] != 0xA5u ||
                    buffer[pi_bytes + i] != 0xA5u)
                    guard_ok = false;
            }
            ok &= guard_ok;
            uint32_t signature = sample_signature(buffer, pi_bytes);
            t64_hwtelemetry_logf(
                "PI_SP_CONTENTION,mode=pi_only,level=%" PRIu32
                ",pi_bytes=%" PRIu32 ",rsp_repeats=%" PRIu32
                ",sp_bytes=%" PRIu32 ",sample=%" PRIu32
                ",pi_ticks=%" PRIu32 ",wall_ticks=%" PRIu32
                ",signature=%08" PRIx32 ",guard_ok=%u,source=%08" PRIx32 "\n",
                level, pi_bytes, rsp_repeats, sp_bytes, sample,
                pi_ticks, pi_ticks, signature, (unsigned)guard_ok, source);

            start = TICKS_READ();
            rspq_block_run(load);
            rspq_wait();
            uint32_t sp_ticks = TICKS_READ() - start;
            t64_hwtelemetry_logf(
                "PI_SP_CONTENTION,mode=sp_dma_only,level=%" PRIu32
                ",pi_bytes=%" PRIu32 ",rsp_repeats=%" PRIu32
                ",sp_bytes=%" PRIu32 ",sample=%" PRIu32
                ",sp_ticks=%" PRIu32 ",wall_ticks=%" PRIu32 "\n",
                level, pi_bytes, rsp_repeats, sp_bytes, sample,
                sp_ticks, sp_ticks);

            memset(buffer - 8, 0xA5, 8u);
            memset(buffer + pi_bytes, 0xA5, 8u);
            uint32_t wall_start = TICKS_READ();
            dma_read_async(buffer, source, pi_bytes);
            rspq_block_run(load);
            rspq_wait();
            uint32_t sp_drain_ticks = TICKS_READ() - wall_start;
            uint32_t tail_start = TICKS_READ();
            dma_wait();
            uint32_t pi_tail_wait_ticks = TICKS_READ() - tail_start;
            uint32_t wall_ticks = TICKS_READ() - wall_start;
            bool combined_guard_ok = true;
            for (uint32_t i = 0; i < 8u; ++i) {
                if (buffer[-8 + (int32_t)i] != 0xA5u ||
                    buffer[pi_bytes + i] != 0xA5u)
                    combined_guard_ok = false;
            }
            ok &= combined_guard_ok;
            signature = sample_signature(buffer, pi_bytes);
            t64_hwtelemetry_logf(
                "PI_SP_CONTENTION,mode=pi_plus_sp_dma,level=%" PRIu32
                ",pi_bytes=%" PRIu32 ",rsp_repeats=%" PRIu32
                ",sp_bytes=%" PRIu32 ",sample=%" PRIu32
                ",sp_drain_ticks=%" PRIu32 ",pi_tail_wait_ticks=%" PRIu32
                ",wall_ticks=%" PRIu32 ",signature=%08" PRIx32
                ",guard_ok=%u,source=%08" PRIx32 "\n",
                level, pi_bytes, rsp_repeats, sp_bytes, sample,
                sp_drain_ticks, pi_tail_wait_ticks, wall_ticks, signature,
                (unsigned)combined_guard_ok, source);
        }

        rspq_block_free(load);
    }

    free_uncached(storage);
    return ok;
}

#if T64_GROUPED_RSP_COMPUTE
static rspq_block_t *make_state_load_block(void);
static rspq_block_t *make_transform_block(uint32_t repeats);
static uint32_t rsp_matches_one_cpu_transform(void);
/* Isolated 16 KiB physically concurrent PI and real Q16 RSP vector transform.
 * Model intent: contention estimate only, NOT G3 INT4 GEMV/decoder speed.
 * Runs after grouped 256-context allocation has been released. */
static bool benchmark_grouped_rsp_compute_pi(void)
{
    int dfs=dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base=dfs==DFS_ESUCCESS?dfs_rom_addr("pi_blob.bin"):0u;
    int size=dfs==DFS_ESUCCESS?dfs_rom_size("pi_blob.bin"):0;
    uint32_t offset=(UINT32_C(0x10000)-(base&UINT32_C(0xffff)))&UINT32_C(0xffff);
    if(!base||size<(int)(offset+16384u)){
        t64_hwtelemetry_logf("STATUS,grouped_rsp_compute_pi,failed_asset\n");
        return false;
    }
    uint32_t source=base+offset;
    uint8_t *storage=(uint8_t *)malloc_uncached(16384u+16u);
    if(!storage){
        t64_hwtelemetry_logf("STATUS,grouped_rsp_compute_pi,failed_alloc\n");
        return false;
    }
    uint8_t *buf=storage+8u;
    for(uint32_t i=0;i<RSP_VECTORS*4u;i++)
        initial_vectors[i]=((int32_t)(i%19u)-9)*0.0625f;
    floats_to_vectors(input_slots,initial_vectors,RSP_VECTORS*4u);
    floats_to_vectors(matrix_slots[0].c,matrix_values,16u);
    bool oracle_ok=rsp_matches_one_cpu_transform()!=0u;
    t64_hwtelemetry_logf(
        "T64BENCH,GROUP_RSP_COMPUTE_ORACLE,passed=%u,kernel=q16_matvec,"
        "actual_INT4_decoder_compute=0\n",oracle_ok?1u:0u);
    if(!oracle_ok){
        free_uncached(storage);
        t64_hwtelemetry_logf("STATUS,grouped_rsp_compute_pi,failed_oracle\n");
        return false;
    }
    rspq_block_t *load=make_state_load_block();
    rspq_block_t *compute=make_transform_block(64u);
    bool ok=true;
    for(uint32_t sample=0;sample<5u;sample++){
        rspq_block_run(load);rspq_wait();
        memset(storage,0xa5,8u);
        memset(buf+16384u,0xa5,8u);
        uint32_t start=TICKS_READ();
        dma_read_async(buf,source,16384u);dma_wait();
        uint32_t pi_only=TICKS_READ()-start;
        uint32_t reference=sample_signature(buf,16384u);
        rspq_block_run(load);rspq_wait();
        start=TICKS_READ();
        rspq_block_run(compute);rspq_wait();
        uint32_t rsp_only=TICKS_READ()-start;
        rspq_block_run(load);rspq_wait();
        memset(buf,0,16384u);
        start=TICKS_READ();
        dma_read_async(buf,source,16384u);
        rspq_block_run(compute);
        rspq_wait();
        uint32_t rsp_drain=TICKS_READ()-start;
        uint32_t tail_start=TICKS_READ();
        dma_wait();
        uint32_t pi_tail=TICKS_READ()-tail_start;
        uint32_t combined=TICKS_READ()-start;
        bool guard_ok=true;
        for(uint32_t i=0;i<8u;i++)
            if(storage[i]!=0xa5u||buf[16384u+i]!=0xa5u)guard_ok=false;
        uint32_t signature=sample_signature(buf,16384u);
        bool match=guard_ok && signature==reference;
        ok &= match && pi_only>0u && rsp_only>0u && combined>0u;
        t64_hwtelemetry_logf(
            "T64BENCH,GROUP_RSP_COMPUTE_PI,sample=%u,pi_bytes=16384,"
            "rsp_q16_transforms=%u,pi_only_ticks=%u,rsp_only_ticks=%u,"
            "concurrent_ticks=%u,rsp_drain_ticks=%u,pi_tail_ticks=%u,"
            "source_sig=%08" PRIx32 ",concurrent_sig=%08" PRIx32
            ",guard_ok=%u,match=%u\n",
            sample,(uint32_t)(64u*RSP_SLOTS),pi_only,rsp_only,
            combined,rsp_drain,pi_tail,reference,signature,
            guard_ok?1u:0u,match?1u:0u);
    }
    rspq_block_free(compute);
    rspq_block_free(load);
    free_uncached(storage);
    t64_hwtelemetry_logf("STATUS,grouped_rsp_compute_pi,%s\n",ok?"passed":"failed");
    return ok;
}
#endif

static __attribute__((noinline)) uint32_t cpu_cached_alu_loop(uint32_t iterations)
{
    uint32_t a = 0x12345678u;
    uint32_t b = 0x9ABCDEF0u;
    for (uint32_t i = 0; i < iterations; ++i) {
        a = (a ^ (i * 0x9E3779B1u)) + b;
        b = (b << 5) | (b >> 27);
        b ^= a;
    }
    return a ^ b;
}

static __attribute__((noinline)) uint32_t cpu_cached_load_loop(
    const uint32_t *buffer, uint32_t words, uint32_t passes)
{
    uint32_t sum = 2166136261u;
    for (uint32_t p = 0; p < passes; ++p) {
        for (uint32_t i = 0; i < words; ++i) {
            sum = (sum ^ buffer[i]) * 16777619u + i;
        }
    }
    return sum;
}

static inline uint32_t run_cpu_workload(
    const cpu_pi_contention_level_t *level,
    const uint32_t *cached_load_buf,
    volatile uint32_t *uncached_stream_buf)
{
    switch (level->workload) {
    case CPU_PI_WORKLOAD_ALU:
        return cpu_cached_alu_loop(level->param);
    case CPU_PI_WORKLOAD_CACHED_LOAD:
        return cpu_cached_load_loop(cached_load_buf, 1024u, level->param);
    case CPU_PI_WORKLOAD_UNCACHED_STREAM:
        return cpu_uncached_rdram_stream(uncached_stream_buf, level->param);
    default:
        return 0;
    }
}

static bool benchmark_cpu_pi_contention(void)
{
    int ret = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base = ret == DFS_ESUCCESS ? dfs_rom_addr("pi_blob.bin") : 0u;
    int asset_size = ret == DFS_ESUCCESS ? dfs_rom_size("pi_blob.bin") : 0;
    if (!base || asset_size < (int)CPU_PI_CONTENTION_MAX_BYTES) {
        t64_hwtelemetry_logf(
            "CPU_PI_CONTENTION,status=asset_missing,dfs=%d,base=%08" PRIx32
            ",bytes=%d\n", ret, base, asset_size);
        return false;
    }

    uint32_t source_offset =
        (UINT32_C(0x10000) - (base & UINT32_C(0xFFFF))) & UINT32_C(0xFFFF);
    if (source_offset + CPU_PI_CONTENTION_MAX_BYTES > (uint32_t)asset_size) {
        t64_hwtelemetry_logf(
            "CPU_PI_CONTENTION,status=no_64k_safe_source,base=%08" PRIx32
            ",asset_bytes=%d,required_offset=%" PRIu32 ",required_bytes=%u\n",
            base, asset_size, source_offset, (unsigned)CPU_PI_CONTENTION_MAX_BYTES);
        return false;
    }
    uint32_t source = base + source_offset;

    uint8_t *pi_storage = malloc_uncached(CPU_PI_CONTENTION_MAX_BYTES + 16u);
    uint8_t *pi_buffer = pi_storage ? pi_storage + 8u : NULL;
    volatile uint32_t *uncached_stream_buffer =
        malloc_uncached(32768u * sizeof(uint32_t));
    uint32_t *cached_load_buffer = malloc(1024u * sizeof(uint32_t));

    if (!pi_buffer || (((uintptr_t)pi_buffer) & 7u) != 0u ||
        !uncached_stream_buffer || !cached_load_buffer) {
        t64_hwtelemetry_logf(
            "CPU_PI_CONTENTION,status=allocation_failed,pi_bytes=%u\n",
            (unsigned)CPU_PI_CONTENTION_MAX_BYTES);
        if (pi_storage)
            free_uncached(pi_storage);
        if (uncached_stream_buffer)
            free_uncached((void *)uncached_stream_buffer);
        if (cached_load_buffer)
            free(cached_load_buffer);
        return false;
    }

    for (uint32_t i = 0; i < 1024u; ++i)
        cached_load_buffer[i] = i * 0x85EBCA6Bu + 0xC2B2AE35u;
    for (uint32_t i = 0; i < 32768u; ++i)
        uncached_stream_buffer[i] = i * 0x85EBCA6Bu + 0xC2B2AE35u;

    cpu_cached_alu_loop(100u);
    cpu_cached_load_loop(cached_load_buffer, 1024u, 2u);

    bool ok = true;
    t64_hwtelemetry_logf(
        "CPU_PI_CONTENTION_SETUP,source=%08" PRIx32
        ",source_offset=%" PRIu32 ",source_window_remaining=%" PRIu32
        ",buffer_alignment=%" PRIu32 ",levels=%" PRIu32 ",samples=%" PRIu32 "\n",
        source, source_offset, UINT32_C(0x10000) - (source & UINT32_C(0xFFFF)),
        (uint32_t)((uintptr_t)pi_buffer & 7u),
        CPU_PI_CONTENTION_LEVELS, CPU_PI_CONTENTION_SAMPLES);

    for (uint32_t level = 0; level < CPU_PI_CONTENTION_LEVELS; ++level) {
        const cpu_pi_contention_level_t *lvl = &cpu_pi_contention_levels[level];
        const uint32_t pi_bytes = lvl->pi_bytes;

        memset(pi_buffer - 8, 0xA5, 8u);
        memset(pi_buffer + pi_bytes, 0xA5, 8u);
        dma_read(pi_buffer, source, pi_bytes);

        for (uint32_t sample = 0; sample < CPU_PI_CONTENTION_SAMPLES; ++sample) {
            /* 1. CPU-only baseline */
            uint32_t start = TICKS_READ();
            uint32_t checksum = run_cpu_workload(
                lvl, cached_load_buffer, uncached_stream_buffer);
            uint32_t cpu_ticks = TICKS_READ() - start;
            dot_sink = (int32_t)checksum;
            t64_hwtelemetry_logf(
                "CPU_PI_CONTENTION,mode=cpu_only,level=%" PRIu32
                ",cpu_workload=%s,cpu_feature_kind=%s,cpu_feature_value=%" PRIu32
                ",pi_bytes=%" PRIu32 ",sample=%" PRIu32
                ",cpu_ticks=%" PRIu32 ",wall_ticks=%" PRIu32 "\n",
                level, lvl->workload_name, lvl->feature_kind, lvl->feature_value,
                pi_bytes, sample, cpu_ticks, cpu_ticks);

            /* 2. PI-only baseline */
            memset(pi_buffer - 8, 0xA5, 8u);
            memset(pi_buffer + pi_bytes, 0xA5, 8u);
            start = TICKS_READ();
            dma_read_async(pi_buffer, source, pi_bytes);
            dma_wait();
            uint32_t pi_ticks = TICKS_READ() - start;
            bool guard_ok = true;
            for (uint32_t i = 0; i < 8u; ++i) {
                if (pi_buffer[-8 + (int32_t)i] != 0xA5u ||
                    pi_buffer[pi_bytes + i] != 0xA5u)
                    guard_ok = false;
            }
            ok &= guard_ok;
            uint32_t signature = sample_signature(pi_buffer, pi_bytes);
            t64_hwtelemetry_logf(
                "CPU_PI_CONTENTION,mode=pi_only,level=%" PRIu32
                ",cpu_workload=%s,cpu_feature_kind=%s,cpu_feature_value=%" PRIu32
                ",pi_bytes=%" PRIu32 ",sample=%" PRIu32
                ",pi_ticks=%" PRIu32 ",wall_ticks=%" PRIu32
                ",signature=%08" PRIx32 ",guard_ok=%u,source=%08" PRIx32 "\n",
                level, lvl->workload_name, lvl->feature_kind, lvl->feature_value,
                pi_bytes, sample, pi_ticks, pi_ticks,
                signature, (unsigned)guard_ok, source);

            /* 3. Overlapped CPU + PI DMA */
            memset(pi_buffer - 8, 0xA5, 8u);
            memset(pi_buffer + pi_bytes, 0xA5, 8u);
            uint32_t wall_start = TICKS_READ();
            dma_read_async(pi_buffer, source, pi_bytes);
            uint32_t cpu_start = TICKS_READ();
            checksum = run_cpu_workload(
                lvl, cached_load_buffer, uncached_stream_buffer);
            cpu_ticks = TICKS_READ() - cpu_start;
            dot_sink = (int32_t)checksum;
            uint32_t tail_start = TICKS_READ();
            dma_wait();
            uint32_t pi_tail_wait_ticks = TICKS_READ() - tail_start;
            uint32_t wall_ticks = TICKS_READ() - wall_start;
            pi_ticks = wall_ticks;
            bool combined_guard_ok = true;
            for (uint32_t i = 0; i < 8u; ++i) {
                if (pi_buffer[-8 + (int32_t)i] != 0xA5u ||
                    pi_buffer[pi_bytes + i] != 0xA5u)
                    combined_guard_ok = false;
            }
            ok &= combined_guard_ok;
            signature = sample_signature(pi_buffer, pi_bytes);
            t64_hwtelemetry_logf(
                "CPU_PI_CONTENTION,mode=cpu_plus_pi,level=%" PRIu32
                ",cpu_workload=%s,cpu_feature_kind=%s,cpu_feature_value=%" PRIu32
                ",pi_bytes=%" PRIu32 ",sample=%" PRIu32
                ",cpu_ticks=%" PRIu32 ",pi_ticks=%" PRIu32
                ",pi_tail_wait_ticks=%" PRIu32 ",wall_ticks=%" PRIu32
                ",signature=%08" PRIx32 ",guard_ok=%u,source=%08" PRIx32 "\n",
                level, lvl->workload_name, lvl->feature_kind, lvl->feature_value,
                pi_bytes, sample, cpu_ticks, pi_ticks,
                pi_tail_wait_ticks, wall_ticks,
                signature, (unsigned)combined_guard_ok, source);
        }
    }

    free_uncached(pi_storage);
    free_uncached((void *)uncached_stream_buffer);
    free(cached_load_buffer);
    return ok;
}

#if T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_COST_PRIMITIVES
static const char *t64_cost_primitive_scope_name(void)
{
    switch (T64_COST_PRIMITIVE_SCOPE) {
        case T64_COST_SCOPE_ALL: return "all";
        case T64_COST_SCOPE_PI_SMALL: return "pi_small";
        case T64_COST_SCOPE_PI_LARGE: return "pi_large";
        case T64_COST_SCOPE_SP_IN: return "sp_in";
        case T64_COST_SCOPE_SP_OUT: return "sp_out";
        case T64_COST_SCOPE_CPU_RSP: return "cpu_rsp";
        case T64_COST_SCOPE_RSP_COMPUTE: return "rsp_compute";
        default: return "invalid";
    }
}

#ifndef T64_COST_PI_MATCHED_SOURCE_MOD64K
#define T64_COST_PI_MATCHED_SOURCE_MOD64K -1
#endif
#if T64_COST_PI_MATCHED_SOURCE_MOD64K >= 0 && (T64_COST_PI_MATCHED_SOURCE_MOD64K >= 65536 || (T64_COST_PI_MATCHED_SOURCE_MOD64K & 7))
#error "Matched PI source must be 8-byte aligned and below 65536"
#endif
#define T64_COST_SAMPLES 3u
#define T64_COST_MAX_ROWS 64u

#if T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_RSP_COMPUTE
enum {
    T64_U05_STEP_BEFORE_VEC_INIT = 1,
    T64_U05_STEP_AFTER_VEC_INIT = 2,
    T64_U05_STEP_AFTER_ALLOC = 3,
    T64_U05_STEP_BEFORE_PROD_INIT = 4,
    T64_U05_STEP_AFTER_PROD_INIT = 5,
    T64_U05_STEP_BEFORE_PROBE_INIT = 6,
    T64_U05_STEP_AFTER_PROBE_INIT = 7,
    T64_U05_STEP_BEFORE_REF_SUBMIT = 8,
    T64_U05_STEP_AFTER_REF_SUBMIT = 9,
    T64_U05_STEP_AFTER_REF_WAIT = 10,
    T64_U05_STEP_BEFORE_PRELOAD_SUBMIT = 11,
    T64_U05_STEP_AFTER_PRELOAD_SUBMIT = 12,
    T64_U05_STEP_AFTER_PRELOAD_WAIT = 13,
    T64_U05_STEP_BEFORE_COMPUTE_SUBMIT = 14,
    T64_U05_STEP_AFTER_COMPUTE_SUBMIT = 15,
    T64_U05_STEP_AFTER_COMPUTE_WAIT = 16,
    T64_U05_STEP_BEFORE_STORE_SUBMIT = 17,
    T64_U05_STEP_AFTER_STORE_SUBMIT = 18,
    T64_U05_STEP_AFTER_STORE_WAIT = 19,
    T64_U05_STEP_AFTER_ROW_LOG = 20,
};

static void t64_u05_rsp_checkpoint(uint32_t step, uint32_t repeat_index,
    uint32_t sample)
{
#if T64_U05_RSP_DIAGNOSTICS
    uint32_t detail = ((repeat_index & 0xFFFFu) << 16) | (sample & 0xFFFFu);
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_RSP_PROBE, step, 20u, detail);
#else
    (void)step;
    (void)repeat_index;
    (void)sample;
#endif
}
#endif

#define T64_COST_MAX_GEMV_ROWS 768u
#define T64_COST_FALCON_ROWS 768u
#define T64_COST_MAX_GROUPS 8u
#define T64_COST_MAX_SLOTS 64u
#define T64_COST_FALCON_GROUP_DOT_BYTES 24576u

static bool t64_log_cost_primitive(const char *event_kind,
    const char *feature_kind, uint32_t feature_value,
    const char *duration_semantics, const char *work_boundary,
    uint32_t start_counter, uint32_t issue_counter, uint32_t end_counter,
    uint32_t sample, const char *kernel_id, const char *extra_fields)
{
    uint32_t lower_ticks = end_counter - issue_counter;
    uint32_t upper_ticks = end_counter - start_counter;
    if (feature_value == 0u || lower_ticks == 0u || upper_ticks < lower_ticks)
        return false;

    const char *extra = extra_fields ? extra_fields : "";
    if (kernel_id) {
        t64_hwtelemetry_logf(
            "T64BENCH,COST_PRIMITIVE,event_kind=%s,feature_kind=%s,"
            "feature_value=%" PRIu32 ",duration_semantics=%s,work_boundary=%s,"
            "duration_lower_ticks=%" PRIu32 ",duration_upper_ticks=%" PRIu32
            ",raw_start_counter=%" PRIu32 ",raw_issue_counter=%" PRIu32
            ",raw_end_counter=%" PRIu32 ",sample=%" PRIu32 ",kernel_id=%s%s\n",
            event_kind, feature_kind, feature_value, duration_semantics,
            work_boundary, lower_ticks, upper_ticks, start_counter, issue_counter,
            end_counter, sample, kernel_id, extra);
    } else {
        t64_hwtelemetry_logf(
            "T64BENCH,COST_PRIMITIVE,event_kind=%s,feature_kind=%s,"
            "feature_value=%" PRIu32 ",duration_semantics=%s,work_boundary=%s,"
            "duration_lower_ticks=%" PRIu32 ",duration_upper_ticks=%" PRIu32
            ",raw_start_counter=%" PRIu32 ",raw_issue_counter=%" PRIu32
            ",raw_end_counter=%" PRIu32 ",sample=%" PRIu32 "%s\n",
            event_kind, feature_kind, feature_value, duration_semantics,
            work_boundary, lower_ticks, upper_ticks, start_counter, issue_counter,
            end_counter, sample, extra);
    }
    return true;
}

static rspq_block_t *t64_cost_make_load_block(vec_slot_t *source,
    uint32_t slots)
{
    rspq_block_begin();
    vec_load(0, source, slots);
    return rspq_block_end();
}

static rspq_block_t *t64_cost_make_store_block(vec_slot_t *destination,
    uint32_t slots)
{
    rspq_block_begin();
    vec_store(destination, 0, slots);
    return rspq_block_end();
}

static uint16_t t64_cost_float_to_bf16(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
}

static float t64_cost_bf16_to_float(uint16_t value)
{
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static void t64_cost_affine_epilogue_runtime_default(
    const uint32_t *meta, const uint16_t *dg_base, const int32_t *group_sums,
    float activation_scale, uint32_t rows, uint32_t groups, float *output)
{
    for (uint32_t row0 = 0; row0 < rows; row0 += 32u) {
        float acc[32];
        for (uint32_t i = 0; i < 32u; ++i) acc[i] = 0.0f;
        for (uint32_t group = 0; group < groups; ++group) {
            const uint32_t *mg = meta + (size_t)group * rows + row0;
            const uint16_t *dg = dg_base + (size_t)group * rows * 2u
                + (size_t)(row0 >> 3) * 16u;
            const float group_sum = (float)group_sums[group];
            for (uint32_t i = 0; i < 32u; i += 8u) {
                for (uint32_t lane = 0; lane < 8u; ++lane) {
                    int32_t dot = (int32_t)(
                        ((uint32_t)dg[8u + lane] << 16) | dg[lane]
                    );
                    uint32_t word = mg[i + lane];
                    float scale = t64_cost_bf16_to_float((uint16_t)(word >> 16));
                    float bias = t64_cost_bf16_to_float((uint16_t)word);
                    acc[i + lane] += scale * (float)dot + bias * group_sum;
                }
                dg += 16u;
            }
        }
        for (uint32_t i = 0; i < 32u; ++i)
            output[row0 + i] = acc[i] * activation_scale;
    }
}

static void t64_cost_pi_reference_non_crossing_64k(uint8_t *reference,
    uint32_t source, uint32_t bytes)
{
    uint32_t copied = 0u;
    while (copied < bytes) {
        uint32_t address = source + copied;
        uint32_t window_remaining = 0x10000u - (address & 0xFFFFu);
        uint32_t chunk = bytes - copied;
        if (chunk > window_remaining)
            chunk = window_remaining;
        dma_read(reference + copied, address, chunk);
        copied += chunk;
    }
}

static bool t64_cost_pi_slab_fetch(uint8_t *buffer,
    const uint8_t *reference, uint32_t bytes, uint32_t source, uint32_t sample,
    uint32_t rdram_mod16)
{
    uint32_t copied = 0u;
    uint32_t chunks = 0u;
    uint32_t start = 0u;
    uint32_t issue = 0u;
    uint32_t end = 0u;
    while (copied < bytes) {
        while (T64_BENCH_PI_STATUS & 3u) { }
        uint32_t address = source + copied;
        uint32_t window_remaining = 0x10000u - (address & 0xFFFFu);
        uint32_t chunk = bytes - copied;
        if (chunk > window_remaining)
            chunk = window_remaining;
        if (copied == 0u)
            start = TICKS_READ();
        T64_BENCH_PI_DRAM_REG =
            PhysicalAddr(buffer + copied) & UINT32_C(0x1FFFFFFF);
        T64_BENCH_PI_CART_REG = address & UINT32_C(0x1FFFFFFF);
        T64_BENCH_PI_WR_LEN_REG = chunk - 1u;
        uint32_t chunk_issue = TICKS_READ();
        if (copied == 0u)
            issue = chunk_issue;
        while (T64_BENCH_PI_STATUS & 3u) { }
        end = TICKS_READ();
        copied += chunk;
        ++chunks;
    }

    uint32_t observed_signature = sample_signature(buffer, bytes);
    uint32_t expected_signature = sample_signature(reference, bytes);
    bool guards_ok = true;
    for (uint32_t i = 0; i < 8u; ++i) {
        if (buffer[-8 + (int32_t)i] != 0xA5u || buffer[bytes + i] != 0xA5u)
            guards_ok = false;
    }
    bool match = observed_signature == expected_signature &&
        memcmp(buffer, reference, bytes) == 0 && guards_ok;
    dot_sink = (int32_t)observed_signature;
    uint32_t observed_rdram_mod16 = PhysicalAddr(buffer) & 15u;
    bool alignment_ok = observed_rdram_mod16 == rdram_mod16;
    t64_hwtelemetry_logf(
        "T64BENCH,COST_PRIMITIVE_VERIFY,event_kind=PI_SLAB_FETCH,"
        "feature_value=%" PRIu32 ",sample=%" PRIu32
        ",rdram_mod_16=%" PRIu32
        ",expected_signature=%08" PRIx32
        ",observed_signature=%08" PRIx32
        ",chunk_count=%" PRIu32 ",guard_ok=%u,match=%u\n",
        bytes, sample, observed_rdram_mod16, expected_signature, observed_signature,
        chunks, (unsigned)guards_ok, (unsigned)(match && alignment_ok));
    if (!match || !alignment_ok)
        return false;

    char dimensions[128];
    snprintf(dimensions, sizeof(dimensions),
        ",rdram_mod_16=%u,source_mod_8=%u,source_mod_64k=%u",
        (unsigned)observed_rdram_mod16, (unsigned)(source & 7u),
        (unsigned)(source & 0xFFFFu));
    return t64_log_cost_primitive("PI_SLAB_FETCH", "bytes", bytes,
        "pi_chunk_sequence_issue_to_observed_completion", "pi_dma_to_rdram",
        start, issue, end, sample, NULL, dimensions);
}

static bool benchmark_cost_primitives(void)
{
    static const uint32_t pi_sizes[] = {
        8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u,
        16u * 1024u, 64u * 1024u, 221184u, 256u * 1024u,
    };
    static const uint32_t pi_rdram_mod16[] = {0u, 8u};
    static const uint32_t sp_slot_sizes[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u};
    static const uint32_t sp_rdram_mod16[] = {0u, 8u};
    static const uint32_t quant_sizes[] = {64u, 256u, 512u};
    static const uint32_t row_sizes[] = {32u, 64u, 128u, 256u, 768u};
    static const float quant_source[256] = {
        0.125f, -0.25f, 0.375f, -0.5f, 0.625f, -0.75f, 0.875f, -1.0f,
        0.1875f, -0.3125f, 0.4375f, -0.5625f, 0.6875f, -0.8125f, 0.9375f, -1.0625f,
    };
    bool ok = true;
    const bool run_pi =
        T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_ALL ||
        T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_PI_SMALL ||
        T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_PI_LARGE;
    const bool run_cpu_rsp =
        T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_ALL ||
        T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_CPU_RSP;
    const bool run_sp_in =
        T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_ALL ||
        T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_SP_IN;
    const bool run_sp_out =
        T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_ALL ||
        T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_SP_OUT;
    if (run_pi) {
    int dfs_status = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t pi_base = dfs_status == DFS_ESUCCESS ? dfs_rom_addr("pi_blob.bin") : 0u;
    int pi_asset_size = dfs_status == DFS_ESUCCESS ? dfs_rom_size("pi_blob.bin") : 0;
#if T64_COST_PI_MATCHED_SOURCE_MOD64K >= 0
    /* Normalize the on-cart source address across both measured ROMs.
     * Advance within the same 4 MiB DFS asset, never outside it. */
    uint32_t desired = (uint32_t)T64_COST_PI_MATCHED_SOURCE_MOD64K;
    uint32_t offset = (desired - (pi_base & 0xFFFFu)) & 0xFFFFu;
    if (pi_asset_size < 0 || (uint32_t)pi_asset_size < offset + 256u * 1024u) {
        t64_hwtelemetry_logf("ERROR,pi_matched_source_out_of_asset\n");
        return false;
    }
    pi_base += offset;
    pi_asset_size -= (int)offset;
    t64_hwtelemetry_logf("T64BENCH,PI_MATCHED_SOURCE,mod64k=%u,offset=%u\n",
                         (unsigned)(pi_base & 0xFFFFu), (unsigned)offset);
#endif
    const uint32_t pi_size_count =
        (uint32_t)(sizeof(pi_sizes) / sizeof(pi_sizes[0]));
    const uint32_t pi_max_bytes = pi_sizes[pi_size_count - 1u];
    uint8_t *pi_allocation = malloc_uncached(pi_max_bytes + 48u);
    uintptr_t pi_aligned = pi_allocation
        ? (((uintptr_t)pi_allocation + 8u + 15u) & ~(uintptr_t)15u)
        : 0u;
    uint8_t *pi_reference = malloc_uncached(pi_max_bytes);
    if (!pi_base || pi_asset_size < (int)pi_max_bytes ||
        !pi_allocation || !pi_aligned || !pi_reference) {
        t64_hwtelemetry_logf(
            "T64BENCH,COST_PRIMITIVE_SETUP,event=PI_SLAB_FETCH,status=failed,"
            "dfs=%d,base=%08" PRIx32 ",asset_bytes=%d,required_bytes=%" PRIu32 "\n",
            dfs_status, pi_base, pi_asset_size, pi_max_bytes);
        ok = false;
    } else {
        for (uint32_t size_index = 0; size_index < pi_size_count; ++size_index) {
            uint32_t bytes = pi_sizes[size_index];
            if (T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_PI_SMALL &&
                    bytes > 2048u)
                continue;
            if (T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_PI_LARGE &&
                    bytes <= 2048u)
                continue;
            t64_cost_pi_reference_non_crossing_64k(
                pi_reference, pi_base, bytes);
            for (uint32_t align_index = 0;
                    align_index < sizeof(pi_rdram_mod16) / sizeof(pi_rdram_mod16[0]);
                    ++align_index) {
                uint32_t requested_mod16 = pi_rdram_mod16[align_index];
                uint8_t *pi_buffer = (uint8_t *)(pi_aligned + requested_mod16);
                for (uint32_t sample = 0; sample < T64_COST_SAMPLES; ++sample) {
                    memset(pi_buffer - 8, 0xA5, 8u);
                    memset(pi_buffer + bytes, 0xA5, 8u);
                    ok &= t64_cost_pi_slab_fetch(
                        pi_buffer, pi_reference, bytes, pi_base, sample,
                        requested_mod16);
                }
            }
        }
    }
    free_uncached(pi_reference);
    free_uncached(pi_allocation);
    }

    float *source = NULL;
    int16_t *quantized = NULL;
    int32_t *group_sums = NULL;
    float *activation_scale_slot = NULL;
    if (run_cpu_rsp) {
    /* Match the default Falcon runtime ownership: FP32 source/group sums are
     * cached CPU memory, while the RSP-consumed activation codes are uncached. */
    source = memalign(16u, sizeof(float) * 512u);
    quantized = malloc_uncached(sizeof(int16_t) * 512u);
    group_sums = memalign(16u, sizeof(int32_t) * 8u);
    activation_scale_slot = memalign(16u, sizeof(float));
    if (!source || !quantized || !group_sums || !activation_scale_slot) {
        t64_hwtelemetry_logf(
            "T64BENCH,COST_PRIMITIVE_SETUP,event=CPU_ACTIVATION_QUANTIZATION,"
            "status=allocation_failed\n");
        ok = false;
    } else {
        for (uint32_t i = 0; i < 512u; ++i)
            source[i] = quant_source[i & 15u] * (float)((i % 3u) + 1u);
        for (uint32_t size_index = 0; size_index < (uint32_t)(sizeof(quant_sizes) / sizeof(quant_sizes[0])); ++size_index) {
            uint32_t count = quant_sizes[size_index];
            uint32_t groups = count / 64u;
            uint32_t feature_bytes = count * 6u + groups * sizeof(int32_t);
            for (uint32_t sample = 0; sample < T64_COST_SAMPLES; ++sample) {
                float max_abs = 0.0f;
                uint32_t start = TICKS_READ();
                for (uint32_t i = 0; i < count; ++i) {
                    float magnitude = fabsf(source[i]);
                    if (magnitude > max_abs)
                        max_abs = magnitude;
                }
                float scale = max_abs == 0.0f ? 1.0f : max_abs / 32767.0f;
                float inverse = 1.0f / scale;
                for (uint32_t group = 0; group < groups; ++group) {
                    int32_t sum = 0;
                    for (uint32_t column = 0; column < 64u; ++column) {
                        uint32_t index = group * 64u + column;
                        long rounded = lrintf(source[index] * inverse);
                        if (rounded > 32767) rounded = 32767;
                        if (rounded < -32767) rounded = -32767;
                        quantized[index] = (int16_t)rounded;
                        sum += (int32_t)rounded;
                    }
                    group_sums[group] = sum;
                }
                activation_scale_slot[0] = scale;
                uint32_t end = TICKS_READ();
                dot_sink = group_sums[groups - 1u] ^
                    (int32_t)quantized[(sample * 67u) % count];
                ok &= t64_log_cost_primitive(
                    "CPU_ACTIVATION_QUANTIZATION", "bytes_rw", feature_bytes,
                    "cpu_elapsed", "cpu_quantize_and_group_sum",
                    start, start, end, sample, NULL, NULL);
            }
        }
    }
    }

    if (run_sp_in || run_sp_out) {
    const uint32_t dma_allocation_bytes =
        sizeof(vec_slot_t) * T64_COST_MAX_SLOTS + 16u;
    uint8_t *dma_source_allocation = malloc_uncached(dma_allocation_bytes);
    uint8_t *dma_destination_allocation = malloc_uncached(dma_allocation_bytes);
    if (!dma_source_allocation || !dma_destination_allocation) {
        t64_hwtelemetry_logf(
            "T64BENCH,COST_PRIMITIVE_SETUP,event=SP_DMA,status=allocation_failed\n");
        ok = false;
    } else {
        memset(dma_source_allocation, 0x5A, dma_allocation_bytes);
        memset(dma_destination_allocation, 0x00, dma_allocation_bytes);
        uintptr_t source_aligned =
            ((uintptr_t)dma_source_allocation + 15u) & ~(uintptr_t)15u;
        uintptr_t destination_aligned =
            ((uintptr_t)dma_destination_allocation + 15u) & ~(uintptr_t)15u;
        for (uint32_t event_index = 0; event_index < 3u; ++event_index) {
            if (event_index < 2u && !run_sp_in)
                continue;
            if (event_index == 2u && !run_sp_out)
                continue;
            const char *event_kind = event_index == 0u ?
                "SP_DMA_ACTIVATION_TO_DMEM" : (event_index == 1u ?
                "SP_DMA_WEIGHT_TO_DMEM" : "SP_DMA_GROUP_DOT_TO_RDRAM");
            for (uint32_t size_index = 0;
                    size_index < sizeof(sp_slot_sizes) / sizeof(sp_slot_sizes[0]);
                    ++size_index) {
                uint32_t slots = sp_slot_sizes[size_index];
                uint32_t bytes = slots * sizeof(vec_slot_t);
                for (uint32_t align_index = 0;
                        align_index < sizeof(sp_rdram_mod16) / sizeof(sp_rdram_mod16[0]);
                        ++align_index) {
                    uint32_t requested_mod16 = sp_rdram_mod16[align_index];
                    vec_slot_t *dma_source = (vec_slot_t *)(
                        source_aligned + (event_index == 2u ? 0u : requested_mod16));
                    vec_slot_t *dma_destination = (vec_slot_t *)(
                        destination_aligned + (event_index == 2u ? requested_mod16 : 0u));
                    uintptr_t measured_address = event_index == 2u
                        ? (uintptr_t)dma_destination : (uintptr_t)dma_source;
                    uint32_t measured_mod16 = PhysicalAddr((void *)measured_address) & 15u;
                    if (measured_mod16 != requested_mod16) {
                        t64_hwtelemetry_logf(
                            "T64BENCH,COST_PRIMITIVE_SETUP,event=%s,"
                            "status=alignment_failed,requested_mod16=%u,observed_mod16=%u\n",
                            event_kind, (unsigned)requested_mod16,
                            (unsigned)measured_mod16);
                        ok = false;
                        continue;
                    }
                    rspq_block_t *block = event_index == 2u ?
                        t64_cost_make_store_block(dma_destination, slots) :
                        t64_cost_make_load_block(dma_source, slots);
                    if (!block) {
                        ok = false;
                        continue;
                    }
                    rspq_block_run(block);
                    rspq_wait();
                    char dimensions[96];
                    snprintf(dimensions, sizeof(dimensions),
                        ",rdram_mod_16=%u,rsp_dmem_mod_16=0",
                        (unsigned)measured_mod16);
                    for (uint32_t sample = 0; sample < T64_COST_SAMPLES; ++sample) {
                        uint32_t start = TICKS_READ();
                        rspq_block_run(block);
                        uint32_t issue = TICKS_READ();
                        rspq_wait();
                        uint32_t end = TICKS_READ();
                        /* Diagnostic: keep the first consumer one instruction after MFC0 Count. */
                        __asm__ volatile("nop" ::: "memory");
                        ok &= t64_log_cost_primitive(event_kind, "bytes", bytes,
                            "sp_dma_issue_to_completion", "sp_dma_transfer",
                            start, issue, end, sample, NULL, dimensions);
                    }
                    rspq_block_free(block);
                }
            }
        }
    }
    free_uncached(dma_source_allocation);
    free_uncached(dma_destination_allocation);
    }

#if T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_RSP_COMPUTE
    {
        static const uint32_t probe_repeats[] = {1u, 2u, 4u, 8u, 24u};
        uint8_t *weights = malloc_uncached(32u * 32u);
        int16_t *activation = malloc_uncached(sizeof(int16_t) * 64u);
        uint16_t *reference = memalign(16u, sizeof(uint16_t) * 32u * 2u);
        uint16_t *probe_output = memalign(16u, sizeof(uint16_t) * 32u * 2u);
        if (!weights || !activation || !reference || !probe_output ||
                (((uintptr_t)reference | (uintptr_t)probe_output) & 15u) != 0u) {
            t64_hwtelemetry_logf(
                "T64BENCH,COST_PRIMITIVE_SETUP,event=RSP_GEMV_CHUNK,"
                "status=allocation_failed,scope=rsp_compute\n");
            ok = false;
        } else {
            t64_u05_rsp_checkpoint(T64_U05_STEP_AFTER_ALLOC, 0u, 0u);
            t64_u05_rsp_checkpoint(T64_U05_STEP_BEFORE_PROD_INIT, 0u, 0u);
            gemv_i4v_init();
            t64_u05_rsp_checkpoint(T64_U05_STEP_AFTER_PROD_INIT, 0u, 0u);
            t64_u05_rsp_checkpoint(T64_U05_STEP_BEFORE_PROBE_INIT, 0u, 0u);
            gemv_i4v_probe_init();
            t64_u05_rsp_checkpoint(T64_U05_STEP_AFTER_PROBE_INIT, 0u, 0u);
            for (uint32_t i = 0; i < 64u; ++i)
                activation[i] = (int16_t)((int32_t)(i * 29u % 255u) - 127);
            for (uint32_t i = 0; i < 32u * 32u; ++i)
                weights[i] = (uint8_t)(i * 13u + 7u);

            for (uint32_t ri = 0;
                    ri < sizeof(probe_repeats) / sizeof(probe_repeats[0]); ++ri) {
                uint32_t repeats = probe_repeats[ri];
                uint32_t macs = repeats * 32u * 64u;
                for (uint32_t sample = 0; sample < T64_COST_SAMPLES; ++sample) {
                    /*
                     * Build the reference with the deployed production kernel.
                     * Probe preload/store are explicitly outside the timed region.
                     */
                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_BEFORE_REF_SUBMIT, ri, sample);
                    gemv_i4v_submit(weights, activation, reference, 32u);
                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_AFTER_REF_SUBMIT, ri, sample);
                    rspq_wait();
                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_AFTER_REF_WAIT, ri, sample);
                    data_cache_hit_invalidate(
                        CachedAddr(reference), sizeof(uint16_t) * 32u * 2u);

                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_BEFORE_PRELOAD_SUBMIT, ri, sample);
                    gemv_i4v_probe_preload(weights, activation);
                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_AFTER_PRELOAD_SUBMIT, ri, sample);
                    rspq_wait();
                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_AFTER_PRELOAD_WAIT, ri, sample);

                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_BEFORE_COMPUTE_SUBMIT, ri, sample);
                    uint32_t start = TICKS_READ();
                    gemv_i4v_probe_compute(repeats);
                    uint32_t issue = TICKS_READ();
                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_AFTER_COMPUTE_SUBMIT, ri, sample);
                    rspq_wait();
                    uint32_t end = TICKS_READ();
                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_AFTER_COMPUTE_WAIT, ri, sample);

                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_BEFORE_STORE_SUBMIT, ri, sample);
                    gemv_i4v_probe_store(probe_output);
                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_AFTER_STORE_SUBMIT, ri, sample);
                    rspq_wait();
                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_AFTER_STORE_WAIT, ri, sample);
                    data_cache_hit_invalidate(
                        CachedAddr(probe_output), sizeof(uint16_t) * 32u * 2u);
                    bool match = memcmp(
                        reference, probe_output, sizeof(uint16_t) * 32u * 2u) == 0;
                    ok &= match;
                    char probe_fields[128];
                    snprintf(probe_fields, sizeof(probe_fields),
                        ",probe_chunk_rows=32,probe_group_columns=64,verify_match=%u",
                        match ? 1u : 0u);
                    ok &= t64_log_cost_primitive(
                        "RSP_GEMV_CHUNK", "macs", macs,
                        "rsp_submit_to_observed_drain",
                        "rsp_vector_dot_compute_only",
                        start, issue, end, sample, T64_COST_KERNEL_ID,
                        probe_fields);
                    t64_u05_rsp_checkpoint(
                        T64_U05_STEP_AFTER_ROW_LOG, ri, sample);
                }
            }
        }
        if (weights) free_uncached(weights);
        if (activation) free_uncached(activation);
        if (reference) free(reference);
        if (probe_output) free(probe_output);
    }

#endif

    if (run_cpu_rsp) {
    uint32_t rows_max = T64_COST_MAX_GEMV_ROWS;
    uint8_t *weights = malloc_uncached(rows_max * 32u);
    int16_t *activation = malloc_uncached(sizeof(int16_t) * 64u);
    /* gemv_i4v writes split lo/hi int32 planes: 4 output bytes per row. */
    uint16_t *output = memalign(16u, sizeof(uint16_t) * rows_max * 2u);
    if (!weights || !activation || !output
            || (((uintptr_t)output) & 15u) != 0u) {
        t64_hwtelemetry_logf(
            "T64BENCH,COST_PRIMITIVE_SETUP,event=RSP_GEMV_CHUNK,"
            "status=allocation_failed\n");
        ok = false;
    } else {
        gemv_i4v_init();
        for (uint32_t i = 0; i < 64u; ++i)
            activation[i] = (int16_t)((int32_t)(i * 29u % 255u) - 127);
        for (uint32_t size_index = 0;
                size_index < sizeof(row_sizes) / sizeof(row_sizes[0]); ++size_index) {
            uint32_t rows = row_sizes[size_index];
            uint32_t bytes = rows * 32u;
            uint32_t output_bytes = rows * sizeof(uint32_t);
            for (uint32_t i = 0; i < bytes; ++i)
                weights[i] = (uint8_t)(i * 13u + 7u);
            memset(output, 0, output_bytes);
            for (uint32_t sample = 0; sample < T64_COST_SAMPLES; ++sample) {
                data_cache_hit_invalidate(CachedAddr(output), output_bytes);
                uint32_t start = TICKS_READ();
                gemv_i4v_submit(weights, activation, output, rows);
                uint32_t issue = TICKS_READ();
                rspq_wait();
                uint32_t end = TICKS_READ();
                ok &= t64_log_cost_primitive("RSP_GEMV_CHUNK", "macs",
                    rows * 64u, "rsp_submit_to_observed_drain",
                    "gemv_command_including_internal_sp_dma", start,
                    issue, end, sample, T64_COST_KERNEL_ID, NULL);

                /* The command is fully drained here. Measure only the production
                 * post-RSP barrier/invalidate boundary, not another GEMV. */
                start = TICKS_READ();
                rspq_wait();
                data_cache_hit_invalidate(CachedAddr(output), output_bytes);
                end = TICKS_READ();
                ok &= t64_log_cost_primitive(
                    "CPU_RSP_WAIT_AND_INVALIDATE", "bytes", output_bytes,
                    "cpu_elapsed", "drained_rsp_wait_plus_invalidate",
                    start, start, end, sample, NULL, NULL);

                uint32_t checksum = 2166136261u;
                for (uint32_t i = 0; i < rows * 2u; ++i)
                    checksum = (checksum ^ output[i]) * 16777619u;
                dot_sink = (int32_t)checksum;
            }
        }
    }

    uint8_t *falcon_group_dots = memalign(16u, T64_COST_FALCON_GROUP_DOT_BYTES);
    if (!falcon_group_dots) {
        t64_hwtelemetry_logf(
            "T64BENCH,COST_PRIMITIVE_SETUP,event=CPU_RSP_WAIT_AND_INVALIDATE,"
            "status=allocation_failed,feature_value=%u\n",
            (unsigned)T64_COST_FALCON_GROUP_DOT_BYTES);
        ok = false;
    } else {
        memset(falcon_group_dots, 0x3C, T64_COST_FALCON_GROUP_DOT_BYTES);
        rspq_wait();
        for (uint32_t sample = 0; sample < T64_COST_SAMPLES; ++sample) {
            uint32_t start = TICKS_READ();
            rspq_wait();
            data_cache_hit_invalidate(
                CachedAddr(falcon_group_dots), T64_COST_FALCON_GROUP_DOT_BYTES);
            uint32_t end = TICKS_READ();
            dot_sink ^= falcon_group_dots[
                (sample * 4096u) % T64_COST_FALCON_GROUP_DOT_BYTES];
            ok &= t64_log_cost_primitive(
                "CPU_RSP_WAIT_AND_INVALIDATE", "bytes",
                T64_COST_FALCON_GROUP_DOT_BYTES, "cpu_elapsed",
                "drained_rsp_wait_plus_invalidate",
                start, start, end, sample, NULL, NULL);
        }
        free(falcon_group_dots);
    }

    const uint32_t falcon_rows = T64_COST_FALCON_ROWS;
    const uint32_t falcon_groups = T64_COST_MAX_GROUPS;
    const uint32_t falcon_elements = falcon_rows * falcon_groups;
    uint16_t *epilogue_dots = memalign(
        16u, sizeof(uint16_t) * falcon_elements * 2u);
    uint32_t *epilogue_meta = memalign(
        16u, sizeof(uint32_t) * falcon_elements);
    int32_t *epilogue_group_sums = memalign(
        16u, sizeof(int32_t) * falcon_groups);
    float *epilogue_output = memalign(16u, sizeof(float) * falcon_rows);
    float *epilogue_reference = memalign(16u, sizeof(float) * falcon_rows);
    if (!activation_scale_slot || !epilogue_dots || !epilogue_meta ||
            !epilogue_group_sums || !epilogue_output || !epilogue_reference) {
        t64_hwtelemetry_logf(
            "T64BENCH,COST_PRIMITIVE_SETUP,event=CPU_AFFINE_EPILOGUE,"
            "status=allocation_failed,rows=%u,groups=%u\n",
            (unsigned)falcon_rows, (unsigned)falcon_groups);
        ok = false;
    } else {
        for (uint32_t group = 0; group < falcon_groups; ++group) {
            epilogue_group_sums[group] = (int32_t)(1536u + group * 97u);
            for (uint32_t row = 0; row < falcon_rows; ++row) {
                uint32_t index = group * falcon_rows + row;
                int32_t dot = (int32_t)((index * 193u) & 0x1FFFFu) - 65536;
                uint32_t block_base = group * falcon_rows * 2u
                    + (row >> 3) * 16u;
                uint32_t lane = row & 7u;
                epilogue_dots[block_base + lane] = (uint16_t)dot;
                epilogue_dots[block_base + 8u + lane] = (uint16_t)((uint32_t)dot >> 16);
                uint16_t scale = t64_cost_float_to_bf16(
                    0.0078125f + (float)((group + row) % 3u) * 0.001953125f);
                uint16_t bias = t64_cost_float_to_bf16(
                    -0.125f + (float)((group + row) % 5u) * 0.03125f);
                epilogue_meta[index] = ((uint32_t)scale << 16) | bias;
            }
        }
        activation_scale_slot[0] = 0.00390625f;
        static const struct { uint32_t rows, groups; } epilogue_cases[] = {
            {32u, 1u}, {64u, 1u}, {768u, 8u},
        };
        for (uint32_t case_index = 0;
                case_index < sizeof(epilogue_cases) / sizeof(epilogue_cases[0]);
                ++case_index) {
            uint32_t rows = epilogue_cases[case_index].rows;
            uint32_t groups = epilogue_cases[case_index].groups;
            uint32_t dot_bytes = groups * rows * sizeof(int32_t);
            uint32_t meta_bytes = groups * rows * sizeof(uint32_t);
            uint32_t feature_bytes = dot_bytes + meta_bytes
                + groups * sizeof(int32_t) + rows * sizeof(float);
            for (uint32_t row = 0; row < rows; ++row) {
                float expected = 0.0f;
                for (uint32_t group = 0; group < groups; ++group) {
                    uint32_t logical_index = group * falcon_rows + row;
                    int32_t dot = (int32_t)(
                        (logical_index * 193u) & 0x1FFFFu) - 65536;
                    float scale = t64_cost_bf16_to_float(t64_cost_float_to_bf16(
                        0.0078125f
                        + (float)((group + row) % 3u) * 0.001953125f));
                    float bias = t64_cost_bf16_to_float(t64_cost_float_to_bf16(
                        -0.125f
                        + (float)((group + row) % 5u) * 0.03125f));
                    expected += scale * (float)dot
                        + bias * (float)epilogue_group_sums[group];
                }
                epilogue_reference[row] = expected * activation_scale_slot[0];
            }
            for (uint32_t sample = 0; sample < T64_COST_SAMPLES; ++sample) {
                /* Runtime enters the CPU epilogue after PI/RSP DMA ownership
                 * handoff. The fixture was CPU-created, so write it back before
                 * invalidating to reproduce that cold-cache ownership state. */
                data_cache_hit_writeback_invalidate(
                    CachedAddr(epilogue_dots), dot_bytes);
                data_cache_hit_writeback_invalidate(
                    CachedAddr(epilogue_meta), meta_bytes);
                uint32_t start = TICKS_READ();
                float activation_scale = activation_scale_slot[0];
                t64_cost_affine_epilogue_runtime_default(
                    epilogue_meta, epilogue_dots, epilogue_group_sums,
                    activation_scale, rows, groups, epilogue_output);
                uint32_t end = TICKS_READ();
                bool reference_match = true;
                for (uint32_t row = 0; row < rows; ++row) {
                    if (memcmp(&epilogue_output[row], &epilogue_reference[row],
                            sizeof(float)) != 0) {
                        reference_match = false;
                        break;
                    }
                }
                if (!reference_match) {
                    t64_hwtelemetry_logf(
                        "T64BENCH,COST_PRIMITIVE_SETUP,"
                        "event=CPU_AFFINE_EPILOGUE,status=reference_mismatch,"
                        "rows=%u,groups=%u,sample=%u\n",
                        (unsigned)rows, (unsigned)groups, (unsigned)sample);
                    ok = false;
                }
                dot_sink = (int32_t)epilogue_output[
                    (sample * 131u + rows - 1u) % rows];
                ok &= t64_log_cost_primitive(
                    "CPU_AFFINE_EPILOGUE", "bytes_rw", feature_bytes,
                    "cpu_elapsed", "cpu_affine_epilogue",
                    start, start, end, sample, NULL, NULL);
            }
        }
    }
    free(epilogue_dots);
    free(epilogue_meta);
    free(epilogue_group_sums);
    free(epilogue_output);
    free(epilogue_reference);

    free(source);
    free_uncached(quantized);
    free(group_sums);
    free(activation_scale_slot);
    free_uncached(weights);
    free_uncached(activation);
    free(output);
    }
    t64_hwtelemetry_logf("STATUS,cost_primitives,%s\n", ok ? "passed" : "incomplete");
    t64_hwtelemetry_logf("T64BENCH,COST_PRIMITIVES_DONE,%d\n", ok ? 1 : 0);
    return ok;
}
#endif

static rspq_block_t *make_state_load_block(void)
{
    rspq_block_begin();
    vec_load(0, input_slots, RSP_SLOTS);
    vec_load(RSP_MATRIX_SLOT, matrix_slots[0].c, 2);
    return rspq_block_end();
}

static rspq_block_t *make_transform_block(uint32_t repeats)
{
    rspq_block_begin();
    for (uint32_t repeat = 0; repeat < repeats; ++repeat)
        for (uint32_t slot = 0; slot < RSP_SLOTS; ++slot)
            vec_transform(slot, RSP_MATRIX_SLOT, slot);
    return rspq_block_end();
}

static uint32_t rsp_matches_one_cpu_transform(void)
{
    float expected[RSP_VECTORS * 4];
    memcpy(expected, initial_vectors, sizeof(expected));
    transform_vectors_f32(expected, matrix_values, RSP_VECTORS);

    rspq_block_t *load = make_state_load_block();
    rspq_block_t *compute = make_transform_block(1);
    rspq_block_t *store = make_store_block(RSP_SLOTS);
    rspq_block_run(load);
    rspq_block_run(compute);
    rspq_block_run(store);
    rspq_wait();
    vectors_to_floats(output_vectors, output_slots, RSP_VECTORS * 4);

    float max_error = 0.0f;
    for (uint32_t i = 0; i < RSP_VECTORS * 4; ++i) {
        float error = fabsf(output_vectors[i] - expected[i]);
        if (error > max_error)
            max_error = error;
    }

    debugf("T64BENCH,CORRECTNESS,RSP_Q16_MATVEC,%d,%" PRIu32 "\n",
        max_error <= 0.002f, (uint32_t)(max_error * 1000000.0f));
    rspq_block_free(store);
    rspq_block_free(compute);
    rspq_block_free(load);
    return max_error <= 0.002f;
}

static void benchmark_cpu_i8_dot(void)
{
    for (uint32_t i = 0; i < MAX_DOT_ELEMENTS; ++i) {
        dot_weights[i] = (int8_t)((int32_t)((i * 37u + 17u) % 255u) - 127);
        dot_activations[i] = (int8_t)((int32_t)((i * 19u + 91u) % 255u) - 127);
    }

    for (uint32_t s = 0; s < sizeof(dot_sizes) / sizeof(dot_sizes[0]); ++s) {
        uint32_t n = dot_sizes[s];
        uint32_t repeats = DOT_TARGET_ELEMENTS / n;
        if (repeats == 0)
            repeats = 1;

        for (uint32_t sample = 0; sample < DOT_SAMPLES; ++sample) {
            int32_t sum = 0;
            uint32_t start = TICKS_READ();
            for (uint32_t repeat = 0; repeat < repeats; ++repeat)
                sum += dot_i8(dot_weights + repeat * n, dot_activations + repeat * n, n);
            uint32_t ticks = TICKS_READ() - start;
            dot_sink = sum;
            debugf("T64BENCH,CPU_I8_DOT,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRId32 "\n",
                n, repeats, sample, ticks, sum);
        }
    }
}

static void benchmark_rsp_sync_baseline(void)
{
    rspq_wait();
    for (uint32_t sample = 0; sample < RSP_SAMPLES; ++sample) {
        uint32_t start = TICKS_READ();
        rspq_wait();
        uint32_t ticks = TICKS_READ() - start;
        debugf("T64BENCH,RSP_SYNC_BASELINE,%" PRIu32 ",%" PRIu32 "\n",
            sample, ticks);
#if T64_MODEL_HARDWARE_TELEMETRY
        t64_hwtelemetry_logf(
            "RSP_SYNC_BASELINE,mode=empty_wait,sample=%" PRIu32
            ",sync_ticks=%" PRIu32 "\n",
            sample, ticks);
#endif
    }
}

static void benchmark_rsp_dma(void)
{
    for (uint32_t i = 0; i < sizeof(rsp_dma_slots) / sizeof(rsp_dma_slots[0]); ++i) {
        uint32_t slots = rsp_dma_slots[i];
        uint32_t bytes = slots * sizeof(vec_slot_t);
        rspq_block_t *load = make_load_block(slots);
        rspq_block_t *store = make_store_block(slots);

        rspq_block_run(load);
        rspq_block_run(store);
        rspq_wait();

        for (uint32_t sample = 0; sample < RSP_SAMPLES; ++sample) {
            uint32_t start = TICKS_READ();
            rspq_block_run(load);
            rspq_wait();
            uint32_t load_ticks = TICKS_READ() - start;
            debugf("T64BENCH,RSP_DMA_TO_DMEM,%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n", bytes, sample, load_ticks);
#if T64_MODEL_HARDWARE_TELEMETRY
            t64_hwtelemetry_logf(
                "SP_DMA,direction=rdram_to_dmem,bytes=%" PRIu32
                ",sample=%" PRIu32 ",sp_ticks=%" PRIu32 "\n",
                bytes, sample, load_ticks);
#endif

            start = TICKS_READ();
            rspq_block_run(store);
            rspq_wait();
            uint32_t store_ticks = TICKS_READ() - start;
            debugf("T64BENCH,RSP_DMA_TO_RDRAM,%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n", bytes, sample, store_ticks);
#if T64_MODEL_HARDWARE_TELEMETRY
            t64_hwtelemetry_logf(
                "SP_DMA,direction=dmem_to_rdram,bytes=%" PRIu32
                ",sample=%" PRIu32 ",sp_ticks=%" PRIu32 "\n",
                bytes, sample, store_ticks);
#endif
        }

        rspq_block_free(store);
        rspq_block_free(load);
    }
}

static void benchmark_cpu_f32_matvec(void)
{
    for (uint32_t sample = 0; sample < RSP_SAMPLES; ++sample) {
        float vectors[RSP_VECTORS * 4];
        memcpy(vectors, initial_vectors, sizeof(vectors));
        uint32_t start = TICKS_READ();
        for (uint32_t repeat = 0; repeat < RSP_TRANSFORM_REPEATS; ++repeat)
            transform_vectors_f32(vectors, matrix_values, RSP_VECTORS);
        uint32_t ticks = TICKS_READ() - start;
        float_sink = vectors[0];
        debugf("T64BENCH,CPU_F32_MATVEC,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
            (uint32_t)RSP_VECTORS, (uint32_t)RSP_TRANSFORM_REPEATS,
            (uint32_t)(RSP_VECTORS * RSP_TRANSFORM_REPEATS * 16u),
            sample, ticks);
    }
}

static void benchmark_rsp_matvec(void)
{
    rspq_block_t *load = make_state_load_block();
    rspq_block_t *compute = make_transform_block(RSP_TRANSFORM_REPEATS);
    rspq_block_t *store = make_store_block(RSP_SLOTS);

    /* Warm overlay and command block before collecting the samples. */
    rspq_block_run(load);
    rspq_block_run(compute);
    rspq_block_run(store);
    rspq_wait();

    uint32_t matched = rsp_matches_one_cpu_transform();
    debugf("T64BENCH,RSP_MATVEC_SANITY,%" PRIu32 "\n", matched);

    for (uint32_t sample = 0; sample < RSP_SAMPLES; ++sample) {
        rspq_block_run(load);
        rspq_wait();
        uint32_t start = TICKS_READ();
        rspq_block_run(compute);
        rspq_wait();
        uint32_t ticks = TICKS_READ() - start;
        debugf("T64BENCH,RSP_Q16_MATVEC,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
            (uint32_t)RSP_VECTORS, (uint32_t)RSP_TRANSFORM_REPEATS,
            (uint32_t)(RSP_VECTORS * RSP_TRANSFORM_REPEATS * 16u), sample, ticks);
#if T64_MODEL_HARDWARE_TELEMETRY
        t64_hwtelemetry_logf(
            "RSP_COMPUTE,kernel=q16_matvec,vectors=%" PRIu32
            ",repeats=%" PRIu32 ",macs=%" PRIu32
            ",sample=%" PRIu32 ",rsp_ticks=%" PRIu32 "\n",
            (uint32_t)RSP_VECTORS, (uint32_t)RSP_TRANSFORM_REPEATS,
            (uint32_t)(RSP_VECTORS * RSP_TRANSFORM_REPEATS * 16u),
            sample, ticks);
#endif
        if (sample == 0) {
            rspq_block_run(store);
            rspq_wait();
        }
    }

    rspq_block_free(store);
    rspq_block_free(compute);
    rspq_block_free(load);
}

static uint32_t sample_signature(const uint8_t *buffer, uint32_t len)
{
    uint32_t signature = 2166136261u;
    const uint32_t indices[] = {0, 1, len / 2, len - 2, len - 1};
    for (uint32_t i = 0; i < sizeof(indices) / sizeof(indices[0]); ++i)
        signature = (signature ^ buffer[indices[i]]) * 16777619u;
    return signature;
}

static void benchmark_cpu_rsp_overlap(void)
{
    rspq_block_t *load = make_state_load_block();
    rspq_block_t *compute = make_transform_block(RSP_TRANSFORM_REPEATS);
    rspq_block_run(load);
    rspq_block_run(compute);
    rspq_wait();

#if T64_MODEL_HARDWARE_TELEMETRY
    t64_hwtelemetry_logf(
        "CPU_RSP_OVERLAP_FIELDS,sample,cpu_only_ticks,rsp_only_ticks,"
        "cpu_overlap_ticks,rsp_tail_wait_ticks,wall_ticks\n");
#endif
    for (uint32_t sample = 0; sample < CPU_RSP_OVERLAP_SAMPLES; ++sample) {
        float cpu_only_vectors[RSP_VECTORS * 4];
        memcpy(cpu_only_vectors, initial_vectors, sizeof(cpu_only_vectors));
        uint32_t start = TICKS_READ();
        for (uint32_t repeat = 0; repeat < RSP_TRANSFORM_REPEATS; ++repeat)
            transform_vectors_f32(cpu_only_vectors, matrix_values, RSP_VECTORS);
        uint32_t cpu_only_ticks = TICKS_READ() - start;
        float_sink = cpu_only_vectors[0];

        rspq_block_run(load);
        rspq_wait();
        start = TICKS_READ();
        rspq_block_run(compute);
        rspq_wait();
        uint32_t rsp_only_ticks = TICKS_READ() - start;

        float overlap_vectors[RSP_VECTORS * 4];
        memcpy(overlap_vectors, initial_vectors, sizeof(overlap_vectors));
        rspq_block_run(load);
        rspq_wait();
        uint32_t wall_start = TICKS_READ();
        rspq_block_run(compute);
        uint32_t cpu_start = TICKS_READ();
        for (uint32_t repeat = 0; repeat < RSP_TRANSFORM_REPEATS; ++repeat)
            transform_vectors_f32(overlap_vectors, matrix_values, RSP_VECTORS);
        uint32_t cpu_overlap_ticks = TICKS_READ() - cpu_start;
        uint32_t tail_start = TICKS_READ();
        rspq_wait();
        uint32_t rsp_tail_wait_ticks = TICKS_READ() - tail_start;
        uint32_t wall_ticks = TICKS_READ() - wall_start;
        float_sink = overlap_vectors[0];

        debugf(
            "T64BENCH,CPU_RSP_OVERLAP,%" PRIu32 ",%" PRIu32
            ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
            sample, cpu_only_ticks, rsp_only_ticks,
            cpu_overlap_ticks, wall_ticks);
#if T64_MODEL_HARDWARE_TELEMETRY
        t64_hwtelemetry_logf(
            "CPU_RSP_OVERLAP,%" PRIu32 ",%" PRIu32 ",%" PRIu32
            ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
            sample, cpu_only_ticks, rsp_only_ticks, cpu_overlap_ticks,
            rsp_tail_wait_ticks, wall_ticks);
#endif
    }

    rspq_block_free(compute);
    rspq_block_free(load);
}

static void benchmark_pi_dma(void)
{
    int ret = dfs_init(DFS_DEFAULT_LOCATION);
    debugf("T64BENCH,DFS_INIT,%d\n", ret);
    if (ret != DFS_ESUCCESS) {
        debugf("T64BENCH,PI_DMA,SKIP,dfs_init_error\n");
        return;
    }

    uint32_t pi_addr = dfs_rom_addr("pi_blob.bin");
    int pi_size = dfs_rom_size("pi_blob.bin");
    debugf("T64BENCH,PI_ASSET,%d,%08" PRIx32 "\n", pi_size, pi_addr);
    if (pi_size < (int)PI_ASSET_BYTES || pi_addr == 0) {
        debugf("T64BENCH,PI_DMA,SKIP,asset_not_found_or_short\n");
        return;
    }

    uint8_t *buffer = malloc_uncached(PI_ASSET_BYTES);
    if (!buffer) {
        debugf("T64BENCH,PI_DMA,SKIP,allocation_failed\n");
        return;
    }

    for (uint32_t i = 0; i < sizeof(pi_sizes) / sizeof(pi_sizes[0]); ++i) {
        uint32_t bytes = pi_sizes[i];
        /* A full-asset read has only one valid, distinct source offset. */
        uint32_t sample_count = bytes == PI_ASSET_BYTES ? 1 : PI_SAMPLES;
        for (uint32_t sample = 0; sample < sample_count; ++sample) {
            uint32_t offset = (sample * 8192u) % (PI_ASSET_BYTES - bytes + 1u);
            offset &= ~1u;
            uint32_t start = TICKS_READ();
            dma_read(buffer, pi_addr + offset, bytes);
            uint32_t ticks = TICKS_READ() - start;
            uint32_t signature = sample_signature(buffer, bytes);
            debugf("T64BENCH,PI_DMA,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                bytes, offset, sample, ticks, signature);
        }
    }

    free_uncached(buffer);
}

#if T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_RESOURCE_OVERLAP && T64_MODEL_COST_PRIMITIVES
static bool t64_choose_cost_primitive_mode(void)
{
    joypad_init();
    for (;;) {
        console_clear();
        printf("Tensor64 Co-design Calibration\n\n");
        printf("A: Direct cost primitive samples\n");
        printf("B: Resource overlap samples\n\n");
        printf("Choose one suite for this capture.\n");
        console_render();

        joypad_poll();
        joypad_buttons_t pressed = joypad_get_buttons_pressed(JOYPAD_PORT_1);
        if (pressed.a)
            return true;
        if (pressed.b)
            return false;
        wait_ms(20);
    }
}
#endif

int main(void)
{
    t64_crash_recovery_install();
#if T64_MODEL_FALCON_DECODER && T64_FALCON_SD_BANK
    t64_status_init("FALCON SD", T64_ROM_BUILD_ID);
    t64_status_data status = {.phase = "LOAD", .reason = "Falcon SD"};
    t64_status_update(&status);
#else
    t64_status_init("bench", "");
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_PI_CALIBRATION
    /*
     * pi_calibration's independent DMA watchdog uses libdragon timers.
     * Initialize before any telemetry timestamps: the first timer_init()
     * resets CP0 Count, so this keeps the whole capture in one tick epoch.
     */
    timer_init();
#endif
#if !(T64_MODEL_T64_Q1_DECODER && T64_Q1_HEADLESS) && !(T64_MODEL_FALCON_DECODER && T64_FALCON_SD_BANK)
    console_init();
#endif
    bool usb_log = false;
#if T64_SC64_DEV_RELAUNCH
    usb_log = debug_init_usblog();
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && T64_SC64_DEV_RELAUNCH
    sc64aux_init(NULL);
#if !(T64_U05_RSP_DIAGNOSTICS && \
      T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_RSP_COMPUTE)
    t64_crash_recovery_startup_gate();
#endif
#endif
#if T64_MODEL_HARDWARE_TELEMETRY
    t64_hwtelemetry_init();
#if T64_U05_RSP_DIAGNOSTICS && \
    T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_RSP_COMPUTE
    t64_hwtelemetry_logf(
        "T64BENCH,U05_DIAGNOSTIC,skip_startup_recovery=1\n");
    t64_hwtelemetry_flush(false);
#endif
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && T64_SC64_DEV_RELAUNCH && T64_CRASH_RECOVERY_SELFTEST
    if (t64_crash_recovery_previous_kind() == 0u) {
        /* Make the emulator log available before the intentional exception. */
        (void)debug_init_emulog();
        /*
         * Emulator/bench validation only.  Persist a conventional partial
         * payload and a live breadcrumb, then raise a real CPU exception.
         * The exception handler must preserve both and add T64CRSH2 without
         * relying on display, stdio, allocation, or filesystem code in
         * exception context.
         */
        t64_hwtelemetry_logf("T64BENCH,CRASH_SELFTEST,armed=1\n");
        t64_hwtelemetry_flush(false);
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_ERROR, 0x43525348u, 1u, 0x4252454Bu);
        asm volatile("break 0");
        __builtin_unreachable();
    }
#endif
#if T64_SC64_DEV_RELAUNCH && !T64_MODEL_FALCON_DECODER
#if T64_MODEL_HARDWARE_TELEMETRY
    t64_hwtelemetry_logf("T64BENCH,SC64_AUX_INIT,ready=%d,irq=cart\n", sc64aux_ready());
    t64_hwtelemetry_logf("T64BENCH,RECOVERY_PREVIOUS,kind=%" PRIu32 "\n",
        t64_crash_recovery_previous_kind());
    t64_hwtelemetry_flush(false);
#endif
#endif
    bool emu_log = debug_init_emulog();
    fprintf(stderr,
        "T64LIVE,BOOT,usb=%u,emu=%u,recovery_kind=%" PRIu32
        ",recovery_held=%" PRIu32 "\n",
        (unsigned)usb_log, (unsigned)emu_log,
#if T64_MODEL_HARDWARE_TELEMETRY && T64_SC64_DEV_RELAUNCH
        t64_crash_recovery_previous_kind(),
        t64_crash_recovery_previous_held()
#else
        (uint32_t)0, (uint32_t)0
#endif
    );
    fflush(stderr);
#if T64_MODEL_HARDWARE_TELEMETRY && T64_CRASH_RECOVERY_SELFTEST
    if (t64_crash_recovery_previous_kind() == 0u) {
        t64_hwtelemetry_logf("T64BENCH,CRASH_SELFTEST,armed\n");
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_ERROR, 0x43524153u, 1u, 0x4252454Bu);
        t64_hwtelemetry_flush(false);
        asm volatile("break 0");
        __builtin_unreachable();
    }
    if (t64_crash_recovery_previous_kind() == 3u &&
        t64_crash_recovery_previous_held() == 1u) {
        fprintf(stderr,
            "T64LIVE,CRASH_SELFTEST_GATE_PASS,kind=%" PRIu32 ",held=%" PRIu32 "\n",
            t64_crash_recovery_previous_kind(),
            t64_crash_recovery_previous_held());
        fflush(stderr);
        t64_hwtelemetry_logf("T64BENCH,CRASH_SELFTEST,recovery_gate_passed=1\n");
        t64_hwtelemetry_flush(true);
    } else {
        fprintf(stderr,
            "T64LIVE,CRASH_SELFTEST_GATE_FAIL,kind=%" PRIu32 ",held=%" PRIu32 "\n",
            t64_crash_recovery_previous_kind(),
            t64_crash_recovery_previous_held());
        fflush(stderr);
        t64_hwtelemetry_logf("T64BENCH,CRASH_SELFTEST,recovery_gate_passed=0\n");
        t64_hwtelemetry_flush(false);
    }
    t64_terminal_idle_loop();
#endif
#if !(T64_MODEL_T64_Q1_DECODER && T64_Q1_HEADLESS)
#if T64_MODEL_INTERACTIVE_UI
    console_set_debug(false);
    console_set_render_mode(RENDER_MANUAL);
#else
    console_set_debug(true);
#endif
#endif
    bool memory_expanded = is_memory_expanded();
    debugf("T64BENCH,START,libdragon=e356bf3,gcc=%s,emulog=%d,ticks_per_sec=%" PRIu32 ","
        "rdram_bytes=%d,expansion_pak=%d\n",
        __VERSION__, emu_log, (uint32_t)TICKS_PER_SECOND,
        get_memory_size(), memory_expanded);

#if T64_MODEL_HARDWARE_TELEMETRY
    if (!t64_apply_bench_pi_profile()) {
        t64_hwtelemetry_logf("STATUS,pi_profile,failed\n");
        t64_hwtelemetry_flush(false);
        t64_terminal_idle_loop();
    }
    t64_log_bench_runtime_profile();
#endif

#if T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_COUNT_CALIBRATION
    t64_hwtelemetry_show_status("CP0 Count calibration idle", 0, 0);
    t64_hwtelemetry_logf(
        "META,schema=19,kind=count_calibration_control,"
        "ticks_per_sec=%" PRIu32 ",rdram_bytes=%d,expansion_pak=%u,"
        "aux_count_command=0x%08" PRIx32 "\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(),
        (unsigned)memory_expanded, (uint32_t)SC64_AUX_COUNT);
    t64_hwtelemetry_logf("STATUS,count_calibration_control,ready\n");
    t64_hwtelemetry_logf("T64BENCH,COUNT_CALIBRATION_CONTROL_DONE,1\n");
    debugf("T64BENCH,DONE\n");
    t64_hwtelemetry_flush(true);
    t64_terminal_idle_loop();
#elif T64_TEST_RSP_EPILOGUE_B1
    rspq_init();
    extern bool benchmark_test_rsp_epilogue_b1(void);
    bool epi_ok = benchmark_test_rsp_epilogue_b1();
    debugf("T64BENCH,EPILOGUE_B1_TEST_DONE,%d\n", epi_ok);
    debugf("T64BENCH,DONE\n");
    fflush(stderr);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_PI_RESEARCH
    t64_hwtelemetry_show_status("PI hardware research", 0, 0);
    bool pi_research_ok = t64_pi_research_run(memory_expanded);
    t64_hwtelemetry_logf("T64BENCH,PI_RESEARCH_DONE,%d\n",
        pi_research_ok);
    t64_hwtelemetry_flush(pi_research_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_PI_CALIBRATION
    t64_hwtelemetry_show_status("Raw PI calibration", 0, 0);
    bool pi_cal_ok = t64_pi_calibration_run(
        memory_expanded, T64_PI_CALIBRATION_QUIET != 0,
        (uint32_t)T64_PI_CALIBRATION_STRESS);
    t64_hwtelemetry_logf("T64BENCH,PI_CALIBRATION_DONE,%d\n", pi_cal_ok);
    t64_hwtelemetry_flush(pi_cal_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_CODESIGN_PROBES
    t64_hwtelemetry_show_status("Co-design operator probes", 0, 0);
    rspq_init();
    mamba_scan_init();
    gemv_i4_init();
    bool codesign_ok = t64_codesign_probe_run(memory_expanded);
    t64_hwtelemetry_logf("T64BENCH,CODESIGN_PROBES_DONE,%d\n", codesign_ok);
    debugf("T64BENCH,DONE\n");
    t64_hwtelemetry_flush(codesign_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_GROUPED_STREAM_PROBE
    t64_hwtelemetry_show_status("Grouped G3 ROM staging",0,0);
#if T64_GROUPED_I4_PI
    /* The deployed INT4 RSP overlay and its runtime buffers must be alive
     * *before* the 256-token modeled allocation test. */
    rspq_init();
    gemv_i4v_init();
#endif
    bool grouped_ok=t64_grouped_stream_probe_run(memory_expanded);
#if T64_GROUPED_PI_SP
    bool grouped_sp_ok=false;
    if (grouped_ok) {
        rspq_init();
        vec_init();
        input_slots=malloc_uncached(sizeof(vec_slot_t)*RSP_SLOTS);
        if (input_slots) {
            /* Independent 4/16 KiB PI + concurrent real RSP SP-DMA
             * overlap calibration. NOT a full G3 PI+RSP GEMV. */
            for (uint32_t i=0;i<RSP_SLOTS;++i)
                for (uint32_t j=0;j<8u;++j) {
                    input_slots[i].i[j]=(int16_t)(i+j);
                    input_slots[i].f[j]=(uint16_t)(i*17u+j);
                }
            grouped_sp_ok=benchmark_pi_sp_contention();
#if T64_GROUPED_RSP_COMPUTE
            output_slots=malloc_uncached(sizeof(vec_slot_t)*RSP_SLOTS);
            matrix_slots=malloc_uncached(sizeof(vec_mtx_t));
            bool compute_ok=(output_slots && matrix_slots) &&
                benchmark_grouped_rsp_compute_pi();
            t64_hwtelemetry_logf("T64BENCH,GROUPED_RSP_COMPUTE_PI_DONE,%d\n",compute_ok);
            if(output_slots)free_uncached(output_slots);
            if(matrix_slots)free_uncached(matrix_slots);
            output_slots=NULL;
            matrix_slots=NULL;
            grouped_sp_ok &= compute_ok;
#endif
            free_uncached(input_slots);
            input_slots=NULL;
        }
    }
    t64_hwtelemetry_logf("T64BENCH,GROUPED_PI_SP_DONE,%d\n",grouped_sp_ok);
    t64_hwtelemetry_logf("STATUS,grouped_pi_sp,%s\n",
        grouped_sp_ok?"passed":"failed");
    grouped_ok &= grouped_sp_ok;
#endif
    t64_hwtelemetry_logf("T64BENCH,GROUPED_STREAM_DONE,%d\n",grouped_ok);
    t64_hwtelemetry_flush(grouped_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_LAYER_ARCHETYPES
    t64_hwtelemetry_show_status("Stage 5 layer archetypes", 0, 0);
    rspq_init();
    gemv_i4_init();
    mamba_scan_init();
    bool layer_ok = t64_layer_archetype_probe_run(memory_expanded);
    t64_hwtelemetry_logf("T64BENCH,LAYER_ARCHETYPES_DONE,%d\n", layer_ok);
    debugf("T64BENCH,DONE\n");
    t64_hwtelemetry_flush(layer_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_RDRAM_TUNING
    t64_hwtelemetry_show_status("Integrated RI/RDRAM tuning", 0, 0);
    rspq_init();
    gemv_i4_init();
    bool rdram_ok = t64_rdram_integrated_probe_run(memory_expanded);
    t64_hwtelemetry_logf("T64BENCH,RDRAM_TUNING_DONE,%d\n", rdram_ok);
    debugf(rdram_ok ? "T64BENCH,DONE\n" : "T64BENCH,INCOMPLETE\n");
    t64_hwtelemetry_flush(rdram_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_TERNARY_RSP_PROBE
    t64_hwtelemetry_show_status("RSP Packed Ternary Decode", 0, 0);
    rspq_init();
    t64_ternary_rsp_init();
    bool ternary_ok = t64_ternary_rsp_probe_run();
    t64_hwtelemetry_logf("T64BENCH,TERNARY_RSP_PROBE_DONE,%d\n", ternary_ok);
    t64_hwtelemetry_flush(ternary_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_U23_Q1_PROBE
    t64_hwtelemetry_show_status("U23-Q1 Streamed Layer Probe", 0, 0);
    rspq_init();
    gemv_i4v_init();
    bool u23_ok = t64_u23_q1_probe_run(memory_expanded);
    t64_hwtelemetry_logf("T64BENCH,U23_Q1_PROBES_DONE,%d\n", u23_ok);
    debugf(u23_ok ? "T64BENCH,DONE\n" : "T64BENCH,INCOMPLETE\n");
    t64_hwtelemetry_flush(u23_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_SD_ENGRAM_PROBE
    t64_hwtelemetry_show_status("SD Engram Latency Probe", 0, 0);
    bool sd_ok = t64_sd_engram_probe_run(memory_expanded);
    t64_hwtelemetry_logf("T64BENCH,SD_ENGRAM_PROBES_DONE,%d\n", sd_ok);
    debugf(sd_ok ? "T64BENCH,DONE\n" : "T64BENCH,INCOMPLETE\n");
    t64_hwtelemetry_flush(sd_ok);
    debugf("T64BENCH,SAVE_DMA_COMPLETE,DONE,sd=1\n");
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_SD_STREAMING_PROBE
    t64_hwtelemetry_show_status("SD / PI Streaming Probes", 0, 0);
    rspq_init();
    gemv_i4v_probe_init();
    bool sd_streaming_ok = t64_sd_streaming_probe_run(memory_expanded);
    t64_hwtelemetry_logf("T64BENCH,SD_STREAMING_PROBE_DONE,%d\n",
        sd_streaming_ok ? 1 : 0);
    t64_hwtelemetry_flush(sd_streaming_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_ENGRAM_MICROBENCH
    t64_hwtelemetry_show_status("Engram Microbench", 0, 0);
    rspq_init();
    gemv_i4v_init();
    bool engram_ok = t64_engram_microbench_run(memory_expanded);
    t64_hwtelemetry_logf("T64BENCH,ENGRAM_MICROBENCH_DONE,%d\n", engram_ok);
    debugf(engram_ok ? "T64BENCH,DONE\n" : "T64BENCH,INCOMPLETE\n");
    t64_hwtelemetry_flush(engram_ok);
    fprintf(stderr, "T64BENCH,SAVE_DMA_COMPLETE,DONE,engram=1\n");
    fflush(stderr);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_T64_Q1_DECODER
#if T64_Q1_HEADLESS
    /* Telemetry is written to cartridge SRAM without expensive video buffers.
     * Q1 is a fixed-prompt decoder benchmark, not an interactive UI target. */
    t64_hwtelemetry_logf("STATUS,q1_headless,enabled\n");
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_CASE, 0, 0, 0);
#else
    t64_hwtelemetry_show_status("T64-Q1 Inference Decoder", 0, 0);
#endif
    rspq_init();
    gemv_i4v_init();
    bool q1_ok = t64_q1_decoder_run(memory_expanded);
    t64_hwtelemetry_logf("T64BENCH,T64_Q1_DECODER_DONE,%d\n", q1_ok);
    debugf(q1_ok ? "T64BENCH,DONE\n" : "T64BENCH,INCOMPLETE\n");
    t64_hwtelemetry_flush(q1_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && T64_MODEL_FALCON_DECODER
#if !T64_FALCON_SD_BANK
    t64_hwtelemetry_show_status("Falcon model benchmark", 0, 0);
#endif
    bool falcon_ok = benchmark_falcon_decoder();
#if T64_FALCON_SD_BANK
    if (!falcon_ok) {
        t64_status_data failed = {.phase = "FAILED", .reason = "Falcon decoder"};
        t64_status_update(&failed);
    }
#endif
    t64_hwtelemetry_logf("T64BENCH,FALCON_DECODER_DONE,%d\n", falcon_ok);
    t64_hwtelemetry_logf("STATUS,capture,%s\n", falcon_ok ? "passed" : "incomplete");
    debugf(falcon_ok ? "T64BENCH,DONE\n" : "T64BENCH,INCOMPLETE\n");
    t64_hwtelemetry_flush(falcon_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY && (T64_MODEL_RESOURCE_OVERLAP || T64_MODEL_COST_PRIMITIVES)
#if T64_CALIBRATION_AUTORUN_DELAY_MS > 0
    fprintf(stderr, "T64LIVE,CALIBRATION_AUTORUN_DELAY,ms=%u\n",
        (unsigned)T64_CALIBRATION_AUTORUN_DELAY_MS);
    fflush(stderr);
    wait_ms(T64_CALIBRATION_AUTORUN_DELAY_MS);
#endif
#if T64_MODEL_RESOURCE_OVERLAP && T64_MODEL_COST_PRIMITIVES
    bool run_cost_primitives = t64_choose_cost_primitive_mode();
#elif T64_MODEL_COST_PRIMITIVES
    bool run_cost_primitives = true;
#else
    bool run_cost_primitives = false;
#endif
    rspq_init();
    if (run_cost_primitives) {
#if T64_MODEL_COST_PRIMITIVES
        t64_hwtelemetry_show_status("Direct cost primitive calibration", 0, 0);
#if T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_RSP_COMPUTE
        t64_u05_rsp_checkpoint(T64_U05_STEP_BEFORE_VEC_INIT, 0u, 0u);
#endif
        vec_init();
#if T64_COST_PRIMITIVE_SCOPE == T64_COST_SCOPE_RSP_COMPUTE
        t64_u05_rsp_checkpoint(T64_U05_STEP_AFTER_VEC_INIT, 0u, 0u);
#endif
        t64_hwtelemetry_logf(
            "META,schema=17,kind=cost_primitives,cost_primitive_revision=4,"
            "cost_primitive_scope=%s,resource_overlap=0,ticks_per_second=%" PRIu32
            ",rdram_bytes=%d,compiler=%s,rsp_kernel_id=%s,u05_rsp_diagnostics=%u\n",
            t64_cost_primitive_scope_name(), (uint32_t)TICKS_PER_SECOND,
            get_memory_size(), __VERSION__, T64_COST_KERNEL_ID,
            (unsigned)T64_U05_RSP_DIAGNOSTICS);
        bool cost_ok = benchmark_cost_primitives();
        debugf("T64BENCH,DONE\n");
        t64_hwtelemetry_flush(cost_ok);
#endif
    } else {
#if T64_MODEL_RESOURCE_OVERLAP
        t64_hwtelemetry_show_status("Resource overlap calibration", 0, 0);
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 0u, 15u, 0x4f564c50u);
        fprintf(stderr, "T64LIVE,OVERLAP_SETUP,0,before_vec_init\n");
        fflush(stderr);
        vec_init();
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 1u, 15u, 0x4f564c50u);
        fprintf(stderr, "T64LIVE,OVERLAP_SETUP,1,before_input_alloc\n");
        fflush(stderr);
        input_slots = malloc_uncached(sizeof(vec_slot_t) * RSP_SLOTS);
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 2u, 15u, 0x4f564c50u);
        fprintf(stderr, "T64LIVE,OVERLAP_SETUP,2,after_input_alloc\n");
        fflush(stderr);
        output_slots = malloc_uncached(sizeof(vec_slot_t) * RSP_SLOTS);
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 3u, 15u, 0x4f564c50u);
        fprintf(stderr, "T64LIVE,OVERLAP_SETUP,3,after_output_alloc\n");
        fflush(stderr);
        matrix_slots = malloc_uncached(sizeof(vec_mtx_t));
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 4u, 15u, 0x4f564c50u);
        fprintf(stderr, "T64LIVE,OVERLAP_SETUP,4,after_matrix_alloc\n");
        fflush(stderr);
        if (!input_slots || !output_slots || !matrix_slots) {
            debugf("T64BENCH,ERROR,allocation_failed\n");
            t64_hwtelemetry_flush(false);
            for (;;) wait_ms(1000);
        }
        for (uint32_t i = 0; i < RSP_VECTORS * 4u; ++i)
            initial_vectors[i] = ((int32_t)(i % 19u) - 9) * 0.0625f;
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 5u, 15u, 0x4f564c50u);
        fprintf(stderr, "T64LIVE,OVERLAP_SETUP,5,after_float_fixture\n");
        fflush(stderr);
        floats_to_vectors(input_slots, initial_vectors, RSP_VECTORS * 4u);
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 6u, 15u, 0x4f564c50u);
        fprintf(stderr, "T64LIVE,OVERLAP_SETUP,6,after_input_convert\n");
        fflush(stderr);
        floats_to_vectors(matrix_slots[0].c, matrix_values, 16);
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 7u, 15u, 0x4f564c50u);
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 8u, 15u, 0x4d455441u);
        t64_hwtelemetry_logf(
            "META,schema=16,kind=resource_overlap,overlap_revision=3,"
            "ticks_per_second=%" PRIu32 ",rdram_bytes=%d,compiler=%s\n",
            (uint32_t)TICKS_PER_SECOND, get_memory_size(), __VERSION__);
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 9u, 15u, 0x4d455441u);
        benchmark_rsp_sync_baseline();
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 10u, 15u, 0x52535053u);
        benchmark_cpu_rsp_overlap();
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 11u, 15u, 0x43525053u);
        benchmark_rdram_contention();
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 12u, 15u, 0x5244524du);
        bool pi_sp_ok = benchmark_pi_sp_contention();
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 13u, 15u, 0x50495350u);
        bool cpu_pi_ok = benchmark_cpu_pi_contention();
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 14u, 15u, 0x43505550u);
        bool overlap_ok = pi_sp_ok && cpu_pi_ok;
        t64_hwtelemetry_logf("STATUS,resource_overlap,%s\n",
            overlap_ok ? "passed" : "incomplete");
        t64_hwtelemetry_logf("T64BENCH,RESOURCE_OVERLAP_DONE,%d\n",
            overlap_ok ? 1 : 0);
        debugf(overlap_ok ? "T64BENCH,DONE\n" : "T64BENCH,INCOMPLETE\n");
        t64_hwtelemetry_flush(overlap_ok);
#endif
    }
    t64_terminal_idle_loop();
#elif T64_MODEL_HARDWARE_TELEMETRY
    t64_hwtelemetry_show_status("Hardware telemetry", 0, 0);
    rspq_init();
    input_slots = malloc_uncached(sizeof(vec_slot_t) * RSP_SLOTS);
    output_slots = malloc_uncached(sizeof(vec_slot_t) * RSP_SLOTS);
    matrix_slots = malloc_uncached(sizeof(vec_mtx_t));
    if (!input_slots || !output_slots || !matrix_slots) {
        debugf("T64BENCH,ERROR,allocation_failed\n");
        t64_hwtelemetry_flush(false);
        t64_terminal_idle_loop();
    }
    for (uint32_t i = 0; i < RSP_VECTORS * 4u; ++i)
        initial_vectors[i] = ((int32_t)(i % 19u) - 9) * 0.0625f;
    floats_to_vectors(input_slots, initial_vectors, RSP_VECTORS * 4u);
    floats_to_vectors(matrix_slots[0].c, matrix_values, 16);
    vec_init();
    gemv_init();
    gemv_i4_init();
    benchmark_rsp_sync_baseline();
    benchmark_rsp_dma();
    benchmark_rdram_contention();
    benchmark_pi_sp_contention();
    benchmark_cpu_pi_contention();
    benchmark_cpu_f32_matvec();
    benchmark_rsp_matvec();
    benchmark_cpu_i8_dot();
    benchmark_pi_dma();
    t64_hwtelemetry_flush(false);
    bool telemetry_ok = t64_hwtelemetry_run(memory_expanded);
    debugf("T64BENCH,HARDWARE_TELEMETRY_DONE,%d\n", telemetry_ok);
    debugf(telemetry_ok ? "T64BENCH,DONE\n" : "T64BENCH,INCOMPLETE\n");
    t64_hwtelemetry_flush(telemetry_ok);
    t64_terminal_idle_loop();
#elif T64_MODEL_FALCON_DECODER
    bool falcon_ok = benchmark_falcon_decoder();
    debugf("T64BENCH,FALCON_DECODER_DONE,%d\n", falcon_ok);
    debugf("T64BENCH,DONE\n");
    fflush(stderr);
    t64_terminal_idle_loop();
#elif T64_MODEL_SMOL_DECODER
    bool smol_ok = benchmark_smol_decoder();
    debugf("T64BENCH,SMOL_DECODER_DONE,%d\n", smol_ok);
    debugf("T64BENCH,DONE\n");
    fflush(stderr);
    t64_terminal_idle_loop();
#elif T64_MODEL_SMOL_BLOCK_PROBE
    bool block_ok = benchmark_smol_block_probe();
    debugf("T64BENCH,SMOL_BLOCK_PROBE_DONE,%d\n", block_ok);
    debugf("T64BENCH,DONE\n");
    fflush(stderr);
    t64_terminal_idle_loop();
#elif T64_MODEL_SMOL_LAYER_PROBE
    bool layer_ok = benchmark_smol_layer_probe();
    debugf("T64BENCH,SMOL_LAYER_PROBE_DONE,%d\n", layer_ok);
    debugf("T64BENCH,DONE\n");
    fflush(stderr);
    t64_terminal_idle_loop();
#elif T64_MODEL_SMOL_STREAM_PROBE
    bool stream_ok = benchmark_smol_rom_stream();
    debugf("T64BENCH,SMOL_ROM_STREAM_DONE,%d\n", stream_ok);
    debugf("T64BENCH,DONE\n");
    fflush(stderr);
    t64_terminal_idle_loop();
#else
    if (T64_MODEL_TRACE_ONLY || T64_MODEL_INTERACTIVE_UI) {
#if T64_MODEL_INTERACTIVE_UI
        vec_init();
#endif
        gemv_init();
    } else {
        input_slots = malloc_uncached(sizeof(vec_slot_t) * RSP_SLOTS);
        output_slots = malloc_uncached(sizeof(vec_slot_t) * RSP_SLOTS);
        matrix_slots = malloc_uncached(sizeof(vec_mtx_t));
        if (!input_slots || !output_slots || !matrix_slots) {
            debugf("T64BENCH,ERROR,allocation_failed\n");
            t64_terminal_idle_loop();
        }

        for (uint32_t i = 0; i < RSP_VECTORS * 4u; ++i)
            initial_vectors[i] = ((int32_t)(i % 19u) - 9) * 0.0625f;
        floats_to_vectors(input_slots, initial_vectors, RSP_VECTORS * 4u);
        floats_to_vectors(matrix_slots[0].c, matrix_values, 16);

        vec_init();
        gemv_init();
        gemv_i4_init();
        benchmark_rsp_dma();
        benchmark_cpu_f32_matvec();
        benchmark_rsp_matvec();
        benchmark_tiled_gemv(memory_expanded);
        benchmark_packed_i4_gemv();
        benchmark_scaled_gemv();
        benchmark_swiglu_block();
        benchmark_cpu_i8_dot();
        benchmark_pi_dma();
        benchmark_model_trace_swiglu();
    }
    model_runtime_t model_runtime = {0};
    if (benchmark_model_residency(&model_runtime)) {
#if T64_MODEL_INTERACTIVE_UI
        benchmark_model_interactive(&model_runtime);
#else
#if T64_MODEL_LIFECYCLE
        for (uint32_t trial = 0; trial < 3u; ++trial)
            benchmark_model_decode(&model_runtime);
#else
        benchmark_model_decode(&model_runtime);
#endif
        model_decoder_release();
        model_runtime_release(&model_runtime);
#endif
    }

#if T64_MODEL_INTERACTIVE_UI
    console_clear();
    printf("Model pack failed to load.\nCheck the Ares debug log.\n");
    console_render();
    t64_terminal_idle_loop();
#else
    debugf("T64BENCH,DONE\n");
    fflush(stderr);
    t64_terminal_idle_loop();
#endif
#endif
}
