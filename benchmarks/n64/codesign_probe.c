#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>
#include <malloc.h>

#include "codesign_probe.h"
#include "hardware_telemetry.h"
#include "rsp/gemv_i4.h"
#include "rsp/mamba_scan.h"

#define CS_MAMBA_ROWS 768u
#define CS_MAMBA_WIDTH 64u
#define CS_UPDATE_CASES 4u
#define CS_PACK_FORMATS 3u
#define CS_PACK_SHAPES 2u
#define CS_RSP_REPEATS 5u
#define CS_CONVERT_REPEATS 5u
#define CS_TOTAL_CASES 38u
#define CS_WATCHDOG_UPDATE_INTERVAL 16u
#define CS_MOE_STANDARD_BLOCKS 1u
#define CS_MOE_STANDARD_SAMPLE_BYTES (16u * 1024u)
#define CS_BURNIN_RECURRENT_UPDATES 1024u
#define CS_BURNIN_PROGRESS_SECONDS 60u
#define CS_FAST_RECURRENT_CASES 3u
#define CS_PACK_FIRST_CASE 4u
#define CS_ATTENTION_FIRST_CASE 10u
#define CS_STAGE4_FIRST_CASE 18u
#define CS_DEFERRED_RECURRENT_CASE 34u
#define CS_DEFERRED_MOE_FIRST_CASE 35u

#ifndef T64_MODEL_CODESIGN_BURNIN
#define T64_MODEL_CODESIGN_BURNIN 0
#endif

static const uint32_t cs_updates[CS_UPDATE_CASES] = {1u, 16u, 64u, 128u};
static const uint32_t cs_moe_standard_blocks[CS_MOE_STANDARD_BLOCKS] = {0u};

static int32_t cs_round_div_even(int32_t numerator, uint32_t denominator)
{
    if (!denominator)
        return 0;
    int32_t sign = numerator < 0 ? -1 : 1;
    uint32_t magnitude = (uint32_t)(numerator < 0 ? -numerator : numerator);
    uint32_t quotient = magnitude / denominator;
    uint32_t remainder = magnitude % denominator;
    uint32_t twice_remainder = remainder * 2u;
    if (twice_remainder > denominator ||
        (twice_remainder == denominator && (quotient & 1u)))
        ++quotient;
    return sign * (int32_t)quotient;
}

static int64_t cs_sar15(int64_t value)
{
    if (value >= 0)
        return value / 32768;
    return -(((-value) + 32767) / 32768);
}

static int16_t cs_sat_i16(int64_t value, uint32_t *saturations)
{
    if (value > 32767) {
        ++*saturations;
        return 32767;
    }
    if (value < -32768) {
        ++*saturations;
        return -32768;
    }
    return (int16_t)value;
}

static int8_t cs_sat_i8(int64_t value, uint32_t *saturations)
{
    if (value > 127) {
        ++*saturations;
        return 127;
    }
    if (value < -128) {
        ++*saturations;
        return -128;
    }
    return (int8_t)value;
}

static void cs_store_wrapped_dot(int64_t value, int32_t *destination,
    uint32_t *overflow_count)
{
    if (value > INT32_MAX || value < INT32_MIN)
        ++*overflow_count;
    uint32_t bits = (uint32_t)value;
    memcpy(destination, &bits, sizeof(bits));
}

static uint32_t cs_recurrent_i16_oracle(int16_t *state, const int16_t *bc,
    const int16_t *rc, int32_t *dots, uint32_t rows, uint32_t *overflow_count)
{
    const int16_t *b = bc;
    const int16_t *c = bc + CS_MAMBA_WIDTH;
    uint32_t saturations = 0;
    *overflow_count = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        int16_t r_q15 = rc[row * 2u];
        int16_t c_q15 = rc[row * 2u + 1u];
        int64_t dot = 0;
        for (uint32_t n = 0; n < CS_MAMBA_WIDTH; ++n) {
            int64_t value = (int64_t)state[row * CS_MAMBA_WIDTH + n] * r_q15 +
                (int64_t)b[n] * c_q15 + 0x4000;
            int16_t next = cs_sat_i16(cs_sar15(value), &saturations);
            state[row * CS_MAMBA_WIDTH + n] = next;
            dot += (int64_t)next * c[n];
        }
        cs_store_wrapped_dot(dot, &dots[row], overflow_count);
    }
    return saturations;
}

static uint32_t cs_recurrent_i8_update(int8_t *state, const int8_t *bc,
    const int16_t *rc, int32_t *dots, uint32_t rows)
{
    const int8_t *b = bc;
    const int8_t *c = bc + CS_MAMBA_WIDTH;
    uint32_t saturations = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        int16_t r_q15 = rc[row * 2u];
        int16_t c_q15 = rc[row * 2u + 1u];
        int32_t dot = 0;
        for (uint32_t n = 0; n < CS_MAMBA_WIDTH; ++n) {
            int32_t value = (int32_t)state[row * CS_MAMBA_WIDTH + n] * r_q15 +
                (int32_t)b[n] * c_q15 + 0x4000;
            int8_t next = cs_sat_i8(cs_sar15(value), &saturations);
            state[row * CS_MAMBA_WIDTH + n] = next;
            dot += (int32_t)next * c[n];
        }
        dots[row] = dot;
    }
    return saturations;
}

static uint32_t cs_recurrent_i8_oracle(int8_t *state, const int8_t *bc,
    const int16_t *rc, int32_t *dots, uint32_t rows, uint32_t *overflow_count)
{
    const int8_t *b = bc;
    const int8_t *c = bc + CS_MAMBA_WIDTH;
    uint32_t saturations = 0;
    *overflow_count = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        int16_t r_q15 = rc[row * 2u];
        int16_t c_q15 = rc[row * 2u + 1u];
        int64_t dot = 0;
        for (uint32_t n = 0; n < CS_MAMBA_WIDTH; ++n) {
            int64_t value = (int64_t)state[row * CS_MAMBA_WIDTH + n] * r_q15 +
                (int64_t)b[n] * c_q15 + 0x4000;
            int8_t next = cs_sat_i8(cs_sar15(value), &saturations);
            state[row * CS_MAMBA_WIDTH + n] = next;
            dot += (int64_t)next * c[n];
        }
        cs_store_wrapped_dot(dot, &dots[row], overflow_count);
    }
    return saturations;
}

static uint32_t cs_hash_bytes(const void *data, uint32_t bytes, uint32_t hash)
{
    const uint8_t *p = data;
    for (uint32_t i = 0; i < bytes; ++i)
        hash = (hash ^ p[i]) * 16777619u;
    return hash;
}

static uint32_t cs_hash_sparse(const void *data, uint32_t bytes, uint32_t hash)
{
    const uint8_t *p = data;
    if (!bytes)
        return hash;
    const uint32_t samples = 64u;
    for (uint32_t i = 0; i < samples; ++i) {
        uint32_t index = (uint32_t)(((uint64_t)i * (bytes - 1u)) / (samples - 1u));
        hash = (hash ^ p[index]) * 16777619u;
    }
    return hash;
}

static uint32_t cs_recurrent_checksum(const void *state, uint32_t state_bytes,
    const int32_t *dots, uint32_t rows)
{
    uint32_t hash = cs_hash_bytes(state, state_bytes, 2166136261u);
    return cs_hash_bytes(dots, rows * sizeof(*dots), hash);
}

static uint32_t cs_compare_i16(const int16_t *a, const int16_t *b, uint32_t count)
{
    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < count; ++i)
        mismatches += a[i] != b[i];
    return mismatches;
}

static uint32_t cs_compare_i8(const int8_t *a, const int8_t *b, uint32_t count)
{
    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < count; ++i)
        mismatches += a[i] != b[i];
    return mismatches;
}

static uint32_t cs_compare_i32(const int32_t *a, const int32_t *b, uint32_t count)
{
    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < count; ++i)
        mismatches += a[i] != b[i];
    return mismatches;
}

static bool cs_recurrent_probe(bool expansion_pak, uint32_t case_begin,
    uint32_t case_end, uint32_t visible_first)
{
    const uint32_t state_elements = CS_MAMBA_ROWS * CS_MAMBA_WIDTH;
    const uint32_t state16_bytes = state_elements * sizeof(int16_t);
    const uint32_t state8_bytes = state_elements * sizeof(int8_t);
    int16_t *initial16 = malloc_uncached(state16_bytes);
    int16_t *rsp16 = malloc_uncached(state16_bytes);
    int16_t *oracle16 = malloc_uncached(state16_bytes);
    int16_t *bc16 = malloc_uncached(2u * CS_MAMBA_WIDTH * sizeof(int16_t));
    int16_t *rc = malloc_uncached(CS_MAMBA_ROWS * 2u * sizeof(int16_t));
    int32_t *dots16 = malloc_uncached(CS_MAMBA_ROWS * sizeof(int32_t));
    int32_t *oracle_dots16 = malloc_uncached(CS_MAMBA_ROWS * sizeof(int32_t));
    int8_t *initial8 = malloc_uncached(state8_bytes);
    int8_t *work8 = malloc_uncached(state8_bytes);
    int8_t *oracle8 = malloc_uncached(state8_bytes);
    int8_t *bc8 = malloc_uncached(2u * CS_MAMBA_WIDTH);
    int32_t *dots8 = malloc_uncached(CS_MAMBA_ROWS * sizeof(int32_t));
    int32_t *oracle_dots8 = malloc_uncached(CS_MAMBA_ROWS * sizeof(int32_t));
    const uint32_t scratch_bytes = 3u * state16_bytes + 3u * state8_bytes +
        2u * CS_MAMBA_WIDTH * sizeof(int16_t) + CS_MAMBA_ROWS * 2u * sizeof(int16_t) +
        4u * CS_MAMBA_ROWS * sizeof(int32_t) + 2u * CS_MAMBA_WIDTH +
        2u * CS_MAMBA_ROWS * sizeof(int32_t);
    bool ok = initial16 && rsp16 && oracle16 && bc16 && rc && dots16 &&
        oracle_dots16 && initial8 && work8 && oracle8 && bc8 && dots8 && oracle_dots8;
    if (!ok) {
        t64_hwtelemetry_logf("FOOTPRINT,recurrent,status=allocation_failed,scratch_bytes=%" PRIu32 "\n",
            scratch_bytes);
        goto cleanup;
    }

    for (uint32_t n = 0; n < CS_MAMBA_WIDTH; ++n) {
        int32_t b = (int32_t)((n * 1571u + 419u) % 4097u) - 2048;
        int32_t c = (int32_t)((n * 977u + 11u) % 769u) - 384;
        bc16[n] = (int16_t)b;
        bc16[CS_MAMBA_WIDTH + n] = (int16_t)c;
        bc8[n] = (int8_t)cs_sat_i8(cs_round_div_even(b, 256u), &(uint32_t){0});
        bc8[CS_MAMBA_WIDTH + n] = (int8_t)cs_sat_i8(cs_round_div_even(c, 256u), &(uint32_t){0});
    }
    for (uint32_t row = 0; row < CS_MAMBA_ROWS; ++row) {
        rc[row * 2u] = (int16_t)(30000u + (row * 17u) % 2768u);
        rc[row * 2u + 1u] = (int16_t)((int32_t)((row * 1789u + 0x5a5u) % 65535u) - 32767);
        for (uint32_t n = 0; n < CS_MAMBA_WIDTH; ++n) {
            uint32_t x = row * 0x9E3779B1u + n * 0x85EBCA6Bu + 0xC2B2AE35u;
            x ^= x >> 16;
            x *= 0x7FEB352Du;
            x ^= x >> 15;
            int16_t value = (int16_t)((int32_t)(x & 0xFFFFu) - 32768);
            uint32_t index = row * CS_MAMBA_WIDTH + n;
            initial16[index] = value;
            initial8[index] = (int8_t)cs_sat_i8(
                cs_round_div_even(value, 256u), &(uint32_t){0});
        }
    }

    const uint32_t reads16 = state16_bytes + CS_MAMBA_ROWS * 2u * sizeof(int16_t) +
        2u * CS_MAMBA_WIDTH * sizeof(int16_t);
    const uint32_t writes16 = state16_bytes + CS_MAMBA_ROWS * sizeof(int32_t);
    const uint32_t reads8 = state8_bytes + CS_MAMBA_ROWS * 2u * sizeof(int16_t) +
        2u * CS_MAMBA_WIDTH;
    const uint32_t writes8 = state8_bytes + CS_MAMBA_ROWS * sizeof(int32_t);
    bool rsp_ok = true;
    bool int8_ok = true;

    t64_hwtelemetry_logf("FOOTPRINT,recurrent,rows=%" PRIu32 ",width=%" PRIu32 ","
        "scratch_bytes=%" PRIu32 ",rdram_bytes=%d,expansion_pak=%u\n",
        CS_MAMBA_ROWS, CS_MAMBA_WIDTH, scratch_bytes, get_memory_size(),
        (unsigned)expansion_pak);

    for (uint32_t case_index = case_begin; case_index < case_end; ++case_index) {
        const uint32_t updates = cs_updates[case_index];
        t64_hwtelemetry_show_status("Recurrent state update",
            visible_first + case_index - case_begin, CS_TOTAL_CASES);
        memcpy(rsp16, initial16, state16_bytes);
        memcpy(oracle16, initial16, state16_bytes);
        memset(dots16, 0, CS_MAMBA_ROWS * sizeof(int32_t));
        memset(oracle_dots16, 0, CS_MAMBA_ROWS * sizeof(int32_t));
        uint64_t rsp_ticks = 0u;
        uint32_t segment_start = TICKS_READ();
        for (uint32_t i = 0; i < updates; ++i) {
            mamba_scan_submit(rsp16, bc16, rc, dots16, CS_MAMBA_ROWS);
            rspq_wait();
            if (((i + 1u) % CS_WATCHDOG_UPDATE_INTERVAL) == 0u ||
                i + 1u == updates) {
                rsp_ticks += (uint32_t)(TICKS_READ() - segment_start);
                t64_hwtelemetry_heartbeat();
                segment_start = TICKS_READ();
            }
        }

        uint32_t overflow16 = 0;
        uint32_t saturation16 = 0;
        uint64_t oracle_ticks16 = 0u;
        segment_start = TICKS_READ();
        for (uint32_t i = 0; i < updates; ++i) {
            saturation16 += cs_recurrent_i16_oracle(oracle16, bc16, rc,
                oracle_dots16, CS_MAMBA_ROWS, &overflow16);
            if (((i + 1u) % CS_WATCHDOG_UPDATE_INTERVAL) == 0u ||
                i + 1u == updates) {
                oracle_ticks16 += (uint32_t)(TICKS_READ() - segment_start);
                t64_hwtelemetry_heartbeat();
                segment_start = TICKS_READ();
            }
        }
        uint32_t state_mismatches16 = cs_compare_i16(rsp16, oracle16, state_elements);
        uint32_t dot_mismatches16 = cs_compare_i32(dots16, oracle_dots16, CS_MAMBA_ROWS);
        uint32_t checksum16 = cs_recurrent_checksum(rsp16, state16_bytes,
            dots16, CS_MAMBA_ROWS);
        rsp_ok &= state_mismatches16 == 0 && dot_mismatches16 == 0 && overflow16 == 0;
        t64_hwtelemetry_logf("RECURRENT,format=int16_q15,engine=RSP,rows=%" PRIu32 ","
            "width=%" PRIu32 ",updates=%" PRIu32 ",state_bytes=%" PRIu32 ","
            "bytes_read_per_update=%" PRIu32 ",bytes_written_per_update=%" PRIu32 ","
            "ticks_total=%" PRIu64 ",ticks_per_update=%" PRIu64 ","
            "ticks_per_row_update_x1000=%" PRIu64 ",oracle_ticks=%" PRIu64 ","
            "oracle_state_mismatches=%" PRIu32 ",oracle_dot_mismatches=%" PRIu32 ","
            "dot_overflows=%" PRIu32 ",saturation_events=%" PRIu32 ",checksum=%08" PRIx32 "\n",
            CS_MAMBA_ROWS, CS_MAMBA_WIDTH, updates, state16_bytes,
            reads16, writes16, rsp_ticks, rsp_ticks / updates,
            (rsp_ticks * 1000u) / ((uint64_t)updates * CS_MAMBA_ROWS),
            oracle_ticks16, state_mismatches16, dot_mismatches16,
            overflow16, saturation16, checksum16);

        memcpy(work8, initial8, state8_bytes);
        memcpy(oracle8, initial8, state8_bytes);
        memset(dots8, 0, CS_MAMBA_ROWS * sizeof(int32_t));
        memset(oracle_dots8, 0, CS_MAMBA_ROWS * sizeof(int32_t));
        uint32_t saturations8_fast = 0;
        uint64_t ticks8 = 0u;
        segment_start = TICKS_READ();
        for (uint32_t i = 0; i < updates; ++i) {
            saturations8_fast += cs_recurrent_i8_update(work8, bc8, rc,
                dots8, CS_MAMBA_ROWS);
            if (((i + 1u) % CS_WATCHDOG_UPDATE_INTERVAL) == 0u ||
                i + 1u == updates) {
                ticks8 += (uint32_t)(TICKS_READ() - segment_start);
                t64_hwtelemetry_heartbeat();
                segment_start = TICKS_READ();
            }
        }

        uint32_t overflow8 = 0;
        uint32_t saturation8 = 0;
        uint64_t oracle_ticks8 = 0u;
        segment_start = TICKS_READ();
        for (uint32_t i = 0; i < updates; ++i) {
            saturation8 += cs_recurrent_i8_oracle(oracle8, bc8, rc,
                oracle_dots8, CS_MAMBA_ROWS, &overflow8);
            if (((i + 1u) % CS_WATCHDOG_UPDATE_INTERVAL) == 0u ||
                i + 1u == updates) {
                oracle_ticks8 += (uint32_t)(TICKS_READ() - segment_start);
                t64_hwtelemetry_heartbeat();
                segment_start = TICKS_READ();
            }
        }
        uint32_t state_mismatches8 = cs_compare_i8(work8, oracle8, state_elements);
        uint32_t dot_mismatches8 = cs_compare_i32(dots8, oracle_dots8, CS_MAMBA_ROWS);
        uint32_t max_state_error = 0;
        uint64_t max_dot_error = 0;
        for (uint32_t i = 0; i < state_elements; ++i) {
            int32_t state_error = (int32_t)work8[i] * 256 - oracle16[i];
            uint32_t abs_state_error = (uint32_t)(state_error < 0 ? -state_error : state_error);
            if (abs_state_error > max_state_error)
                max_state_error = abs_state_error;
        }
        for (uint32_t row = 0; row < CS_MAMBA_ROWS; ++row) {
            int64_t dot_error = (int64_t)dots8[row] * 65536 - oracle_dots16[row];
            uint64_t abs_dot_error = (uint64_t)(dot_error < 0 ? -dot_error : dot_error);
            if (abs_dot_error > max_dot_error)
                max_dot_error = abs_dot_error;
        }
        uint32_t checksum8 = cs_recurrent_checksum(work8, state8_bytes,
            dots8, CS_MAMBA_ROWS);
        int8_ok &= state_mismatches8 == 0 && dot_mismatches8 == 0 &&
            overflow8 == 0 && saturations8_fast == saturation8;
        t64_hwtelemetry_logf("RECURRENT,format=int8_q7,engine=VR4300_C,rows=%" PRIu32 ","
            "width=%" PRIu32 ",updates=%" PRIu32 ",state_bytes=%" PRIu32 ","
            "bytes_read_per_update=%" PRIu32 ",bytes_written_per_update=%" PRIu32 ","
            "ticks_total=%" PRIu64 ",ticks_per_update=%" PRIu64 ","
            "ticks_per_row_update_x1000=%" PRIu64 ",oracle_ticks=%" PRIu64 ","
            "oracle_state_mismatches=%" PRIu32 ",oracle_dot_mismatches=%" PRIu32 ","
            "dot_overflows=%" PRIu32 ",saturation_events=%" PRIu32 ","
            "max_state_error_q15=%" PRIu32 ",max_dot_error_q30=%" PRIu64 ",checksum=%08" PRIx32 "\n",
            CS_MAMBA_ROWS, CS_MAMBA_WIDTH, updates, state8_bytes,
            reads8, writes8, ticks8, ticks8 / updates,
            (ticks8 * 1000u) / ((uint64_t)updates * CS_MAMBA_ROWS),
            oracle_ticks8, state_mismatches8, dot_mismatches8,
            overflow8, saturation8, max_state_error, max_dot_error, checksum8);
    }

cleanup:
    if (initial16) free_uncached(initial16);
    if (rsp16) free_uncached(rsp16);
    if (oracle16) free_uncached(oracle16);
    if (bc16) free_uncached(bc16);
    if (rc) free_uncached(rc);
    if (dots16) free_uncached(dots16);
    if (oracle_dots16) free_uncached(oracle_dots16);
    if (initial8) free_uncached(initial8);
    if (work8) free_uncached(work8);
    if (oracle8) free_uncached(oracle8);
    if (bc8) free_uncached(bc8);
    if (dots8) free_uncached(dots8);
    if (oracle_dots8) free_uncached(oracle_dots8);
    t64_hwtelemetry_logf("STATUS,recurrent_i16,%s\n", ok && rsp_ok ? "passed" : "failed");
    t64_hwtelemetry_logf("STATUS,recurrent_i8,%s\n", ok && int8_ok ? "passed" : "failed");
    return ok && rsp_ok && int8_ok;
}

typedef enum {
    CS_FORMAT_I2 = 0,
    CS_FORMAT_TERNARY = 1,
    CS_FORMAT_I4_ROW = 2,
} cs_format_t;

typedef struct {
    uint32_t rows;
    uint32_t k;
} cs_gemv_shape_t;

static const cs_gemv_shape_t cs_shapes[CS_PACK_SHAPES] = {
    {32u, 64u},
    {128u, 128u},
};

static const char *cs_format_name(cs_format_t format)
{
    switch (format) {
    case CS_FORMAT_I2: return "signed_i2_tc_row_scale";
    case CS_FORMAT_TERNARY: return "ternary_5trit_row_scale";
    default: return "signed_i4_row_scale";
    }
}

static uint32_t cs_format_row_bytes(cs_format_t format, uint32_t k)
{
    if (format == CS_FORMAT_I2)
        return (k + 3u) / 4u;
    if (format == CS_FORMAT_TERNARY)
        return (k + 4u) / 5u;
    return k / 2u;
}

static int16_t cs_source_weight(uint32_t row, uint32_t col)
{
    if (row == 0u)
        return 0;
    uint32_t x = row * 0x9E3779B1u + col * 0x85EBCA6Bu + 0x1234567u;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    if ((row + col * 7u) % 97u == 0u)
        return 0;
    return (int16_t)((int32_t)(x % 8193u) - 4096);
}

static uint32_t cs_abs_i32(int32_t value)
{
    return (uint32_t)(value < 0 ? -value : value);
}

static int8_t cs_quantize_weight(cs_format_t format, int16_t source,
    uint16_t scale_q13, uint32_t max_abs)
{
    int32_t value = source;
    if (format == CS_FORMAT_TERNARY) {
        uint32_t threshold = (max_abs + 1u) / 2u;
        if (cs_abs_i32(value) < threshold || threshold == 0u)
            return 0;
        return value < 0 ? -1 : 1;
    }
    int32_t quantized = cs_round_div_even(value, scale_q13);
    if (format == CS_FORMAT_I2) {
        if (quantized < -2) quantized = -2;
        if (quantized > 1) quantized = 1;
    } else {
        if (quantized < -7) quantized = -7;
        if (quantized > 7) quantized = 7;
    }
    return (int8_t)quantized;
}

static uint16_t cs_row_scale(cs_format_t format, uint32_t row, uint32_t k,
    uint32_t *max_abs_out)
{
    uint32_t max_abs = 0;
    for (uint32_t col = 0; col < k; ++col) {
        uint32_t magnitude = cs_abs_i32(cs_source_weight(row, col));
        if (magnitude > max_abs)
            max_abs = magnitude;
    }
    *max_abs_out = max_abs;
    if (!max_abs)
        return 0;
    if (format == CS_FORMAT_I2)
        return (uint16_t)((max_abs + 1u) / 2u);
    if (format == CS_FORMAT_I4_ROW)
        return (uint16_t)((max_abs + 3u) / 7u);

    uint32_t threshold = (max_abs + 1u) / 2u;
    uint32_t nonzero_count = 0;
    uint32_t abs_sum = 0;
    for (uint32_t col = 0; col < k; ++col) {
        int32_t source = cs_source_weight(row, col);
        uint32_t magnitude = cs_abs_i32(source);
        if (magnitude >= threshold) {
            ++nonzero_count;
            abs_sum += magnitude;
        }
    }
    return nonzero_count ? (uint16_t)((abs_sum + nonzero_count / 2u) / nonzero_count) : 0;
}

static void cs_set_i4_nibble(uint8_t *packed, uint32_t index, int8_t value)
{
    uint8_t nibble = (uint8_t)value & 0xFu;
    if (index & 1u)
        packed[index >> 1] = (uint8_t)((packed[index >> 1] & 0x0Fu) | (nibble << 4));
    else
        packed[index >> 1] = (uint8_t)((packed[index >> 1] & 0xF0u) | nibble);
}

static bool cs_build_packed_fixture(cs_format_t format, uint8_t *packed,
    uint16_t *scales, uint32_t rows, uint32_t k)
{
    uint32_t row_bytes = cs_format_row_bytes(format, k);
    memset(packed, 0, (size_t)rows * row_bytes);
    for (uint32_t row = 0; row < rows; ++row) {
        uint32_t max_abs = 0;
        uint16_t scale = cs_row_scale(format, row, k, &max_abs);
        scales[row] = scale;
        if (format == CS_FORMAT_TERNARY) {
            for (uint32_t base = 0; base < k; base += 5u) {
                uint32_t code = 0;
                uint32_t place = 1;
                for (uint32_t offset = 0; offset < 5u; ++offset) {
                    uint32_t col = base + offset;
                    int8_t q = col < k ? cs_quantize_weight(format,
                        cs_source_weight(row, col), scale, max_abs) : 0;
                    uint32_t trit = q < 0 ? 2u : (q > 0 ? 1u : 0u);
                    code += trit * place;
                    place *= 3u;
                }
                packed[row * row_bytes + base / 5u] = (uint8_t)code;
            }
        } else {
            for (uint32_t col = 0; col < k; ++col) {
                int8_t q = cs_quantize_weight(format,
                    cs_source_weight(row, col), scale, max_abs);
                if (format == CS_FORMAT_I2) {
                    uint8_t code = (uint8_t)(q + 2);
                    uint32_t byte_index = row * row_bytes + col / 4u;
                    packed[byte_index] |= (uint8_t)(code << ((col & 3u) * 2u));
                } else {
                    cs_set_i4_nibble(packed, row * k + col, q);
                }
            }
        }
    }
    return true;
}

static int8_t cs_packed_weight(const uint8_t *packed, cs_format_t format,
    uint32_t row, uint32_t col, uint32_t k)
{
    uint32_t row_bytes = cs_format_row_bytes(format, k);
    if (format == CS_FORMAT_I2) {
        uint8_t code = (packed[row * row_bytes + col / 4u] >> ((col & 3u) * 2u)) & 3u;
        return (int8_t)code - 2;
    }
    if (format == CS_FORMAT_TERNARY) {
        uint32_t code = packed[row * row_bytes + col / 5u];
        for (uint32_t i = 0; i < col % 5u; ++i)
            code /= 3u;
        uint32_t trit = code % 3u;
        return trit == 0u ? 0 : (trit == 1u ? 1 : -1);
    }
    uint8_t byte = packed[(row * k + col) / 2u];
    uint8_t nibble = (row * k + col) & 1u ? byte >> 4 : byte & 0xFu;
    return (int8_t)(nibble & 8u ? (int32_t)nibble - 16 : nibble);
}

static void cs_convert_to_i4(const uint8_t *packed, cs_format_t format,
    uint8_t *i4, uint32_t rows, uint32_t k)
{
    memset(i4, 0, (size_t)rows * k / 2u);
    if (format == CS_FORMAT_I4_ROW) {
        memcpy(i4, packed, (size_t)rows * k / 2u);
        return;
    }
    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t col = 0; col < k; ++col)
            cs_set_i4_nibble(i4, row * k + col,
                cs_packed_weight(packed, format, row, col, k));
}

static bool cs_packed_case(cs_format_t format, const cs_gemv_shape_t *shape)
{
    const uint32_t rows = shape->rows;
    const uint32_t k = shape->k;
    const uint32_t packed_bytes = rows * cs_format_row_bytes(format, k);
    const uint32_t scale_bytes = rows * sizeof(uint16_t);
    const uint32_t i4_bytes = rows * k / 2u;
    static uint32_t visible_case;
    ++visible_case;
    t64_hwtelemetry_show_status("Packed format conversion and GEMV",
        CS_PACK_FIRST_CASE + visible_case - 1u, CS_TOTAL_CASES);
    uint8_t *packed = malloc_uncached(packed_bytes);
    uint16_t *scales = malloc_uncached(scale_bytes);
    uint8_t *i4 = malloc_uncached(i4_bytes);
    int16_t *activation = malloc_uncached(k * sizeof(int16_t));
    int32_t *dots = malloc_uncached(rows * sizeof(int32_t));
    int64_t *scaled_outputs = malloc_uncached(rows * sizeof(int64_t));
    const uint32_t scratch_bytes = packed_bytes + scale_bytes + i4_bytes +
        k * sizeof(int16_t) + rows * sizeof(int32_t) + rows * sizeof(int64_t);
    bool ok = packed && scales && i4 && activation && dots && scaled_outputs;
    if (!ok) {
        t64_hwtelemetry_logf("PACKED,format=%s,rows=%" PRIu32 ",k=%" PRIu32 ","
            "status=allocation_failed,scratch_bytes=%" PRIu32 "\n",
            cs_format_name(format), rows, k, scratch_bytes);
        goto cleanup;
    }

    if (!cs_build_packed_fixture(format, packed, scales, rows, k)) {
        ok = false;
        t64_hwtelemetry_logf("PACKED,format=%s,rows=%" PRIu32 ",k=%" PRIu32 ","
            "status=fixture_failed,scratch_bytes=%" PRIu32 "\n",
            cs_format_name(format), rows, k, scratch_bytes);
        goto cleanup;
    }
    for (uint32_t col = 0; col < k; ++col)
        activation[col] = (int16_t)((int32_t)((col * 37u + 11u) % 255u) - 127);

    uint32_t start = TICKS_READ();
    for (uint32_t repeat = 0; repeat < CS_CONVERT_REPEATS; ++repeat)
        cs_convert_to_i4(packed, format, i4, rows, k);
    uint32_t convert_total_ticks = TICKS_READ() - start;
    uint32_t convert_ticks = convert_total_ticks / CS_CONVERT_REPEATS;

    start = TICKS_READ();
    for (uint32_t repeat = 0; repeat < CS_RSP_REPEATS; ++repeat) {
        gemv_i4_submit(i4, activation, dots, k, rows);
        rspq_wait();
    }
    uint32_t rsp_total_ticks = TICKS_READ() - start;
    uint32_t rsp_ticks = rsp_total_ticks / CS_RSP_REPEATS;

    uint32_t raw_dot_mismatches = 0;
    uint64_t max_output_error = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        int64_t direct_dot = 0;
        int64_t source_dot = 0;
        for (uint32_t col = 0; col < k; ++col) {
            int8_t q = cs_packed_weight(packed, format, row, col, k);
            int16_t a = activation[col];
            direct_dot += (int32_t)q * a;
            source_dot += (int32_t)cs_source_weight(row, col) * a;
        }
        if (direct_dot != dots[row])
            ++raw_dot_mismatches;
        scaled_outputs[row] = direct_dot * scales[row];
        int64_t source_scaled = source_dot;
        int64_t difference = scaled_outputs[row] - source_scaled;
        uint64_t abs_difference = (uint64_t)(difference < 0 ? -difference : difference);
        if (abs_difference > max_output_error)
            max_output_error = abs_difference;
    }
    start = TICKS_READ();
    uint32_t output_hash = cs_hash_bytes(scaled_outputs,
        rows * sizeof(int64_t), 2166136261u);
    uint32_t scale_ticks = TICKS_READ() - start;
    uint32_t rsp_read_bytes = i4_bytes + k * sizeof(int16_t);
    uint32_t rsp_write_bytes = rows * sizeof(int32_t);
    uint32_t weight_count = rows * k;
    uint32_t storage_bytes_milli_per_weight = weight_count ?
        ((packed_bytes + scale_bytes) * 1000u) / weight_count : 0u;
    uint32_t convert_ticks_milli_per_weight = weight_count ?
        (uint32_t)(((uint64_t)convert_ticks * 1000u) / weight_count) : 0u;
    uint32_t rsp_ticks_milli_per_weight = weight_count ?
        (uint32_t)(((uint64_t)rsp_ticks * 1000u) / weight_count) : 0u;
    ok = raw_dot_mismatches == 0;
    t64_hwtelemetry_logf("PACKED,format=%s,rows=%" PRIu32 ",k=%" PRIu32 ","
        "weights=%" PRIu32 ",source_bytes=%" PRIu32 ",metadata_bytes=%" PRIu32 ","
        "storage_bytes_milli_per_weight=%" PRIu32 ",converted_i4_bytes=%" PRIu32 ","
        "convert_ticks=%" PRIu32 ",convert_ticks_milli_per_weight=%" PRIu32 ","
        "rsp_ticks_per_call=%" PRIu32 ",rsp_ticks_milli_per_weight=%" PRIu32 ","
        "rsp_read_bytes=%" PRIu32 ",rsp_write_bytes=%" PRIu32 ",scale_ticks=%" PRIu32 ","
        "raw_dot_mismatches=%" PRIu32 ",max_output_error_q13=%" PRIu64 ","
        "checksum=%08" PRIx32 ",scratch_bytes=%" PRIu32 "\n",
        cs_format_name(format), rows, k, weight_count, packed_bytes, scale_bytes,
        storage_bytes_milli_per_weight, i4_bytes, convert_ticks,
        convert_ticks_milli_per_weight, rsp_ticks, rsp_ticks_milli_per_weight,
        rsp_read_bytes, rsp_write_bytes, scale_ticks, raw_dot_mismatches,
        max_output_error, output_hash, scratch_bytes);

cleanup:
    if (packed) free_uncached(packed);
    if (scales) free_uncached(scales);
    if (i4) free_uncached(i4);
    if (activation) free_uncached(activation);
    if (dots) free_uncached(dots);
    if (scaled_outputs) free_uncached(scaled_outputs);
    return ok;
}

static bool cs_packed_probe(void)
{
    bool ok = true;
    uint32_t max_scratch = 0;
    for (uint32_t shape_index = 0; shape_index < CS_PACK_SHAPES; ++shape_index) {
        const cs_gemv_shape_t *shape = &cs_shapes[shape_index];
        for (uint32_t format_index = 0; format_index < CS_PACK_FORMATS; ++format_index) {
            cs_format_t format = (cs_format_t)format_index;
            uint32_t scratch = shape->rows * cs_format_row_bytes(format, shape->k) +
                shape->rows * sizeof(uint16_t) + shape->rows * shape->k / 2u +
                shape->k * sizeof(int16_t) + shape->rows * sizeof(int32_t) +
                shape->rows * sizeof(int64_t);
            if (scratch > max_scratch)
                max_scratch = scratch;
            ok &= cs_packed_case(format, shape);
        }
    }
    t64_hwtelemetry_logf("FOOTPRINT,packed,peak_case_scratch_bytes=%" PRIu32 "\n",
        max_scratch);
    t64_hwtelemetry_logf("STATUS,packed_formats,%s\n", ok ? "passed" : "failed");
    return ok;
}

#define CS_MOE_BLOCKS 16u
#define CS_MOE_HIDDEN 384u
#define CS_MOE_ROUTED_EXPERTS 4u
#define CS_MOE_EXPERT_RECORD_BYTES 151040u
#define CS_MOE_DMA_CHUNK_BYTES (64u * 1024u)
#define CS_MOE_CASES 4u

typedef enum {
    CS_MOE_TOP1 = 0,
    CS_MOE_SHARED_STREAMED_TOP1 = 1,
    CS_MOE_SHARED_RESIDENT_TOP1 = 2,
    CS_MOE_TOP2 = 3,
} cs_moe_mode_t;

static const char *cs_moe_mode_name(cs_moe_mode_t mode)
{
    switch (mode) {
    case CS_MOE_TOP1: return "top1";
    case CS_MOE_SHARED_STREAMED_TOP1: return "shared_streamed_plus_top1";
    case CS_MOE_SHARED_RESIDENT_TOP1: return "shared_resident_plus_top1";
    default: return "top2";
    }
}

static void cs_moe_router_fixture(int16_t *weights, int16_t *hidden, uint32_t block)
{
    for (uint32_t i = 0; i < CS_MOE_HIDDEN; ++i) {
        uint32_t x = i * 0x9E3779B1u + block * 0x85EBCA6Bu + 0xC2B2AE35u;
        x ^= x >> 16;
        hidden[i] = (int16_t)((int32_t)(x & 0x7FFu) - 1024);
    }
    for (uint32_t e = 0; e < CS_MOE_ROUTED_EXPERTS; ++e) {
        for (uint32_t i = 0; i < CS_MOE_HIDDEN; ++i) {
            uint32_t x = e * 0x27D4EB2Du + i * 0x165667B1u + 0xD3A2646Cu;
            x ^= x >> 15;
            weights[e * CS_MOE_HIDDEN + i] =
                (int16_t)((int32_t)(x & 0x3FFu) - 512);
        }
    }
}

static void cs_moe_route(const int16_t *weights, const int16_t *hidden,
    uint32_t *first, uint32_t *second)
{
    int64_t scores[CS_MOE_ROUTED_EXPERTS];
    for (uint32_t e = 0; e < CS_MOE_ROUTED_EXPERTS; ++e) {
        int64_t score = 0;
        for (uint32_t i = 0; i < CS_MOE_HIDDEN; ++i)
            score += (int32_t)weights[e * CS_MOE_HIDDEN + i] * hidden[i];
        scores[e] = score;
    }
    uint32_t a = 0, b = 1;
    if (scores[b] > scores[a]) { uint32_t t = a; a = b; b = t; }
    for (uint32_t e = 2; e < CS_MOE_ROUTED_EXPERTS; ++e) {
        if (scores[e] > scores[a]) {
            b = a;
            a = e;
        } else if (scores[e] > scores[b]) {
            b = e;
        }
    }
    *first = a;
    *second = b;
}

static bool cs_moe_probe(bool burnin, uint32_t mode_begin, uint32_t mode_end,
    uint32_t visible_first)
{
    int ret = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base = ret == DFS_ESUCCESS ? dfs_rom_addr("codesign_experts.bin") : 0u;
    int asset_size = ret == DFS_ESUCCESS ? dfs_rom_size("codesign_experts.bin") : 0;
    if (!base || asset_size < (int)(8u * CS_MOE_EXPERT_RECORD_BYTES)) {
        t64_hwtelemetry_logf("MOE,status=asset_missing,dfs=%d,base=%08" PRIx32
            ",bytes=%d\n", ret, base, asset_size);
        t64_hwtelemetry_logf("STATUS,moe_access,failed\n");
        return false;
    }

    uint8_t *buffer_storage = malloc_uncached(CS_MOE_EXPERT_RECORD_BYTES + 1u);
    uint8_t *buffer = buffer_storage ? buffer_storage + (base & 1u) : NULL;
    int16_t *weights = malloc_uncached(
        CS_MOE_ROUTED_EXPERTS * CS_MOE_HIDDEN * sizeof(int16_t));
    int16_t *hidden = malloc_uncached(CS_MOE_HIDDEN * sizeof(int16_t));
    if (!buffer || !weights || !hidden) {
        t64_hwtelemetry_logf("MOE,status=allocation_failed,record_bytes=%u\n",
            (unsigned)CS_MOE_EXPERT_RECORD_BYTES);
        if (buffer_storage) free_uncached(buffer_storage);
        if (weights) free_uncached(weights);
        if (hidden) free_uncached(hidden);
        t64_hwtelemetry_logf("STATUS,moe_access,failed\n");
        return false;
    }

    t64_hwtelemetry_logf(
        "MOE_DMA_ALIGNMENT,pi_base=%08" PRIx32 ",pi_parity=%u,ram_parity=%u\n",
        base, (unsigned)(base & 1u), (unsigned)((uintptr_t)buffer & 1u));

    bool ok = true;
    for (uint32_t mode_index = mode_begin; mode_index < mode_end; ++mode_index) {
        cs_moe_mode_t mode = (cs_moe_mode_t)mode_index;
        if (burnin) {
            t64_hwtelemetry_show_substatus("Burn-in suite", 0u, 0u,
                "MoE full 16-block expert sweep",
                mode_index - mode_begin + 1u, mode_end - mode_begin);
        } else {
            t64_hwtelemetry_show_status("MoE router and expert access",
                visible_first + mode_index - mode_begin, CS_TOTAL_CASES);
        }

        uint64_t router_ticks = 0;
        uint64_t pi_ticks = 0;
        uint64_t issued_bytes = 0;
        uint32_t route_hist[CS_MOE_ROUTED_EXPERTS] = {0};
        uint32_t route_hash = 2166136261u;
        uint32_t data_hash = 2166136261u;
        uint64_t case_wall_ticks = 0u;

        uint32_t block_count = burnin ? CS_MOE_BLOCKS : CS_MOE_STANDARD_BLOCKS;
        for (uint32_t sample_index = 0; sample_index < block_count; ++sample_index) {
            uint32_t block = burnin ? sample_index : cs_moe_standard_blocks[sample_index];
            char subphase[96];
            snprintf(subphase, sizeof(subphase), "MoE %s: fixture block %u",
                cs_moe_mode_name(mode), (unsigned)block);
            t64_hwtelemetry_show_substatus(
                burnin ? "Burn-in suite" : "MoE router and expert access",
                burnin ? 0u : visible_first + mode_index - mode_begin,
                burnin ? 0u : CS_TOTAL_CASES, subphase,
                sample_index + 1u, block_count);
            uint32_t block_start = TICKS_READ();
            cs_moe_router_fixture(weights, hidden, block);
            uint32_t first = 0, second = 0;
            uint32_t t0 = TICKS_READ();
            cs_moe_route(weights, hidden, &first, &second);
            router_ticks += TICKS_READ() - t0;
            ++route_hist[first];
            route_hash = (route_hash ^ (first | (second << 8))) * 16777619u;

            uint32_t experts[3];
            uint32_t count = 0;
            if (mode == CS_MOE_SHARED_STREAMED_TOP1)
                experts[count++] = 0u;
            experts[count++] = first + 1u;
            if (mode == CS_MOE_TOP2)
                experts[count++] = second + 1u;

            for (uint32_t i = 0; i < count; ++i) {
                uint32_t offset = experts[i] * CS_MOE_EXPERT_RECORD_BYTES;
                uint32_t transfer_bytes = burnin ?
                    CS_MOE_EXPERT_RECORD_BYTES : CS_MOE_STANDARD_SAMPLE_BYTES;
                uint32_t remaining = transfer_bytes;
                uint32_t record_offset = 0u;
                while (remaining) {
                    uint32_t chunk = remaining < CS_MOE_DMA_CHUNK_BYTES ?
                        remaining : CS_MOE_DMA_CHUNK_BYTES;
                    data_cache_hit_invalidate(buffer + record_offset, chunk);
                    t0 = TICKS_READ();
                    dma_read_async(buffer + record_offset,
                        base + offset + record_offset, chunk);
                    dma_wait();
                    pi_ticks += TICKS_READ() - t0;
                    issued_bytes += chunk;
                    record_offset += chunk;
                    remaining -= chunk;

                    /*
                     * Physical SC64 testing exposed repeatable hangs in this
                     * probe's former 151040-byte single DMA.  Keep the PI work
                     * in the same 64 KiB neighborhood used by the rest of the
                     * Stage-4 streaming harness, and renew the host watchdog
                     * lease only after real forward progress.
                     */
                    t64_hwtelemetry_heartbeat();
                }
                data_hash = burnin ?
                    cs_hash_bytes(buffer, transfer_bytes, data_hash) :
                    cs_hash_sparse(buffer, transfer_bytes, data_hash);
            }
            case_wall_ticks += (uint32_t)(TICKS_READ() - block_start);
        }
        uint32_t wall_ticks = (uint32_t)case_wall_ticks;
        uint32_t expected_reads_per_block =
            mode == CS_MOE_SHARED_STREAMED_TOP1 || mode == CS_MOE_TOP2 ? 2u : 1u;
        uint32_t bytes_per_expert = burnin ?
            CS_MOE_EXPERT_RECORD_BYTES : CS_MOE_STANDARD_SAMPLE_BYTES;
        uint64_t expected_bytes =
            (uint64_t)block_count * expected_reads_per_block * bytes_per_expert;
        bool case_ok = issued_bytes == expected_bytes;
        ok &= case_ok;
        t64_hwtelemetry_logf("MOE,suite=%s,mode=%s,blocks=%u,block_selection=%s,hash_kind=%s,router_hidden=%u,routed_experts=%u,"
            "expert_record_bytes=%u,bytes_per_expert_sampled=%u,issued_bytes=%" PRIu64 ",router_ticks=%" PRIu64
            ",pi_ticks=%" PRIu64 ",wall_ticks=%" PRIu32
            ",route0=%" PRIu32 ",route1=%" PRIu32 ",route2=%" PRIu32
            ",route3=%" PRIu32 ",route_hash=%08" PRIx32 ",data_hash=%08" PRIx32
            ",status=%s\n",
            burnin ? "burnin" : "standard", cs_moe_mode_name(mode),
            (unsigned)block_count, burnin ? "0_through_15" : "0",
            burnin ? "full_fnv1a32" : "sparse64_fnv1a32",
            (unsigned)CS_MOE_HIDDEN,
            (unsigned)CS_MOE_ROUTED_EXPERTS, (unsigned)CS_MOE_EXPERT_RECORD_BYTES,
            (unsigned)bytes_per_expert, issued_bytes, router_ticks, pi_ticks, wall_ticks,
            route_hist[0], route_hist[1], route_hist[2], route_hist[3],
            route_hash, data_hash, case_ok ? "passed" : "failed");
    }

    free_uncached(buffer_storage);
    free_uncached(weights);
    free_uncached(hidden);
    t64_hwtelemetry_logf("FOOTPRINT,moe,router_bytes=%u,expert_buffer_bytes=%u,"
        "shared_resident_bytes=%u\n",
        (unsigned)(CS_MOE_ROUTED_EXPERTS * CS_MOE_HIDDEN * sizeof(int16_t)),
        (unsigned)CS_MOE_EXPERT_RECORD_BYTES, (unsigned)CS_MOE_EXPERT_RECORD_BYTES);
    t64_hwtelemetry_logf("STATUS,moe_access,%s\n", ok ? "passed" : "failed");
    return ok;
}

#define CS_ATTN_HEAD_DIM 64u
#define CS_ATTN_CONTEXT_CASES 4u
#define CS_ATTN_SHAPES 2u

typedef struct {
    const char *name;
    uint32_t q_heads;
    uint32_t kv_heads;
} cs_attn_shape_t;

static const uint32_t cs_attn_contexts[CS_ATTN_CONTEXT_CASES] = {
    32u, 128u, 256u, 512u
};

static const cs_attn_shape_t cs_attn_shapes[CS_ATTN_SHAPES] = {
    {"f1_gqa_8q_2kv", 8u, 2u},
    {"f3_gqa_6q_1kv", 6u, 1u},
};

#define CS_ATTN_MAX_Q_HEADS 8u
#define CS_ATTN_MAX_KV_HEADS 2u
#define CS_ATTN_MAX_CONTEXT 512u

static int8_t cs_attn_query_scratch[
    CS_ATTN_MAX_Q_HEADS * CS_ATTN_HEAD_DIM] __attribute__((aligned(16)));
static int8_t cs_attn_keys_scratch[
    CS_ATTN_MAX_KV_HEADS * CS_ATTN_MAX_CONTEXT * CS_ATTN_HEAD_DIM]
    __attribute__((aligned(16)));
static int8_t cs_attn_values_scratch[
    CS_ATTN_MAX_KV_HEADS * CS_ATTN_MAX_CONTEXT * CS_ATTN_HEAD_DIM]
    __attribute__((aligned(16)));
static float cs_attn_key_scale_scratch[
    CS_ATTN_MAX_KV_HEADS * CS_ATTN_MAX_CONTEXT] __attribute__((aligned(16)));
static float cs_attn_value_scale_scratch[
    CS_ATTN_MAX_KV_HEADS * CS_ATTN_MAX_CONTEXT] __attribute__((aligned(16)));
static float cs_attn_scores_scratch[
    CS_ATTN_MAX_Q_HEADS * CS_ATTN_MAX_CONTEXT] __attribute__((aligned(16)));
static float cs_attn_output_scratch[
    CS_ATTN_MAX_Q_HEADS * CS_ATTN_HEAD_DIM] __attribute__((aligned(16)));

static bool cs_attention_case(const cs_attn_shape_t *shape, uint32_t context,
    uint32_t visible_case)
{
    const uint32_t q_count = shape->q_heads * CS_ATTN_HEAD_DIM;
    const uint32_t kv_count = shape->kv_heads * context * CS_ATTN_HEAD_DIM;
    const uint32_t scale_count = shape->kv_heads * context;
    int8_t *query = (int8_t *)UncachedAddr(cs_attn_query_scratch);
    int8_t *keys = (int8_t *)UncachedAddr(cs_attn_keys_scratch);
    int8_t *values = (int8_t *)UncachedAddr(cs_attn_values_scratch);
    float *key_scale = (float *)UncachedAddr(cs_attn_key_scale_scratch);
    float *value_scale = (float *)UncachedAddr(cs_attn_value_scale_scratch);
    float *scores = (float *)UncachedAddr(cs_attn_scores_scratch);
    float *output = (float *)UncachedAddr(cs_attn_output_scratch);

    t64_hwtelemetry_show_status("GQA attention context scaling",
        visible_case, CS_TOTAL_CASES);

    for (uint32_t i = 0; i < q_count; ++i)
        query[i] = (int8_t)((int32_t)((i * 29u + 7u) % 255u) - 127);
    for (uint32_t i = 0; i < kv_count; ++i) {
        keys[i] = (int8_t)((int32_t)((i * 17u + 31u) % 255u) - 127);
        values[i] = (int8_t)((int32_t)((i * 43u + 11u) % 255u) - 127);
    }
    for (uint32_t i = 0; i < scale_count; ++i) {
        key_scale[i] = 1.0f / (64.0f + (float)(i & 15u));
        value_scale[i] = 1.0f / (48.0f + (float)(i & 7u));
    }
    memset(output, 0, q_count * sizeof(float));

    uint32_t start = TICKS_READ();
    for (uint32_t qh = 0; qh < shape->q_heads; ++qh) {
        uint32_t kvh = (qh * shape->kv_heads) / shape->q_heads;
        const int8_t *q = query + qh * CS_ATTN_HEAD_DIM;
        for (uint32_t t = 0; t < context; ++t) {
            const int8_t *k = keys +
                ((size_t)kvh * context + t) * CS_ATTN_HEAD_DIM;
            int32_t dot = 0;
            for (uint32_t d = 0; d < CS_ATTN_HEAD_DIM; ++d)
                dot += (int32_t)q[d] * k[d];
            scores[qh * context + t] =
                (float)dot * key_scale[kvh * context + t] * (1.0f / 8.0f);
        }
    }
    uint32_t dot_ticks = TICKS_READ() - start;

    start = TICKS_READ();
    for (uint32_t qh = 0; qh < shape->q_heads; ++qh) {
        float *row = scores + qh * context;
        float maximum = row[0];
        for (uint32_t t = 1; t < context; ++t)
            if (row[t] > maximum) maximum = row[t];
        float sum = 0.0f;
        for (uint32_t t = 0; t < context; ++t) {
            row[t] = expf(row[t] - maximum);
            sum += row[t];
        }
        float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (uint32_t t = 0; t < context; ++t)
            row[t] *= inv;
    }
    uint32_t softmax_ticks = TICKS_READ() - start;

    start = TICKS_READ();
    for (uint32_t qh = 0; qh < shape->q_heads; ++qh) {
        uint32_t kvh = (qh * shape->kv_heads) / shape->q_heads;
        float *out = output + qh * CS_ATTN_HEAD_DIM;
        const float *prob = scores + qh * context;
        for (uint32_t t = 0; t < context; ++t) {
            const int8_t *v = values +
                ((size_t)kvh * context + t) * CS_ATTN_HEAD_DIM;
            float scale = value_scale[kvh * context + t];
            float p = prob[t] * scale;
            for (uint32_t d = 0; d < CS_ATTN_HEAD_DIM; ++d)
                out[d] += p * (float)v[d];
        }
    }
    uint32_t value_ticks = TICKS_READ() - start;
    uint32_t total_ticks = dot_ticks + softmax_ticks + value_ticks;
    uint32_t checksum = cs_hash_bytes(output, q_count * sizeof(float), 2166136261u);
    uint32_t resident_kv_bytes =
        2u * kv_count + 2u * scale_count * sizeof(float);
    uint32_t logical_kv_read_bytes =
        shape->q_heads * context *
        (2u * CS_ATTN_HEAD_DIM + 2u * sizeof(float));
    t64_hwtelemetry_logf("ATTENTION,shape=%s,q_heads=%" PRIu32
        ",kv_heads=%" PRIu32 ",head_dim=%u,context=%" PRIu32
        ",resident_kv_bytes=%" PRIu32 ",logical_kv_read_bytes=%" PRIu32
        ",dot_ticks=%" PRIu32 ",softmax_ticks=%" PRIu32
        ",value_ticks=%" PRIu32 ",total_ticks=%" PRIu32
        ",ticks_per_context_x1000=%" PRIu32 ",checksum=%08" PRIx32
        ",status=passed\n",
        shape->name, shape->q_heads, shape->kv_heads,
        (unsigned)CS_ATTN_HEAD_DIM, context, resident_kv_bytes,
        logical_kv_read_bytes, dot_ticks, softmax_ticks, value_ticks,
        total_ticks, context ? (uint32_t)(((uint64_t)total_ticks * 1000u) / context) : 0u,
        checksum);

    return true;
}

static bool cs_attention_probe(void)
{
    bool ok = true;
    uint32_t visible = CS_ATTENTION_FIRST_CASE - 1u;
    for (uint32_t shape_index = 0; shape_index < CS_ATTN_SHAPES; ++shape_index) {
        for (uint32_t context_index = 0; context_index < CS_ATTN_CONTEXT_CASES;
             ++context_index) {
            ++visible;
            ok &= cs_attention_case(&cs_attn_shapes[shape_index],
                cs_attn_contexts[context_index], visible);
        }
    }
    t64_hwtelemetry_logf("STATUS,attention_scaling,%s\n",
        ok ? "passed" : "failed");
    return ok;
}


#define CS_TOPO_ASSET "codesign_experts.bin"
#define CS_TOPO_CHUNK (16u * 1024u)
#define CS_TOPO_SAMPLE_BYTES_PER_MATRIX (16u * 1024u)
#define CS_TOPO_HIDDEN 512u
#define CS_TOPO_INTERMEDIATE 1408u
#define CS_LOOP_BLOCK_BYTES (512u * 1024u)
#define CS_LOOP_SAMPLE_BYTES (16u * 1024u)
#define CS_LOOP_REPEATS 8u
#define CS_VOCAB_ROW_BYTES (CS_TOPO_HIDDEN / 2u)
#define CS_VOCAB_MAX_SAMPLE_BYTES (64u * 1024u)

static uint8_t cs_stage4_pi_scratch[CS_TOPO_CHUNK] __attribute__((aligned(16)));
static float cs_ffn_gate_scratch[CS_TOPO_INTERMEDIATE] __attribute__((aligned(16)));
static float cs_ffn_up_scratch[CS_TOPO_INTERMEDIATE] __attribute__((aligned(16)));

static uint32_t cs_rate_milli_mb_s(uint64_t bytes, uint64_t ticks)
{
    if (!ticks)
        return 0u;
    return (uint32_t)((bytes * (uint64_t)TICKS_PER_SECOND * 1000u) /
        (ticks * 1000000u));
}

typedef struct {
    uint64_t ticks;
    uint32_t hash;
} cs_stream_result_t;

static cs_stream_result_t cs_stream_sequential(uint32_t base, uint32_t asset_bytes,
    uint8_t *buffer, uint32_t buffer_bytes, uint32_t bytes)
{
    uint32_t remaining = bytes;
    uint32_t offset = 0u;
    cs_stream_result_t result = {
        .ticks = 0u,
        .hash = 2166136261u,
    };
    while (remaining) {
        uint32_t chunk = remaining < buffer_bytes ? remaining : buffer_bytes;
        if (offset + chunk > asset_bytes)
            offset = 0u;
        data_cache_hit_invalidate(buffer, chunk);
        uint32_t start = TICKS_READ();
        dma_read_async(buffer, base + offset, chunk);
        dma_wait();
        result.ticks += (uint32_t)(TICKS_READ() - start);
        result.hash = cs_hash_bytes(buffer, chunk, result.hash);
        offset += chunk;
        remaining -= chunk;
    }
    return result;
}

static bool cs_ffn_topology_probe(uint32_t base, uint32_t asset_bytes)
{
    const uint32_t matrix_bytes =
        (CS_TOPO_HIDDEN * CS_TOPO_INTERMEDIATE) / 2u;
    const uint32_t plain_bytes = 2u * matrix_bytes;
    const uint32_t swiglu_bytes = 3u * matrix_bytes;
    uint8_t *buffer = (uint8_t *)UncachedAddr(cs_stage4_pi_scratch);
    float *gate = (float *)UncachedAddr(cs_ffn_gate_scratch);
    float *up = (float *)UncachedAddr(cs_ffn_up_scratch);

    for (uint32_t i = 0; i < CS_TOPO_INTERMEDIATE; ++i) {
        gate[i] = ((float)((int32_t)((i * 29u + 7u) % 257u) - 128)) / 32.0f;
        up[i] = ((float)((int32_t)((i * 47u + 11u) % 257u) - 128)) / 32.0f;
    }

    bool ok = true;
    for (uint32_t kind = 0; kind < 2u; ++kind) {
        uint32_t visible_case = CS_STAGE4_FIRST_CASE + kind;
        const char *name = kind ? "swiglu_3mat" : "silu_2mat";
        uint32_t matrices = kind ? 3u : 2u;
        uint32_t weight_bytes = kind ? swiglu_bytes : plain_bytes;
        char subphase[96];
        snprintf(subphase, sizeof(subphase), "FFN %s: prepare fixture", name);
        t64_hwtelemetry_show_substatus("Architecture motif: FFN topology",
            visible_case, CS_TOTAL_CASES, subphase, 1u, 3u);
        uint32_t sampled_weight_bytes =
            matrices * CS_TOPO_SAMPLE_BYTES_PER_MATRIX;
        if (sampled_weight_bytes > weight_bytes)
            sampled_weight_bytes = weight_bytes;
        uint64_t pi_ticks = 0u;
        uint32_t weight_hash = 0u;
        snprintf(subphase, sizeof(subphase), "FFN %s: PI sample", name);
        t64_hwtelemetry_show_substatus("Architecture motif: FFN topology",
            visible_case, CS_TOTAL_CASES, subphase, 2u, 3u);
        {
            cs_stream_result_t stream = cs_stream_sequential(base, asset_bytes, buffer, CS_TOPO_CHUNK,
            sampled_weight_bytes);
            pi_ticks = stream.ticks;
            weight_hash = stream.hash;
        }
        t64_hwtelemetry_heartbeat();

        snprintf(subphase, sizeof(subphase), "FFN %s: elementwise", name);
        t64_hwtelemetry_show_substatus("Architecture motif: FFN topology",
            visible_case, CS_TOTAL_CASES, subphase, 3u, 3u);
        uint32_t start = TICKS_READ();
        float checksum = 0.0f;
        for (uint32_t i = 0; i < CS_TOPO_INTERMEDIATE; ++i) {
            float g = gate[i];
            float silu = g / (1.0f + expf(-g));
            float y = kind ? silu * up[i] : silu;
            checksum += y * (float)((i & 7u) + 1u);
        }
        uint32_t elementwise_ticks = TICKS_READ() - start;
        uint32_t checksum_bits = 0u;
        memcpy(&checksum_bits, &checksum, sizeof(checksum_bits));
        t64_hwtelemetry_logf(
            "FFN_TOPOLOGY,name=%s,hidden=%u,intermediate=%u,matrices=%u,"
            "weight_bytes=%" PRIu32 ",sampled_weight_bytes=%" PRIu32
            ",pi_ticks=%" PRIu64 ",pi_rate_milli_MB_s=%" PRIu32
            ",elementwise_ticks=%" PRIu32
            ",weight_hash=%08" PRIx32 ",checksum=%08" PRIx32 ",status=passed\n",
            name, (unsigned)CS_TOPO_HIDDEN, (unsigned)CS_TOPO_INTERMEDIATE,
            matrices, weight_bytes, sampled_weight_bytes, pi_ticks,
            cs_rate_milli_mb_s(sampled_weight_bytes, pi_ticks), elementwise_ticks,
            weight_hash, checksum_bits);
    }

    t64_hwtelemetry_logf("STATUS,ffn_topology,%s\n", ok ? "passed" : "failed");
    return ok;
}

static bool cs_looped_depth_probe(uint32_t base, uint32_t asset_bytes)
{
    uint8_t *block = (uint8_t *)UncachedAddr(cs_stage4_pi_scratch);
    bool ok = true;
    for (uint32_t resident = 0; resident < 2u; ++resident) {
        t64_hwtelemetry_show_status("Architecture motif: looped depth",
            CS_STAGE4_FIRST_CASE + 2u + resident, CS_TOTAL_CASES);
        uint64_t pi_ticks = 0u;
        uint64_t issued_bytes = 0u;
        uint64_t touch_ticks = 0u;
        uint32_t hash = 2166136261u;
        if (resident) {
            uint64_t once_ticks = 0u;
            uint32_t once_hash = 0u;
            {
                cs_stream_result_t stream = cs_stream_sequential(base, asset_bytes, block,
                CS_LOOP_SAMPLE_BYTES, CS_LOOP_SAMPLE_BYTES);
                once_ticks = stream.ticks;
                once_hash = stream.hash;
            }
            pi_ticks += once_ticks;
            issued_bytes += CS_LOOP_SAMPLE_BYTES;
        }
        uint32_t wall_start = TICKS_READ();
        for (uint32_t loop = 0; loop < CS_LOOP_REPEATS; ++loop) {
            if (!resident) {
                uint64_t loop_ticks = 0u;
                uint32_t loop_hash = 0u;
                {
                    cs_stream_result_t stream = cs_stream_sequential(base, asset_bytes, block,
                    CS_LOOP_SAMPLE_BYTES, CS_LOOP_SAMPLE_BYTES);
                    loop_ticks = stream.ticks;
                    loop_hash = stream.hash;
                }
                pi_ticks += loop_ticks;
                issued_bytes += CS_LOOP_SAMPLE_BYTES;
            }
            uint32_t start = TICKS_READ();
            hash = cs_hash_bytes(block, CS_LOOP_SAMPLE_BYTES, hash);
            touch_ticks += (uint32_t)(TICKS_READ() - start);
        }
        uint32_t wall_ticks = TICKS_READ() - wall_start;
        t64_hwtelemetry_logf(
            "LOOPED_DEPTH,mode=%s,block_bytes=%u,sampled_block_bytes=%u,loops=%u,"
            "logical_effective_bytes=%" PRIu64 ",issued_bytes=%" PRIu64
            ",pi_ticks=%" PRIu64 ",pi_rate_milli_MB_s=%" PRIu32
            ",touch_ticks=%" PRIu64 ",wall_ticks=%" PRIu32
            ",checksum=%08" PRIx32 ",status=passed\n",
            resident ? "resident_once" : "stream_each_loop",
            (unsigned)CS_LOOP_BLOCK_BYTES, (unsigned)CS_LOOP_SAMPLE_BYTES,
            (unsigned)CS_LOOP_REPEATS,
            (uint64_t)CS_LOOP_BLOCK_BYTES * CS_LOOP_REPEATS,
            issued_bytes, pi_ticks, cs_rate_milli_mb_s(issued_bytes, pi_ticks),
            touch_ticks, wall_ticks, hash);
    }
    t64_hwtelemetry_logf("STATUS,looped_depth,%s\n", ok ? "passed" : "failed");
    return ok;
}

static bool cs_vocab_head_probe(uint32_t base, uint32_t asset_bytes)
{
    uint8_t *buffer = (uint8_t *)UncachedAddr(cs_stage4_pi_scratch);
    bool ok = true;
    static const uint32_t vocabs[] = {8192u, 16384u, 32768u};
    for (uint32_t i = 0; i < 3u; ++i) {
        t64_hwtelemetry_show_status("Architecture motif: vocabulary head",
            CS_STAGE4_FIRST_CASE + 4u + i, CS_TOTAL_CASES);
        uint32_t vocab = vocabs[i];
        uint32_t logical_bytes = vocab * CS_VOCAB_ROW_BYTES;
        uint32_t sampled_bytes = 16u * 1024u << i;
        if (sampled_bytes > CS_VOCAB_MAX_SAMPLE_BYTES)
            sampled_bytes = CS_VOCAB_MAX_SAMPLE_BYTES;
        if (sampled_bytes > logical_bytes)
            sampled_bytes = logical_bytes;
        uint32_t sampled_rows = sampled_bytes / CS_VOCAB_ROW_BYTES;
        uint64_t ticks = 0u;
        uint32_t hash = 0u;
        {
            cs_stream_result_t stream = cs_stream_sequential(base, asset_bytes, buffer, CS_TOPO_CHUNK,
            sampled_bytes);
            ticks = stream.ticks;
            hash = stream.hash;
        }
        t64_hwtelemetry_logf(
            "VOCAB_HEAD,mode=full_sequential,vocab=%" PRIu32
            ",hidden=%u,row_bytes=%u,logical_rows=%" PRIu32
            ",sampled_rows=%" PRIu32 ",logical_issued_bytes=%" PRIu32
            ",issued_bytes=%" PRIu32 ",pi_ticks=%" PRIu64
            ",pi_rate_milli_MB_s=%" PRIu32 ",checksum=%08" PRIx32
            ",status=passed\n",
            vocab, (unsigned)CS_TOPO_HIDDEN, (unsigned)CS_VOCAB_ROW_BYTES,
            vocab, sampled_rows, logical_bytes, sampled_bytes, ticks,
            cs_rate_milli_mb_s(sampled_bytes, ticks), hash);
    }

    static const uint32_t shortlist_sizes[] = {64u, 256u};
    uint32_t asset_rows = asset_bytes / CS_VOCAB_ROW_BYTES;
    if (!asset_rows) {
        t64_hwtelemetry_logf("STATUS,vocab_head,failed\n");
        return false;
    }
    for (uint32_t si = 0; si < 2u; ++si) {
        t64_hwtelemetry_show_status("Architecture motif: vocabulary shortlist",
            CS_STAGE4_FIRST_CASE + 7u + si, CS_TOTAL_CASES);
        uint32_t rows = shortlist_sizes[si];
        uint64_t ticks = 0u;
        uint32_t hash = 2166136261u;
        uint32_t seed = 0xC001D00Du ^ rows;
        for (uint32_t row = 0; row < rows; ++row) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            uint32_t vocab_row = seed % 32768u;
            uint32_t fixture_row = vocab_row % asset_rows;
            uint32_t off = fixture_row * CS_VOCAB_ROW_BYTES;
            data_cache_hit_invalidate(buffer, CS_VOCAB_ROW_BYTES);
            uint32_t start = TICKS_READ();
            dma_read_async(buffer, base + off, CS_VOCAB_ROW_BYTES);
            dma_wait();
            ticks += (uint32_t)(TICKS_READ() - start);
            hash = cs_hash_bytes(buffer, CS_VOCAB_ROW_BYTES, hash);
        }
        uint32_t bytes = rows * CS_VOCAB_ROW_BYTES;
        t64_hwtelemetry_logf(
            "VOCAB_HEAD,mode=random_shortlist,vocab=32768,hidden=%u,row_bytes=%u,"
            "rows_read=%" PRIu32 ",issued_bytes=%" PRIu32
            ",pi_ticks=%" PRIu64 ",pi_rate_milli_MB_s=%" PRIu32
            ",checksum=%08" PRIx32 ",status=passed\n",
            (unsigned)CS_TOPO_HIDDEN, (unsigned)CS_VOCAB_ROW_BYTES, rows,
            bytes, ticks, cs_rate_milli_mb_s(bytes, ticks), hash);
    }

    {
        t64_hwtelemetry_show_status("Architecture motif: clustered vocabulary",
            CS_STAGE4_FIRST_CASE + 9u, CS_TOTAL_CASES);
        const uint32_t rows = 256u;
        const uint32_t bytes = rows * CS_VOCAB_ROW_BYTES;
        if (asset_rows < rows) {
            t64_hwtelemetry_logf("STATUS,vocab_head,failed\n");
            return false;
        }
        const uint32_t fixture_start =
            4096u % (asset_rows - rows + 1u);
        const uint32_t off = fixture_start * CS_VOCAB_ROW_BYTES;
        uint64_t ticks = 0u;
        uint32_t hash = 2166136261u;
        uint32_t remaining = bytes;
        uint32_t copied = 0u;
        while (remaining) {
            uint32_t chunk = remaining < CS_TOPO_CHUNK ? remaining : CS_TOPO_CHUNK;
            data_cache_hit_invalidate(buffer, chunk);
            uint32_t start = TICKS_READ();
            dma_read_async(buffer, base + off + copied, chunk);
            dma_wait();
            ticks += (uint32_t)(TICKS_READ() - start);
            hash = cs_hash_bytes(buffer, chunk, hash);
            copied += chunk;
            remaining -= chunk;
            t64_hwtelemetry_heartbeat();
        }
        t64_hwtelemetry_logf(
            "VOCAB_HEAD,mode=clustered_shortlist,vocab=32768,hidden=%u,row_bytes=%u,"
            "rows_read=%u,issued_bytes=%u,pi_ticks=%" PRIu64
            ",pi_rate_milli_MB_s=%" PRIu32 ",checksum=%08" PRIx32
            ",status=passed\n",
            (unsigned)CS_TOPO_HIDDEN, (unsigned)CS_VOCAB_ROW_BYTES,
            (unsigned)rows, (unsigned)bytes, ticks,
            cs_rate_milli_mb_s(bytes, ticks), hash);
    }

    t64_hwtelemetry_logf("STATUS,vocab_head,%s\n", ok ? "passed" : "failed");
    return ok;
}


#define CS_LOCAL_REPEATS 64u
#define CS_LOCAL_MAX_KERNEL 7u
#define CS_LINEAR_MAX_HEADS 8u
#define CS_LINEAR_MAX_DIM 64u
#define CS_LINEAR_REPEATS 8u
#define CS_MTP_BLOCK_BYTES (512u * 1024u)
#define CS_MTP_SAMPLE_BYTES (16u * 1024u)

static bool cs_local_mixer_probe(void)
{
    const uint32_t hidden = CS_TOPO_HIDDEN;
    const uint32_t max_elems = hidden * CS_LOCAL_MAX_KERNEL;
    int16_t *history = malloc_uncached(max_elems * sizeof(int16_t));
    int16_t *weights = malloc_uncached(max_elems * sizeof(int16_t));
    int32_t *out = malloc_uncached(hidden * sizeof(int32_t));
    if (!history || !weights || !out) {
        if (history) free_uncached(history);
        if (weights) free_uncached(weights);
        if (out) free_uncached(out);
        t64_hwtelemetry_logf("STATUS,local_mixer,failed\n");
        return false;
    }

    for (uint32_t i = 0; i < max_elems; ++i) {
        history[i] = (int16_t)((int32_t)((i * 29u + 7u) & 255u) - 128);
        weights[i] = (int16_t)((int32_t)((i * 13u + 3u) & 31u) - 16);
    }

    static const uint32_t kernels[] = {3u, 7u};
    for (uint32_t ci = 0; ci < 2u; ++ci) {
        const uint32_t kernel = kernels[ci];
        t64_hwtelemetry_show_status("Architecture motif: local mixer",
            CS_STAGE4_FIRST_CASE + 10u + ci, CS_TOTAL_CASES);
        uint32_t checksum = 2166136261u;
        uint32_t start = TICKS_READ();
        for (uint32_t rep = 0; rep < CS_LOCAL_REPEATS; ++rep) {
            for (uint32_t h = 0; h < hidden; ++h) {
                int32_t acc = 0;
                for (uint32_t k = 0; k < kernel; ++k) {
                    uint32_t idx = k * hidden + h;
                    acc += (int32_t)history[idx] * (int32_t)weights[idx];
                }
                out[h] = acc;
                checksum ^= (uint32_t)acc + rep * UINT32_C(0x9e3779b9);
                checksum *= 16777619u;
            }
        }
        uint32_t ticks = TICKS_READ() - start;
        uint64_t macs = (uint64_t)CS_LOCAL_REPEATS * hidden * kernel;
        uint32_t state_bytes = hidden * kernel * sizeof(int16_t);
        uint32_t weight_bytes = state_bytes;
        t64_hwtelemetry_logf(
            "LOCAL_MIXER,kind=depthwise_conv,hidden=%u,kernel=%u,repeats=%u,"
            "macs=%" PRIu64 ",state_bytes=%u,weight_bytes=%u,output_bytes=%u,"
            "ticks=%" PRIu32 ",ticks_per_repeat=%" PRIu32
            ",checksum=%08" PRIx32
            ",scope=cpu_scalar_structural_reference,status=passed\n",
            hidden, kernel, (unsigned)CS_LOCAL_REPEATS, macs,
            state_bytes, weight_bytes, hidden * (unsigned)sizeof(int32_t),
            ticks, ticks / CS_LOCAL_REPEATS, checksum);
    }

    free_uncached(history);
    free_uncached(weights);
    free_uncached(out);
    t64_hwtelemetry_logf("STATUS,local_mixer,passed\n");
    return true;
}

static int16_t cs_linear_state_clamp(int32_t x)
{
    if (x > 32767) return 32767;
    if (x < -32768) return -32768;
    return (int16_t)x;
}

static bool cs_linear_state_probe(void)
{
    const uint32_t max_state =
        CS_LINEAR_MAX_HEADS * CS_LINEAR_MAX_DIM * CS_LINEAR_MAX_DIM;
    const uint32_t max_vec = CS_LINEAR_MAX_HEADS * CS_LINEAR_MAX_DIM;
    int16_t *state = malloc_uncached(max_state * sizeof(int16_t));
    int16_t *q = malloc_uncached(max_vec * sizeof(int16_t));
    int16_t *k = malloc_uncached(max_vec * sizeof(int16_t));
    int16_t *v = malloc_uncached(max_vec * sizeof(int16_t));
    int32_t *out = malloc_uncached(max_vec * sizeof(int32_t));
    if (!state || !q || !k || !v || !out) {
        if (state) free_uncached(state);
        if (q) free_uncached(q);
        if (k) free_uncached(k);
        if (v) free_uncached(v);
        if (out) free_uncached(out);
        t64_hwtelemetry_logf("STATUS,linear_state,failed\n");
        return false;
    }

    struct { uint32_t heads, dim; } shapes[] = {{4u, 32u}, {8u, 64u}};
    for (uint32_t ci = 0; ci < 2u; ++ci) {
        const uint32_t heads = shapes[ci].heads;
        const uint32_t dim = shapes[ci].dim;
        const uint32_t state_elems = heads * dim * dim;
        const uint32_t vec_elems = heads * dim;
        t64_hwtelemetry_show_status("Architecture motif: linear state",
            CS_STAGE4_FIRST_CASE + 12u + ci, CS_TOTAL_CASES);

        for (uint32_t i = 0; i < state_elems; ++i)
            state[i] = (int16_t)((int32_t)((i * 11u + 5u) & 127u) - 64);
        for (uint32_t i = 0; i < vec_elems; ++i) {
            q[i] = (int16_t)((int32_t)((i * 7u + 3u) & 63u) - 32);
            k[i] = (int16_t)((int32_t)((i * 5u + 9u) & 63u) - 32);
            v[i] = (int16_t)((int32_t)((i * 3u + 1u) & 63u) - 32);
        }

        uint32_t checksum = 2166136261u;
        uint32_t start = TICKS_READ();
        for (uint32_t rep = 0; rep < CS_LINEAR_REPEATS; ++rep) {
            memset(out, 0, vec_elems * sizeof(int32_t));
            for (uint32_t h = 0; h < heads; ++h) {
                for (uint32_t i = 0; i < dim; ++i) {
                    int32_t qi = q[h * dim + i];
                    int32_t ki = k[h * dim + i];
                    for (uint32_t j = 0; j < dim; ++j) {
                        uint32_t idx = (h * dim + i) * dim + j;
                        int32_t delta = (ki * (int32_t)v[h * dim + j]) >> 5;
                        int32_t next = ((int32_t)state[idx] * 127 + delta) >> 7;
                        int16_t s16 = cs_linear_state_clamp(next);
                        state[idx] = s16;
                        out[h * dim + j] += qi * (int32_t)s16;
                    }
                }
            }
            checksum = cs_hash_bytes((const uint8_t *)out,
                vec_elems * sizeof(int32_t), checksum);
        }
        uint32_t ticks = TICKS_READ() - start;
        uint32_t state_bytes = state_elems * sizeof(int16_t);
        uint32_t vector_bytes = 3u * vec_elems * sizeof(int16_t);
        uint64_t macs_per_update = 2ull * state_elems;
        uint64_t state_rw_bytes = 2ull * state_bytes;
        t64_hwtelemetry_logf(
            "LINEAR_STATE,kind=deltanet_shape,heads=%u,dim=%u,repeats=%u,"
            "state_bytes=%u,vector_bytes=%u,state_rw_bytes_per_update=%" PRIu64
            ",macs_per_update=%" PRIu64 ",ticks=%" PRIu32
            ",ticks_per_update=%" PRIu32 ",checksum=%08" PRIx32
            ",scope=cpu_scalar_state_update_and_read,status=passed\n",
            heads, dim, (unsigned)CS_LINEAR_REPEATS, state_bytes, vector_bytes,
            state_rw_bytes, macs_per_update, ticks,
            ticks / CS_LINEAR_REPEATS, checksum);
    }

    free_uncached(state);
    free_uncached(q);
    free_uncached(k);
    free_uncached(v);
    free_uncached(out);
    t64_hwtelemetry_logf("STATUS,linear_state,passed\n");
    return true;
}

static bool cs_mtp_verify_probe(uint32_t base, uint32_t asset_bytes)
{
    uint8_t *block = malloc_uncached(CS_MTP_SAMPLE_BYTES);
    if (!block) {
        t64_hwtelemetry_logf("STATUS,mtp_verify,failed\n");
        return false;
    }

    static const uint32_t tokens_cases[] = {2u, 4u};
    bool ok = true;
    for (uint32_t ci = 0; ci < 2u; ++ci) {
        uint32_t tokens = tokens_cases[ci];
        t64_hwtelemetry_show_status("Architecture motif: MTP verification",
            CS_STAGE4_FIRST_CASE + 14u + ci, CS_TOTAL_CASES);

        for (uint32_t reuse = 0; reuse < 2u; ++reuse) {
            uint64_t pi_ticks = 0u;
            uint64_t issued_bytes = 0u;
            uint64_t touch_ticks = 0u;
            uint32_t checksum = 2166136261u;
            uint32_t wall_start = TICKS_READ();

            if (reuse) {
                uint64_t once_ticks = 0u;
                uint32_t once_hash = 0u;
                {
                    cs_stream_result_t stream = cs_stream_sequential(base, asset_bytes, block,
                    CS_MTP_SAMPLE_BYTES, CS_MTP_SAMPLE_BYTES);
                    once_ticks = stream.ticks;
                    once_hash = stream.hash;
                }
                pi_ticks += once_ticks;
                issued_bytes += CS_MTP_SAMPLE_BYTES;
            }

            for (uint32_t token = 0; token < tokens; ++token) {
                if (!reuse) {
                    uint64_t stream_ticks = 0u;
                    uint32_t stream_hash = 0u;
                    {
                        cs_stream_result_t stream = cs_stream_sequential(base, asset_bytes, block,
                        CS_MTP_SAMPLE_BYTES, CS_MTP_SAMPLE_BYTES);
                        stream_ticks = stream.ticks;
                        stream_hash = stream.hash;
                    }
                    pi_ticks += stream_ticks;
                    issued_bytes += CS_MTP_SAMPLE_BYTES;
                }
                uint32_t t0 = TICKS_READ();
                checksum = cs_hash_bytes(block, CS_MTP_SAMPLE_BYTES,
                    checksum ^ token);
                touch_ticks += (uint32_t)(TICKS_READ() - t0);
            }
            uint32_t wall_ticks = TICKS_READ() - wall_start;
            uint64_t effective_bytes = (uint64_t)CS_MTP_BLOCK_BYTES * tokens;
            t64_hwtelemetry_logf(
                "MTP_VERIFY,mode=%s,tokens=%u,block_bytes=%u,sampled_block_bytes=%u,"
                "effective_weight_bytes=%" PRIu64 ",issued_bytes=%" PRIu64
                ",issued_bytes_per_token=%" PRIu64 ",pi_ticks=%" PRIu64
                ",pi_rate_milli_MB_s=%" PRIu32 ",touch_ticks=%" PRIu64
                ",wall_ticks=%" PRIu32 ",checksum=%08" PRIx32
                ",scope=streaming_reuse_only_no_model_projection,status=passed\n",
                reuse ? "stream_once_reuse" : "restream_each_token",
                tokens, (unsigned)CS_MTP_BLOCK_BYTES,
                (unsigned)CS_MTP_SAMPLE_BYTES, effective_bytes,
                issued_bytes, issued_bytes / tokens, pi_ticks,
                cs_rate_milli_mb_s(issued_bytes, pi_ticks), touch_ticks,
                wall_ticks, checksum);
        }
    }

    free_uncached(block);
    t64_hwtelemetry_logf("STATUS,mtp_verify,%s\n", ok ? "passed" : "failed");
    return ok;
}


#if T64_MODEL_CODESIGN_BURNIN
static void cs_burnin_progress(const char *subphase, uint32_t completed,
    uint32_t total, uint64_t elapsed_ticks, uint32_t *last_minute)
{
    uint32_t minute = (uint32_t)(elapsed_ticks /
        ((uint64_t)TICKS_PER_SECOND * CS_BURNIN_PROGRESS_SECONDS));
    if (minute <= *last_minute)
        return;
    *last_minute = minute;
    char label[96];
    snprintf(label, sizeof(label), "%s - elapsed %u min", subphase,
        (unsigned)minute);
    t64_hwtelemetry_show_substatus("Burn-in suite", 0u, 0u, label,
        completed, total);
    t64_hwtelemetry_logf(
        "BURNIN_PROGRESS,phase=%s,completed=%" PRIu32
        ",total=%" PRIu32 ",elapsed_minutes=%" PRIu32 "\n",
        subphase, completed, total, minute);
    t64_hwtelemetry_heartbeat();
}

static bool cs_recurrent_burnin(void)
{
    const uint32_t state_elements = CS_MAMBA_ROWS * CS_MAMBA_WIDTH;
    const uint32_t state16_bytes = state_elements * sizeof(int16_t);
    const uint32_t state8_bytes = state_elements * sizeof(int8_t);
    int16_t *state16 = malloc_uncached(state16_bytes);
    int16_t *bc16 = malloc_uncached(2u * CS_MAMBA_WIDTH * sizeof(int16_t));
    int16_t *rc = malloc_uncached(CS_MAMBA_ROWS * 2u * sizeof(int16_t));
    int32_t *dots16 = malloc_uncached(CS_MAMBA_ROWS * sizeof(int32_t));
    int8_t *state8 = malloc_uncached(state8_bytes);
    int8_t *bc8 = malloc_uncached(2u * CS_MAMBA_WIDTH);
    int32_t *dots8 = malloc_uncached(CS_MAMBA_ROWS * sizeof(int32_t));
    bool ok = state16 && bc16 && rc && dots16 && state8 && bc8 && dots8;
    if (!ok) {
        t64_hwtelemetry_logf("BURNIN_RECURRENCE,status=allocation_failed\n");
        goto cleanup;
    }

    for (uint32_t n = 0; n < CS_MAMBA_WIDTH; ++n) {
        int32_t b = (int32_t)((n * 1571u + 419u) % 4097u) - 2048;
        int32_t c = (int32_t)((n * 977u + 11u) % 769u) - 384;
        bc16[n] = (int16_t)b;
        bc16[CS_MAMBA_WIDTH + n] = (int16_t)c;
        bc8[n] = (int8_t)cs_sat_i8(cs_round_div_even(b, 256u), &(uint32_t){0});
        bc8[CS_MAMBA_WIDTH + n] = (int8_t)cs_sat_i8(
            cs_round_div_even(c, 256u), &(uint32_t){0});
    }
    for (uint32_t row = 0; row < CS_MAMBA_ROWS; ++row) {
        rc[row * 2u] = (int16_t)(30000u + (row * 17u) % 2768u);
        rc[row * 2u + 1u] = (int16_t)(
            (int32_t)((row * 1789u + 0x5a5u) % 65535u) - 32767);
        for (uint32_t n = 0; n < CS_MAMBA_WIDTH; ++n) {
            uint32_t x = row * 0x9E3779B1u + n * 0x85EBCA6Bu + 0xC2B2AE35u;
            x ^= x >> 16;
            x *= 0x7FEB352Du;
            x ^= x >> 15;
            int16_t value = (int16_t)((int32_t)(x & 0xFFFFu) - 32768);
            uint32_t index = row * CS_MAMBA_WIDTH + n;
            state16[index] = value;
            state8[index] = (int8_t)cs_sat_i8(
                cs_round_div_even(value, 256u), &(uint32_t){0});
        }
    }
    memset(dots16, 0, CS_MAMBA_ROWS * sizeof(int32_t));
    memset(dots8, 0, CS_MAMBA_ROWS * sizeof(int32_t));

    t64_hwtelemetry_show_substatus("Burn-in suite", 0u, 0u,
        "Recurrent INT16 RSP - elapsed 0 min", 0u,
        CS_BURNIN_RECURRENT_UPDATES);
    uint64_t rsp_ticks = 0u;
    uint64_t elapsed_ticks = 0u;
    uint32_t minute = 0u;
    for (uint32_t i = 0; i < CS_BURNIN_RECURRENT_UPDATES; ++i) {
        uint32_t start = TICKS_READ();
        mamba_scan_submit(state16, bc16, rc, dots16, CS_MAMBA_ROWS);
        rspq_wait();
        uint32_t delta = TICKS_READ() - start;
        rsp_ticks += delta;
        elapsed_ticks += delta;
        cs_burnin_progress("recurrent_int16_rsp", i + 1u,
            CS_BURNIN_RECURRENT_UPDATES, elapsed_ticks, &minute);
    }
    uint32_t checksum16 = cs_recurrent_checksum(
        state16, state16_bytes, dots16, CS_MAMBA_ROWS);
    t64_hwtelemetry_logf(
        "BURNIN_RECURRENCE,engine=RSP,format=int16_q15,updates=%u,"
        "ticks_total=%" PRIu64 ",ticks_per_update=%" PRIu64
        ",checksum=%08" PRIx32 ",status=passed\n",
        (unsigned)CS_BURNIN_RECURRENT_UPDATES, rsp_ticks,
        rsp_ticks / CS_BURNIN_RECURRENT_UPDATES, checksum16);

    t64_hwtelemetry_show_substatus("Burn-in suite", 0u, 0u,
        "Recurrent INT8 CPU - elapsed 0 min", 0u,
        CS_BURNIN_RECURRENT_UPDATES);
    uint64_t cpu_ticks = 0u;
    elapsed_ticks = 0u;
    minute = 0u;
    uint32_t saturations = 0u;
    for (uint32_t i = 0; i < CS_BURNIN_RECURRENT_UPDATES; ++i) {
        uint32_t start = TICKS_READ();
        saturations += cs_recurrent_i8_update(
            state8, bc8, rc, dots8, CS_MAMBA_ROWS);
        uint32_t delta = TICKS_READ() - start;
        cpu_ticks += delta;
        elapsed_ticks += delta;
        cs_burnin_progress("recurrent_int8_cpu", i + 1u,
            CS_BURNIN_RECURRENT_UPDATES, elapsed_ticks, &minute);
    }
    uint32_t checksum8 = cs_recurrent_checksum(
        state8, state8_bytes, dots8, CS_MAMBA_ROWS);
    t64_hwtelemetry_logf(
        "BURNIN_RECURRENCE,engine=VR4300_C,format=int8_q7,updates=%u,"
        "ticks_total=%" PRIu64 ",ticks_per_update=%" PRIu64
        ",saturation_events=%" PRIu32 ",checksum=%08" PRIx32
        ",status=passed\n",
        (unsigned)CS_BURNIN_RECURRENT_UPDATES, cpu_ticks,
        cpu_ticks / CS_BURNIN_RECURRENT_UPDATES, saturations, checksum8);

cleanup:
    if (state16) free_uncached(state16);
    if (bc16) free_uncached(bc16);
    if (rc) free_uncached(rc);
    if (dots16) free_uncached(dots16);
    if (state8) free_uncached(state8);
    if (bc8) free_uncached(bc8);
    if (dots8) free_uncached(dots8);
    return ok;
}

#endif

static bool cs_architecture_motif_probe(void)
{
    int ret = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base = ret == DFS_ESUCCESS ? dfs_rom_addr(CS_TOPO_ASSET) : 0u;
    int asset_size = ret == DFS_ESUCCESS ? dfs_rom_size(CS_TOPO_ASSET) : 0;
    if (!base || asset_size < (int)CS_LOOP_BLOCK_BYTES) {
        t64_hwtelemetry_logf(
            "ARCH_MOTIF,status=asset_missing,dfs=%d,base=%08" PRIx32
            ",bytes=%d\n", ret, base, asset_size);
        t64_hwtelemetry_logf("STATUS,architecture_motifs,failed\n");
        return false;
    }
    t64_hwtelemetry_logf(
        "NOTE,architecture_motifs=structural_access_stage;projection_gemv_cost_is_"
        "measured_by_primitive_probes;full_composition_is_stage5\n");
    t64_hwtelemetry_logf(
        "FOOTPRINT,architecture_motifs,fixture_bytes=%d,stream_buffer_bytes=%u,"
        "loop_resident_bytes=%u,vocab_row_bytes=%u\n",
        asset_size, (unsigned)CS_TOPO_CHUNK, (unsigned)CS_LOOP_BLOCK_BYTES,
        (unsigned)CS_VOCAB_ROW_BYTES);
    bool ffn_ok = cs_ffn_topology_probe(base, (uint32_t)asset_size);
    bool loop_ok = cs_looped_depth_probe(base, (uint32_t)asset_size);
    bool vocab_ok = cs_vocab_head_probe(base, (uint32_t)asset_size);
    bool local_ok = cs_local_mixer_probe();
    bool linear_ok = cs_linear_state_probe();
    bool mtp_ok = cs_mtp_verify_probe(base, (uint32_t)asset_size);
    bool ok = ffn_ok && loop_ok && vocab_ok && local_ok && linear_ok && mtp_ok;
    t64_hwtelemetry_logf("STATUS,architecture_motifs,%s\n",
        ok ? "passed" : "failed");
    return ok;
}

bool t64_codesign_probe_run(bool expansion_pak)
{
    t64_hwtelemetry_logf("META,schema=15,kind=codesign_probe,ticks_per_second=%" PRIu32 ","
        "rdram_bytes=%d,expansion_pak=%u,compiler=%s,burnin=%u\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(), (unsigned)expansion_pak,
        __VERSION__, (unsigned)T64_MODEL_CODESIGN_BURNIN);
    t64_hwtelemetry_logf("NOTE,recurrent=i16_q15_RSP_vs_i8_q7_VR4300_C;N=64;rows=768;"
        "standard_updates=1,16,64,128;128_update_case_runs_at_case_34;1024_update_stability_is_burnin_only;"
        "state_traffic_is_theoretical_payload_bytes\n");
    t64_hwtelemetry_logf(
        "NOTE,moe_standard_block=0;bytes_per_expert_sampled=%u;"
        "all_moe_modes_run_at_cases_35_to_38;"
        "full_expert_records_and_16_block_route_distribution_are_burnin_only\n",
        (unsigned)CS_MOE_STANDARD_SAMPLE_BYTES);
    t64_hwtelemetry_logf("NOTE,packed=i2_signed_twos_complement[-2,1],"
        "ternary=5_base3_trits_per_byte, i4=signed_row_scaled[-7,7];"
        "outputs_are_Q13_integer_units;RSP_timing_includes_submit_and_wait\n");
    bool recurrent_fast_ok = cs_recurrent_probe(
        expansion_pak, 0u, CS_FAST_RECURRENT_CASES, 1u);
    bool packed_ok = cs_packed_probe();
    bool attention_ok = cs_attention_probe();
    bool architecture_ok = cs_architecture_motif_probe();
    bool recurrent_tail_ok = cs_recurrent_probe(
        expansion_pak, CS_FAST_RECURRENT_CASES, CS_UPDATE_CASES,
        CS_DEFERRED_RECURRENT_CASE);
    bool moe_tail_ok = cs_moe_probe(
        false, 0u, CS_MOE_CASES, CS_DEFERRED_MOE_FIRST_CASE);
    bool ok = recurrent_fast_ok && packed_ok && attention_ok &&
        architecture_ok && recurrent_tail_ok && moe_tail_ok;
    t64_hwtelemetry_logf("STATUS,codesign_probe_standard,%s\n",
        ok ? "passed" : "failed");
#if T64_MODEL_CODESIGN_BURNIN
    t64_hwtelemetry_logf("BURNIN_BEGIN,recurrent_updates=%u,moe_blocks=%u,"
        "progress_interval_seconds=%u\n",
        (unsigned)CS_BURNIN_RECURRENT_UPDATES, (unsigned)CS_MOE_BLOCKS,
        (unsigned)CS_BURNIN_PROGRESS_SECONDS);
    bool burnin_recurrent_ok = cs_recurrent_burnin();
    bool burnin_moe_ok = cs_moe_probe(true, 0u, CS_MOE_CASES, 0u);
    bool burnin_ok = burnin_recurrent_ok && burnin_moe_ok;
    t64_hwtelemetry_logf("STATUS,codesign_burnin,%s\n",
        burnin_ok ? "passed" : "failed");
    ok &= burnin_ok;
#else
    t64_hwtelemetry_logf("STATUS,codesign_burnin,skipped\n");
#endif
    t64_hwtelemetry_logf("STATUS,codesign_probe,%s\n", ok ? "passed" : "failed");
    return ok;
}
