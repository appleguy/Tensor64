#include <libdragon.h>

#include <inttypes.h>
#include <malloc.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "model_trace.h"
#include "rsp/gemv.h"
#include "rsp/gemv_i4.h"

#define TRACE_WIDTH 128u
#define TRACE_HIDDEN 256u
#define TRACE_LAYERS 6u
#define TRACE_MODELS 6u
#define TRACE_MATRIX_COUNT 3u
#define TRACE_FILE "model_traces.bin"
#define TRACE_MAGIC "T64MTRC1"
#define TRACE_VERSION 1u

enum { TRACE_GATE = 0, TRACE_UP = 1, TRACE_DOWN = 2 };

typedef struct {
    uint32_t rows;
    uint32_t k;
    uint32_t bits;
    uint8_t *weights_i4;
    int16_t *weights_i8_i16;
    float *scales;
    int32_t *dot;
    rspq_block_t *block;
} trace_matrix_t;

typedef struct {
    int8_t *input_i8;
    int16_t *input_i16;
    int8_t *hidden_i8;
    int16_t *hidden_i16;
    int32_t *gate_dot;
    int32_t *up_dot;
    int32_t *down_dot;
    int32_t *oracle;
    float *gate_f32;
    float *up_f32;
    float *product_f32;
    float *output_f32;
    float *reference_fp32;
    float *reference_quant;
    uint8_t *weight_raw;
} trace_work_t;

typedef struct {
    uint32_t max_abs;
    uint32_t mismatches;
} trace_dot_result_t;

typedef struct {
    float max_abs;
    float rmse;
} trace_error_t;

int benchmark_dfs_init(void)
{
    static bool initialized;
    if (initialized)
        return DFS_ESUCCESS;
    int status = dfs_init(DFS_DEFAULT_LOCATION);
    if (status == DFS_ESUCCESS)
        initialized = true;
    return status;
}

static uint32_t read_be_u32(const uint8_t *bytes)
{
    return ((uint32_t)bytes[0] << 24) |
        ((uint32_t)bytes[1] << 16) |
        ((uint32_t)bytes[2] << 8) | bytes[3];
}

static float read_be_f32(const uint8_t *bytes)
{
    union { uint32_t u; float f; } value = { .u = read_be_u32(bytes) };
    return value.f;
}

static bool read_exact(uint32_t handle, void *buffer, uint32_t bytes)
{
    if (bytes > INT32_MAX)
        return false;
    int actual = dfs_read(buffer, 1, (int)bytes, handle);
    return actual == (int)bytes;
}

static bool read_u32(uint32_t handle, uint32_t *value)
{
    uint8_t raw[4];
    if (!read_exact(handle, raw, sizeof(raw)))
        return false;
    *value = read_be_u32(raw);
    return true;
}

static bool read_f32_array(uint32_t handle, float *values, uint32_t count)
{
    uint8_t raw[TRACE_HIDDEN * sizeof(float)];
    if (count > TRACE_HIDDEN || !read_exact(handle, raw, count * sizeof(float)))
        return false;
    for (uint32_t i = 0; i < count; ++i)
        values[i] = read_be_f32(raw + i * sizeof(float));
    return true;
}

static void bytes_to_hex(const uint8_t *bytes, uint32_t count, char *hex)
{
    static const char digits[] = "0123456789abcdef";
    for (uint32_t i = 0; i < count; ++i) {
        hex[2u * i] = digits[bytes[i] >> 4];
        hex[2u * i + 1u] = digits[bytes[i] & 0x0Fu];
    }
    hex[2u * count] = '\0';
}

static bool trace_work_allocate(trace_work_t *work)
{
    /* dfs_read performs cache maintenance on its destination; keep its buffers cached. */
    work->input_i8 = malloc(TRACE_WIDTH * sizeof(int8_t));
    work->input_i16 = malloc_uncached(TRACE_WIDTH * sizeof(int16_t));
    work->hidden_i8 = malloc_uncached(TRACE_HIDDEN * sizeof(int8_t));
    work->hidden_i16 = malloc_uncached(TRACE_HIDDEN * sizeof(int16_t));
    work->gate_dot = malloc_uncached(TRACE_HIDDEN * sizeof(int32_t));
    work->up_dot = malloc_uncached(TRACE_HIDDEN * sizeof(int32_t));
    work->down_dot = malloc_uncached(TRACE_WIDTH * sizeof(int32_t));
    work->oracle = malloc_uncached(TRACE_HIDDEN * sizeof(int32_t));
    work->gate_f32 = malloc(TRACE_HIDDEN * sizeof(float));
    work->up_f32 = malloc(TRACE_HIDDEN * sizeof(float));
    work->product_f32 = malloc(TRACE_HIDDEN * sizeof(float));
    work->output_f32 = malloc(TRACE_WIDTH * sizeof(float));
    work->reference_fp32 = malloc(TRACE_WIDTH * sizeof(float));
    work->reference_quant = malloc(TRACE_WIDTH * sizeof(float));
    work->weight_raw = malloc(TRACE_WIDTH * TRACE_HIDDEN);
    return work->input_i8 && work->input_i16 && work->hidden_i8 &&
        work->hidden_i16 && work->gate_dot && work->up_dot &&
        work->down_dot && work->oracle && work->gate_f32 && work->up_f32 &&
        work->product_f32 && work->output_f32 && work->reference_fp32 &&
        work->reference_quant && work->weight_raw;
}

static void trace_work_free(trace_work_t *work)
{
    if (work->input_i8) free(work->input_i8);
    if (work->input_i16) free_uncached(work->input_i16);
    if (work->hidden_i8) free_uncached(work->hidden_i8);
    if (work->hidden_i16) free_uncached(work->hidden_i16);
    if (work->gate_dot) free_uncached(work->gate_dot);
    if (work->up_dot) free_uncached(work->up_dot);
    if (work->down_dot) free_uncached(work->down_dot);
    if (work->oracle) free_uncached(work->oracle);
    if (work->gate_f32) free(work->gate_f32);
    if (work->up_f32) free(work->up_f32);
    if (work->product_f32) free(work->product_f32);
    if (work->output_f32) free(work->output_f32);
    if (work->reference_fp32) free(work->reference_fp32);
    if (work->reference_quant) free(work->reference_quant);
    if (work->weight_raw) free(work->weight_raw);
    memset(work, 0, sizeof(*work));
}

static void trace_matrix_free(trace_matrix_t *matrix)
{
    if (matrix->block)
        rspq_block_free(matrix->block);
    if (matrix->weights_i4)
        free_uncached(matrix->weights_i4);
    if (matrix->weights_i8_i16)
        free_uncached(matrix->weights_i8_i16);
    if (matrix->scales)
        free(matrix->scales);
    memset(matrix, 0, sizeof(*matrix));
}

static bool trace_matrix_read(uint32_t handle, trace_matrix_t *matrix,
    trace_work_t *work, uint32_t rows, uint32_t k, uint32_t bits,
    uint32_t *read_ticks, uint32_t *copy_ticks, uint32_t *expand_ticks)
{
    size_t elements = (size_t)rows * k;
    matrix->rows = rows;
    matrix->k = k;
    matrix->bits = bits;
    matrix->scales = malloc(rows * sizeof(float));
    if (!matrix->scales)
        return false;

    if (bits == 4) {
        matrix->weights_i4 = malloc_uncached(elements / 2u);
        if (!matrix->weights_i4)
            return false;
        uint32_t start = TICKS_READ();
        bool ok = read_exact(handle, work->weight_raw, elements / 2u) &&
            read_f32_array(handle, matrix->scales, rows);
        *read_ticks += TICKS_READ() - start;
        if (!ok)
            return false;
        start = TICKS_READ();
        memcpy(matrix->weights_i4, work->weight_raw, elements / 2u);
        *copy_ticks += TICKS_READ() - start;
    } else if (bits == 8) {
        matrix->weights_i8_i16 = malloc_uncached(elements * sizeof(int16_t));
        if (!matrix->weights_i8_i16)
            return false;
        uint32_t start = TICKS_READ();
        bool ok = read_exact(handle, work->weight_raw, elements) &&
            read_f32_array(handle, matrix->scales, rows);
        *read_ticks += TICKS_READ() - start;
        if (!ok)
            return false;
        const int8_t *weights_i8 = (const int8_t *)work->weight_raw;
        start = TICKS_READ();
        for (size_t i = 0; i < elements; ++i)
            matrix->weights_i8_i16[i] = weights_i8[i];
        *expand_ticks += TICKS_READ() - start;
    } else {
        return false;
    }
    return true;
}

static void trace_dot_i64(const trace_matrix_t *matrix,
    const int8_t *activation, int32_t *expected)
{
    for (uint32_t row = 0; row < matrix->rows; ++row) {
        int64_t accumulator = 0;
        size_t row_offset = (size_t)row * matrix->k;
        for (uint32_t col = 0; col < matrix->k; ++col) {
            int32_t weight;
            size_t index = row_offset + col;
            if (matrix->bits == 4) {
                uint8_t byte = matrix->weights_i4[index >> 1];
                uint8_t nibble = (index & 1u) ? byte >> 4 : byte & 0x0Fu;
                weight = (nibble & 8u) ? (int32_t)nibble - 16 : nibble;
            } else {
                weight = matrix->weights_i8_i16[index];
            }
            accumulator += (int64_t)weight * activation[col];
        }
        expected[row] = (int32_t)accumulator;
    }
}

static trace_dot_result_t trace_dot_compare(const trace_matrix_t *matrix,
    const int8_t *activation, const int32_t *actual, int32_t *expected)
{
    trace_dot_i64(matrix, activation, expected);
    trace_dot_result_t result = {0};
    for (uint32_t row = 0; row < matrix->rows; ++row) {
        int64_t delta = (int64_t)expected[row] - actual[row];
        if (delta < 0)
            delta = -delta;
        if (delta)
            ++result.mismatches;
        if ((uint64_t)delta > result.max_abs)
            result.max_abs = (uint32_t)delta;
    }
    return result;
}

static void trace_epilogue_f32(const int32_t *dot, const float *weight_scale,
    float activation_scale, float *output, uint32_t rows)
{
    for (uint32_t row = 0; row < rows; ++row) {
        float scaled_dot = (float)dot[row] * weight_scale[row];
        output[row] = scaled_dot * activation_scale;
    }
}

static int32_t trace_round_ties_even(float value, uint32_t *ties)
{
    int32_t sign = value < 0.0f ? -1 : 1;
    float magnitude = fabsf(value);
    float floor_value = floorf(magnitude);
    int32_t lower = (int32_t)floor_value;
    float fraction = magnitude - floor_value;
    bool round_up = fraction > 0.5f ||
        (fraction == 0.5f && (lower & 1));
    if (fraction == 0.5f && ties)
        ++*ties;
    return sign * (lower + (round_up ? 1 : 0));
}

static int8_t trace_quantize_symmetric_f32(float value, float scale,
    int32_t limit, uint32_t *ties, uint32_t *clipped)
{
    int32_t quantized = trace_round_ties_even(value / scale, ties);
    if (quantized > limit) {
        quantized = limit;
        ++*clipped;
    } else if (quantized < -limit) {
        quantized = -limit;
        ++*clipped;
    }
    return (int8_t)quantized;
}

static void trace_silu_product(const float *gate, const float *up,
    float *product)
{
    for (uint32_t i = 0; i < TRACE_HIDDEN; ++i) {
        float sigmoid = 1.0f / (1.0f + expf(-gate[i]));
        float activated = gate[i] * sigmoid;
        product[i] = activated * up[i];
    }
}

static void trace_quantize_intermediate(const float *product,
    int8_t *quantized, int16_t *quantized_i16, float *scale,
    uint32_t *ties, uint32_t *clipped, bool *zero)
{
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < TRACE_HIDDEN; ++i) {
        float abs_value = fabsf(product[i]);
        if (abs_value > max_abs)
            max_abs = abs_value;
    }
    *zero = max_abs == 0.0f;
    *scale = *zero ? 1.0f : max_abs / 127.0f;
    *ties = 0;
    *clipped = 0;
    for (uint32_t i = 0; i < TRACE_HIDDEN; ++i) {
        int8_t value = trace_quantize_symmetric_f32(product[i], *scale,
            127, ties, clipped);
        quantized[i] = value;
        quantized_i16[i] = value;
    }
}

static bool trace_run_quantization_edge_fixtures(void)
{
    static const float fixed_inputs[] = {
        -128.0f, -127.5f, -127.0f, -3.5f, -2.5f, -1.5f, -0.75f, -0.5f,
        -0.25f, 0.0f, 0.25f, 0.5f, 0.75f, 1.5f, 2.5f, 3.5f, 126.5f,
        127.0f, 127.5f, 128.0f,
    };
    static const int8_t fixed_expected[] = {
        -127, -127, -127, -4, -2, -2, -1, 0, 0, 0,
        0, 0, 1, 2, 2, 4, 126, 127, 127, 127,
    };
    static const float dynamic_inputs[] = {-254.0f, -5.0f, 0.0f, 5.0f, 254.0f};
    static const int8_t dynamic_expected[] = {-127, -2, 0, 2, 127};
    int8_t fixed_actual[sizeof(fixed_inputs) / sizeof(fixed_inputs[0])];
    static float dynamic_product[TRACE_HIDDEN];
    static int8_t dynamic_i8[TRACE_HIDDEN];
    static int16_t dynamic_i16[TRACE_HIDDEN];
    static float zero_product[TRACE_HIDDEN];
    static int8_t zero_i8[TRACE_HIDDEN];
    static int16_t zero_i16[TRACE_HIDDEN];
    uint32_t fixed_ties = 0;
    uint32_t fixed_clips = 0;
    uint32_t fixed_mismatches = 0;
    for (uint32_t i = 0; i < sizeof(fixed_inputs) / sizeof(fixed_inputs[0]); ++i) {
        fixed_actual[i] = trace_quantize_symmetric_f32(
            fixed_inputs[i], 1.0f, 127, &fixed_ties, &fixed_clips);
        if (fixed_actual[i] != fixed_expected[i])
            ++fixed_mismatches;
    }

    memset(dynamic_product, 0, sizeof(dynamic_product));
    for (uint32_t i = 0; i < sizeof(dynamic_inputs) / sizeof(dynamic_inputs[0]); ++i)
        dynamic_product[i] = dynamic_inputs[i];
    float dynamic_scale = 0.0f;
    uint32_t dynamic_ties = 0;
    uint32_t dynamic_clips = 0;
    bool dynamic_zero = true;
    trace_quantize_intermediate(dynamic_product, dynamic_i8, dynamic_i16,
        &dynamic_scale, &dynamic_ties, &dynamic_clips, &dynamic_zero);
    uint32_t dynamic_mismatches = 0;
    for (uint32_t i = 0; i < sizeof(dynamic_expected) / sizeof(dynamic_expected[0]); ++i) {
        if (dynamic_i8[i] != dynamic_expected[i] ||
            dynamic_i16[i] != dynamic_expected[i])
            ++dynamic_mismatches;
    }
    for (uint32_t i = sizeof(dynamic_inputs) / sizeof(dynamic_inputs[0]);
            i < TRACE_HIDDEN; ++i) {
        if (dynamic_i8[i] != 0 || dynamic_i16[i] != 0)
            ++dynamic_mismatches;
    }

    memset(zero_product, 0, sizeof(zero_product));
    zero_product[0] = -0.0f;
    float zero_scale = 0.0f;
    uint32_t zero_ties = 0;
    uint32_t zero_clips = 0;
    bool zero_detected = false;
    trace_quantize_intermediate(zero_product, zero_i8, zero_i16,
        &zero_scale, &zero_ties, &zero_clips, &zero_detected);
    uint32_t zero_mismatches = 0;
    for (uint32_t i = 0; i < TRACE_HIDDEN; ++i) {
        if (zero_i8[i] != 0 || zero_i16[i] != 0)
            ++zero_mismatches;
    }

    bool fixed_ok = fixed_mismatches == 0 && fixed_ties == 11 && fixed_clips == 4;
    bool dynamic_ok = dynamic_mismatches == 0 && dynamic_scale == 2.0f &&
        dynamic_ties == 2 && dynamic_clips == 0 && !dynamic_zero;
    bool zero_ok = zero_mismatches == 0 && zero_scale == 1.0f &&
        zero_ties == 0 && zero_clips == 0 && zero_detected;
    bool passed = fixed_ok && dynamic_ok && zero_ok;
    union { float f; uint32_t u; } dynamic_scale_bits = { .f = dynamic_scale };
    union { float f; uint32_t u; } zero_scale_bits = { .f = zero_scale };
    debugf("T64BENCH,MODEL_TRACE_EDGE,round_cases=%" PRIu32 ",round_ties=%" PRIu32
        ",round_clips=%" PRIu32 ",round_mismatches=%" PRIu32
        ",dynamic_scale_bits=%08" PRIx32 ",dynamic_ties=%" PRIu32
        ",dynamic_clips=%" PRIu32 ",dynamic_mismatches=%" PRIu32
        ",dynamic_zero=%" PRIu32 ",zero_scale_bits=%08" PRIx32
        ",zero_ties=%" PRIu32 ",zero_clips=%" PRIu32
        ",zero_mismatches=%" PRIu32 ",zero_detected=%" PRIu32 ",result=%s\n",
        (uint32_t)(sizeof(fixed_inputs) / sizeof(fixed_inputs[0])),
        fixed_ties, fixed_clips, fixed_mismatches, dynamic_scale_bits.u,
        dynamic_ties, dynamic_clips, dynamic_mismatches, (uint32_t)dynamic_zero,
        zero_scale_bits.u, zero_ties, zero_clips, zero_mismatches,
        (uint32_t)zero_detected, passed ? "PASS" : "FAIL");
    return passed;
}

static uint32_t trace_checksum(const float *values, uint32_t count)
{
    uint32_t hash = 2166136261u;
    for (uint32_t i = 0; i < count; ++i) {
        union { float f; uint32_t u; } value = { .f = values[i] };
        uint32_t bits = value.u;
        for (uint32_t byte = 0; byte < 4; ++byte)
            hash = (hash ^ (uint8_t)(bits >> (byte * 8))) * 16777619u;
    }
    return hash;
}

static trace_error_t trace_error(const float *actual, const float *expected,
    uint32_t count)
{
    trace_error_t error = {0};
    float squared_sum = 0.0f;
    for (uint32_t i = 0; i < count; ++i) {
        float delta = actual[i] - expected[i];
        float abs_delta = fabsf(delta);
        if (abs_delta > error.max_abs)
            error.max_abs = abs_delta;
        squared_sum += delta * delta;
    }
    error.rmse = sqrtf(squared_sum / (float)count);
    return error;
}

static bool trace_build_blocks(trace_matrix_t matrices[TRACE_MATRIX_COUNT],
    trace_work_t *work)
{
    for (uint32_t i = 0; i < TRACE_MATRIX_COUNT; ++i) {
        const int16_t *activation = i == TRACE_DOWN ?
            work->hidden_i16 : work->input_i16;
        int32_t *dot = i == TRACE_GATE ? work->gate_dot :
            i == TRACE_UP ? work->up_dot : work->down_dot;
        matrices[i].dot = dot;
        matrices[i].block = matrices[i].bits == 4 ?
            gemv_i4_make_block(matrices[i].weights_i4, activation, dot,
                matrices[i].k, matrices[i].rows) :
            gemv_make_block(matrices[i].weights_i8_i16, activation, dot,
                matrices[i].k, matrices[i].rows);
        if (!matrices[i].block)
            return false;
    }
    return true;
}

static trace_dot_result_t trace_run_dot_check(trace_matrix_t *matrix,
    const int8_t *activation, int32_t *expected)
{
    return trace_dot_compare(matrix, activation, matrix->dot, expected);
}

void benchmark_model_trace_swiglu(void)
{
    if (!trace_run_quantization_edge_fixtures()) {
        debugf("T64BENCH,MODEL_TRACE_ERROR,quantization_edge_fixture_failed\n");
        return;
    }
    int fs_status = benchmark_dfs_init();
    int rom_size = dfs_rom_size(TRACE_FILE);
    debugf("T64BENCH,MODEL_TRACE_ASSET,%d,%d\n", fs_status, rom_size);
    if (fs_status != DFS_ESUCCESS || rom_size <= 0) {
        debugf("T64BENCH,MODEL_TRACE_SKIP,no_asset_or_dfs_error\n");
        return;
    }
    int opened = dfs_open(TRACE_FILE);
    if (opened < 0) {
        debugf("T64BENCH,MODEL_TRACE_SKIP,open_error=%d\n", opened);
        return;
    }
    uint32_t handle = (uint32_t)opened;
    uint8_t header[96];
    if (!read_exact(handle, header, sizeof(header))) {
        debugf("T64BENCH,MODEL_TRACE_ERROR,short_header\n");
        dfs_close(handle);
        return;
    }
    if (memcmp(header, TRACE_MAGIC, 8) != 0) {
        debugf("T64BENCH,MODEL_TRACE_ERROR,bad_magic\n");
        dfs_close(handle);
        return;
    }
    uint32_t version = read_be_u32(header + 8);
    uint32_t width = read_be_u32(header + 12);
    uint32_t hidden = read_be_u32(header + 16);
    uint32_t layers = read_be_u32(header + 20);
    uint32_t models = read_be_u32(header + 24);
    uint32_t traces = read_be_u32(header + 28);
    if (version != TRACE_VERSION || width != TRACE_WIDTH ||
        hidden != TRACE_HIDDEN || layers != TRACE_LAYERS ||
        models != TRACE_MODELS || traces == 0 || traces > 64) {
        debugf("T64BENCH,MODEL_TRACE_ERROR,bad_header,%" PRIu32 ",%" PRIu32
            ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
            version, width, hidden, layers, models, traces);
        dfs_close(handle);
        return;
    }
    char manifest_hex[65];
    char tokenizer_hex[65];
    bytes_to_hex(header + 32, 32, manifest_hex);
    bytes_to_hex(header + 64, 32, tokenizer_hex);
    debugf("T64BENCH,MODEL_TRACE_START,version=%" PRIu32 ",width=%" PRIu32
        ",hidden=%" PRIu32 ",layers=%" PRIu32 ",models=%" PRIu32
        ",traces_per_layer=%" PRIu32 ",file_bytes=%d,manifest=%s,tokenizer=%s\n",
        version, width, hidden, layers, models, traces, rom_size,
        manifest_hex, tokenizer_hex);

    trace_work_t work = {0};
    if (!trace_work_allocate(&work)) {
        debugf("T64BENCH,MODEL_TRACE_ERROR,work_allocation_failed\n");
        trace_work_free(&work);
        dfs_close(handle);
        return;
    }

    uint32_t total_trace_count = 0;
    uint32_t total_dot_mismatches = 0;
    for (uint32_t model_index = 0; model_index < models; ++model_index) {
        uint8_t model_header[40];
        if (!read_exact(handle, model_header, sizeof(model_header))) {
            debugf("T64BENCH,MODEL_TRACE_ERROR,short_model_header,%" PRIu32 "\n",
                model_index);
            goto cleanup;
        }
        uint32_t variant_id = read_be_u32(model_header);
        uint32_t seed = read_be_u32(model_header + 4);
        char checkpoint_hex[65];
        bytes_to_hex(model_header + 8, 32, checkpoint_hex);
        if (variant_id > 1 || (seed != 42 && seed != 43 && seed != 44)) {
            debugf("T64BENCH,MODEL_TRACE_ERROR,bad_model_identity,%" PRIu32
                ",%" PRIu32 "\n", variant_id, seed);
            goto cleanup;
        }
        debugf("T64BENCH,MODEL_TRACE_MODEL,%" PRIu32 ",%" PRIu32 ",%s\n",
            variant_id, seed, checkpoint_hex);

        for (uint32_t layer = 0; layer < layers; ++layer) {
            uint32_t encoded_layer = 0;
            if (!read_u32(handle, &encoded_layer) || encoded_layer != layer) {
                debugf("T64BENCH,MODEL_TRACE_ERROR,bad_layer,%" PRIu32
                    ",%" PRIu32 "\n", layer, encoded_layer);
                goto cleanup;
            }

            for (uint32_t format_index = 0; format_index < 2; ++format_index) {
                uint32_t bits = 0;
                if (!read_u32(handle, &bits) || bits != (format_index == 0 ? 4u : 8u)) {
                    debugf("T64BENCH,MODEL_TRACE_ERROR,bad_format,%" PRIu32
                        ",%" PRIu32 "\n", layer, bits);
                    goto cleanup;
                }
                trace_matrix_t matrices[TRACE_MATRIX_COUNT] = {
                    {.rows = TRACE_HIDDEN, .k = TRACE_WIDTH, .bits = bits},
                    {.rows = TRACE_HIDDEN, .k = TRACE_WIDTH, .bits = bits},
                    {.rows = TRACE_WIDTH, .k = TRACE_HIDDEN, .bits = bits},
                };
                struct mallinfo memory_before = mallinfo();
                uint32_t weight_read_ticks = 0;
                uint32_t weight_copy_ticks = 0;
                uint32_t weight_expand_ticks = 0;
                bool loaded = true;
                for (uint32_t matrix = 0; matrix < TRACE_MATRIX_COUNT; ++matrix)
                    if (!trace_matrix_read(handle, &matrices[matrix], &work,
                            matrices[matrix].rows, matrices[matrix].k, bits,
                            &weight_read_ticks, &weight_copy_ticks,
                            &weight_expand_ticks)) {
                        loaded = false;
                        break;
                    }
                if (!loaded) {
                    debugf("T64BENCH,MODEL_TRACE_ERROR,weight_load_failed,%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 "\n", variant_id, seed, layer);
                    for (uint32_t i = 0; i < TRACE_MATRIX_COUNT; ++i)
                        trace_matrix_free(&matrices[i]);
                    goto cleanup;
                }

                uint32_t build_start = TICKS_READ();
                bool blocks_ok = trace_build_blocks(matrices, &work);
                uint32_t command_build_ticks = TICKS_READ() - build_start;
                if (!blocks_ok) {
                    debugf("T64BENCH,MODEL_TRACE_ERROR,command_build_failed,%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                        variant_id, seed, layer, bits);
                    for (uint32_t i = 0; i < TRACE_MATRIX_COUNT; ++i)
                        trace_matrix_free(&matrices[i]);
                    goto cleanup;
                }
                struct mallinfo memory_after = mallinfo();
                uint32_t code_bytes = bits == 4 ?
                    (2u * TRACE_HIDDEN * TRACE_WIDTH + TRACE_WIDTH * TRACE_HIDDEN) / 2u :
                    2u * TRACE_HIDDEN * TRACE_WIDTH + TRACE_WIDTH * TRACE_HIDDEN;
                uint32_t scale_bytes = (2u * TRACE_HIDDEN + TRACE_WIDTH) * sizeof(float);
                uint32_t expanded_bytes = bits == 8 ? code_bytes * 2u : 0u;
                debugf("T64BENCH,MODEL_TRACE_MEMORY,%" PRIu32 ",%" PRIu32
                    ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                    ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                    ",%" PRIu32 "\n",
                    variant_id, seed, layer, bits,
                    (uint32_t)memory_before.uordblks,
                    (uint32_t)memory_after.uordblks,
                    (uint32_t)(memory_after.uordblks - memory_before.uordblks),
                    (uint32_t)memory_after.fordblks, code_bytes, scale_bytes,
                    expanded_bytes);
                debugf("T64BENCH,MODEL_TRACE_STAGE,%" PRIu32 ",%" PRIu32
                    ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                    ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                    ",%" PRIu32 "\n",
                    variant_id, seed, layer, bits, weight_read_ticks,
                    weight_copy_ticks, weight_expand_ticks, code_bytes,
                    scale_bytes, expanded_bytes, command_build_ticks);

                for (uint32_t sample = 0; sample < traces; ++sample) {
                    uint8_t trace_header[16];
                    if (!read_exact(handle, trace_header, sizeof(trace_header))) {
                        debugf("T64BENCH,MODEL_TRACE_ERROR,short_trace_header\n");
                        for (uint32_t i = 0; i < TRACE_MATRIX_COUNT; ++i)
                            trace_matrix_free(&matrices[i]);
                        goto cleanup;
                    }
                    uint32_t block = read_be_u32(trace_header);
                    uint32_t position = read_be_u32(trace_header + 4);
                    uint32_t input_ties = read_be_u32(trace_header + 8);
                    float input_scale = read_be_f32(trace_header + 12);
                    if (position >= TRACE_WIDTH ||
                        !read_exact(handle, work.input_i8, TRACE_WIDTH) ||
                        !read_f32_array(handle, work.reference_fp32, TRACE_WIDTH) ||
                        !read_f32_array(handle, work.reference_quant, TRACE_WIDTH)) {
                        debugf("T64BENCH,MODEL_TRACE_ERROR,bad_trace_data,%" PRIu32
                            ",%" PRIu32 ",%" PRIu32 "\n",
                            variant_id, seed, layer);
                        for (uint32_t i = 0; i < TRACE_MATRIX_COUNT; ++i)
                            trace_matrix_free(&matrices[i]);
                        goto cleanup;
                    }

                    uint32_t full_start = TICKS_READ();
                    uint32_t prep_start = TICKS_READ();
                    for (uint32_t i = 0; i < TRACE_WIDTH; ++i)
                        work.input_i16[i] = work.input_i8[i];
                    uint32_t prep_ticks = TICKS_READ() - prep_start;

                    uint32_t command_start = TICKS_READ();
                    rspq_block_run(matrices[TRACE_GATE].block);
                    rspq_wait();
                    uint32_t gate_command_ticks = TICKS_READ() - command_start;
                    uint32_t epilogue_start = TICKS_READ();
                    trace_epilogue_f32(work.gate_dot,
                        matrices[TRACE_GATE].scales, input_scale,
                        work.gate_f32, TRACE_HIDDEN);
                    uint32_t gate_epilogue_ticks = TICKS_READ() - epilogue_start;

                    command_start = TICKS_READ();
                    rspq_block_run(matrices[TRACE_UP].block);
                    rspq_wait();
                    uint32_t up_command_ticks = TICKS_READ() - command_start;
                    epilogue_start = TICKS_READ();
                    trace_epilogue_f32(work.up_dot,
                        matrices[TRACE_UP].scales, input_scale,
                        work.up_f32, TRACE_HIDDEN);
                    uint32_t up_epilogue_ticks = TICKS_READ() - epilogue_start;

                    uint32_t activation_start = TICKS_READ();
                    trace_silu_product(work.gate_f32, work.up_f32,
                        work.product_f32);
                    uint32_t activation_ticks = TICKS_READ() - activation_start;
                    uint32_t quant_start = TICKS_READ();
                    float hidden_scale = 1.0f;
                    uint32_t intermediate_ties = 0;
                    uint32_t intermediate_clipped = 0;
                    bool intermediate_zero = false;
                    trace_quantize_intermediate(work.product_f32,
                        work.hidden_i8, work.hidden_i16, &hidden_scale,
                        &intermediate_ties, &intermediate_clipped,
                        &intermediate_zero);
                    uint32_t intermediate_ticks = TICKS_READ() - quant_start;

                    command_start = TICKS_READ();
                    rspq_block_run(matrices[TRACE_DOWN].block);
                    rspq_wait();
                    uint32_t down_command_ticks = TICKS_READ() - command_start;
                    epilogue_start = TICKS_READ();
                    trace_epilogue_f32(work.down_dot,
                        matrices[TRACE_DOWN].scales, hidden_scale,
                        work.output_f32, TRACE_WIDTH);
                    uint32_t down_epilogue_ticks = TICKS_READ() - epilogue_start;
                    uint32_t consume_start = TICKS_READ();
                    uint32_t checksum = trace_checksum(work.output_f32,
                        TRACE_WIDTH);
                    uint32_t consume_ticks = TICKS_READ() - consume_start;
                    uint32_t full_ticks = TICKS_READ() - full_start;

                    trace_dot_result_t gate_check = trace_run_dot_check(
                        &matrices[TRACE_GATE], work.input_i8, work.oracle);
                    trace_dot_result_t up_check = trace_run_dot_check(
                        &matrices[TRACE_UP], work.input_i8, work.oracle);
                    trace_dot_result_t down_check = trace_run_dot_check(
                        &matrices[TRACE_DOWN], work.hidden_i8, work.oracle);
                    uint32_t dot_mismatches = gate_check.mismatches +
                        up_check.mismatches + down_check.mismatches;
                    total_dot_mismatches += dot_mismatches;
                    trace_error_t quant_error = trace_error(work.output_f32,
                        work.reference_quant, TRACE_WIDTH);
                    trace_error_t model_error = trace_error(work.output_f32,
                        work.reference_fp32, TRACE_WIDTH);
                    ++total_trace_count;
                    debugf("T64BENCH,MODEL_TRACE_TIMING,%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                        variant_id, seed, layer, block, position, bits, prep_ticks,
                        gate_command_ticks, gate_epilogue_ticks, up_command_ticks,
                        up_epilogue_ticks, activation_ticks, intermediate_ticks,
                        down_command_ticks, down_epilogue_ticks, consume_ticks,
                        full_ticks, checksum);
                    debugf("T64BENCH,MODEL_TRACE_CORRECT,%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                        variant_id, seed, layer, block, position, bits,
                        gate_check.mismatches, up_check.mismatches,
                        down_check.mismatches, gate_check.max_abs +
                            up_check.max_abs + down_check.max_abs);
                    union { float f; uint32_t u; } input_scale_bits = {
                        .f = input_scale,
                    };
                    union { float f; uint32_t u; } hidden_scale_bits = {
                        .f = hidden_scale,
                    };
                    debugf("T64BENCH,MODEL_TRACE_ACCURACY,%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                        ",%08" PRIx32 ",%08" PRIx32 ",%" PRIu32 ",%" PRIu32
                        ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                        variant_id, seed, layer, block, position, bits,
                        (uint32_t)roundf(model_error.max_abs * 1000000.0f),
                        (uint32_t)roundf(model_error.rmse * 1000000.0f),
                        (uint32_t)roundf(quant_error.max_abs * 1000000.0f),
                        (uint32_t)roundf(quant_error.rmse * 1000000.0f),
                        input_scale_bits.u, hidden_scale_bits.u, input_ties,
                        intermediate_ties, intermediate_clipped,
                        (uint32_t)intermediate_zero, checksum);
                }
                for (uint32_t i = 0; i < TRACE_MATRIX_COUNT; ++i)
                    trace_matrix_free(&matrices[i]);
            }
        }
    }
    {
        int file_pos = dfs_tell(handle);
        debugf("T64BENCH,MODEL_TRACE_DONE,%" PRIu32 ",%" PRIu32 ",%d,%d\n",
            total_trace_count, total_dot_mismatches, file_pos, rom_size);
    }

cleanup:
    trace_work_free(&work);
    dfs_close(handle);
}
