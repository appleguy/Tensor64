#include <libdragon.h>

#include <inttypes.h>
#include <malloc.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "rsp/gemv.h"
#include "rsp/gemv_i4.h"
#include "swiglu.h"

#define SWIGLU_WIDTH 128u
#define SWIGLU_HIDDEN 512u
#define SWIGLU_SAMPLES 5u
#define SWIGLU_INPUT_SCALE (1.0f / 128.0f)
#define SWIGLU_MATRIX_COUNT 3u

enum {
    SWIGLU_GATE = 0,
    SWIGLU_UP = 1,
    SWIGLU_DOWN = 2,
};

typedef struct {
    const char *name;
    uint32_t rows;
    uint32_t k;
    uint8_t *weights_i4;
    int8_t *weights_i8;
    int16_t *weights_i8_i16;
    float *scale_i4;
    float *scale_i8;
    float *bias;
} swiglu_matrix_t;

typedef struct {
    float *input_f32;
    int8_t *input_i8;
    int16_t *input_i16;
    int8_t *hidden_i8;
    int16_t *hidden_i16;
    int32_t *gate_dot;
    int32_t *up_dot;
    int32_t *down_dot;
    int32_t *expected;
    float *gate_f32;
    float *up_f32;
    float *product_f32;
    float *output_f32;
    double *product_reference;
} swiglu_work_t;

typedef struct {
    float scale;
    float max_abs;
    uint32_t ties;
    uint32_t clipped;
    uint32_t zero;
} swiglu_quant_stats_t;

static int32_t swiglu_round_ties_even_f32(float value, uint32_t *tie_count)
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

static int8_t swiglu_quantize_symmetric_f32(float value, float scale,
    int32_t limit, uint32_t *tie_count)
{
    int32_t quantized = swiglu_round_ties_even_f32(value / scale, tie_count);
    if (quantized > limit)
        quantized = limit;
    else if (quantized < -limit)
        quantized = -limit;
    return (int8_t)quantized;
}

static float swiglu_source_weight(uint32_t projection, uint32_t row,
    uint32_t col, uint32_t k)
{
    if ((row + projection * 41u) % 137u == 0)
        return 0.0f;

    uint32_t mixed = row * 37u + col * 19u + projection * 53u + 17u;
    int32_t quantized = (int32_t)(mixed % 255u) - 127;
    if (col == (row * 7u + projection * 11u) % k)
        quantized = ((row + projection) & 1u) ? -127 : 127;
    float row_peak = 0.65f +
        (float)((row * 7u + projection * 11u) % 29u) * 0.025f;
    return ((float)quantized / 127.0f) * row_peak;
}

static float swiglu_source_bias(uint32_t projection, uint32_t row)
{
    int32_t value = (int32_t)((row * 23u + projection * 7u) % 31u) - 15;
    return (float)value * 0.013f;
}

static void swiglu_matrix_free(swiglu_matrix_t *matrix)
{
    if (matrix->weights_i4) free_uncached(matrix->weights_i4);
    if (matrix->weights_i8) free_uncached(matrix->weights_i8);
    if (matrix->weights_i8_i16) free_uncached(matrix->weights_i8_i16);
    if (matrix->scale_i4) free(matrix->scale_i4);
    if (matrix->scale_i8) free(matrix->scale_i8);
    if (matrix->bias) free(matrix->bias);
    memset(matrix, 0, sizeof(*matrix));
}

static void swiglu_work_free(swiglu_work_t *work)
{
    if (work->input_f32) free(work->input_f32);
    if (work->input_i8) free_uncached(work->input_i8);
    if (work->input_i16) free_uncached(work->input_i16);
    if (work->hidden_i8) free_uncached(work->hidden_i8);
    if (work->hidden_i16) free_uncached(work->hidden_i16);
    if (work->gate_dot) free_uncached(work->gate_dot);
    if (work->up_dot) free_uncached(work->up_dot);
    if (work->down_dot) free_uncached(work->down_dot);
    if (work->expected) free_uncached(work->expected);
    if (work->gate_f32) free(work->gate_f32);
    if (work->up_f32) free(work->up_f32);
    if (work->product_f32) free(work->product_f32);
    if (work->output_f32) free(work->output_f32);
    if (work->product_reference) free(work->product_reference);
    memset(work, 0, sizeof(*work));
}

static bool swiglu_matrix_allocate(swiglu_matrix_t *matrix,
    const char *name, uint32_t projection, uint32_t rows, uint32_t k,
    uint32_t *i4_ties, uint32_t *i8_ties, uint32_t *zero_rows)
{
    size_t count = (size_t)rows * k;
    matrix->name = name;
    matrix->rows = rows;
    matrix->k = k;
    matrix->weights_i4 = malloc_uncached(count / 2u);
    matrix->weights_i8 = malloc_uncached(count * sizeof(int8_t));
    matrix->weights_i8_i16 = malloc_uncached(count * sizeof(int16_t));
    matrix->scale_i4 = malloc(rows * sizeof(float));
    matrix->scale_i8 = malloc(rows * sizeof(float));
    matrix->bias = malloc(rows * sizeof(float));
    if (!matrix->weights_i4 || !matrix->weights_i8 ||
        !matrix->weights_i8_i16 || !matrix->scale_i4 ||
        !matrix->scale_i8 || !matrix->bias)
        return false;

    memset(matrix->weights_i4, 0, count / 2u);
    for (uint32_t row = 0; row < rows; ++row) {
        float max_abs = 0.0f;
        for (uint32_t col = 0; col < k; ++col) {
            float value = swiglu_source_weight(projection, row, col, k);
            float abs_value = fabsf(value);
            if (abs_value > max_abs)
                max_abs = abs_value;
        }
        matrix->scale_i4[row] = max_abs == 0.0f ? 1.0f : max_abs / 7.0f;
        matrix->scale_i8[row] = max_abs == 0.0f ? 1.0f : max_abs / 127.0f;
        matrix->bias[row] = swiglu_source_bias(projection, row);
        if (max_abs == 0.0f)
            ++*zero_rows;

        for (uint32_t col = 0; col < k; ++col) {
            size_t index = (size_t)row * k + col;
            float value = swiglu_source_weight(projection, row, col, k);
            int8_t q4 = swiglu_quantize_symmetric_f32(value,
                matrix->scale_i4[row], 7, i4_ties);
            int8_t q8 = swiglu_quantize_symmetric_f32(value,
                matrix->scale_i8[row], 127, i8_ties);
            uint8_t nibble = (uint8_t)q4 & 0xFu;
            if (col & 1u)
                matrix->weights_i4[index >> 1] |= (uint8_t)(nibble << 4);
            else
                matrix->weights_i4[index >> 1] = nibble;
            matrix->weights_i8[index] = q8;
            matrix->weights_i8_i16[index] = (int16_t)q8;
        }
    }
    return true;
}

static bool swiglu_work_allocate(swiglu_work_t *work)
{
    work->input_f32 = malloc(SWIGLU_WIDTH * sizeof(float));
    work->input_i8 = malloc_uncached(SWIGLU_WIDTH * sizeof(int8_t));
    work->input_i16 = malloc_uncached(SWIGLU_WIDTH * sizeof(int16_t));
    work->hidden_i8 = malloc_uncached(SWIGLU_HIDDEN * sizeof(int8_t));
    work->hidden_i16 = malloc_uncached(SWIGLU_HIDDEN * sizeof(int16_t));
    work->gate_dot = malloc_uncached(SWIGLU_HIDDEN * sizeof(int32_t));
    work->up_dot = malloc_uncached(SWIGLU_HIDDEN * sizeof(int32_t));
    work->down_dot = malloc_uncached(SWIGLU_WIDTH * sizeof(int32_t));
    work->expected = malloc_uncached(SWIGLU_HIDDEN * sizeof(int32_t));
    work->gate_f32 = malloc(SWIGLU_HIDDEN * sizeof(float));
    work->up_f32 = malloc(SWIGLU_HIDDEN * sizeof(float));
    work->product_f32 = malloc(SWIGLU_HIDDEN * sizeof(float));
    work->output_f32 = malloc(SWIGLU_WIDTH * sizeof(float));
    work->product_reference = malloc(SWIGLU_HIDDEN * sizeof(double));
    return work->input_f32 && work->input_i8 && work->input_i16 &&
        work->hidden_i8 && work->hidden_i16 && work->gate_dot &&
        work->up_dot && work->down_dot && work->expected && work->gate_f32 &&
        work->up_f32 && work->product_f32 && work->output_f32 &&
        work->product_reference;
}

static void swiglu_gemv_i4_i64_reference(const uint8_t *weights,
    const int8_t *activation, int32_t *output, uint32_t rows, uint32_t k)
{
    for (uint32_t row = 0; row < rows; ++row) {
        int64_t acc = 0;
        size_t row_offset = (size_t)row * k;
        for (uint32_t col = 0; col < k; ++col) {
            size_t index = row_offset + col;
            uint8_t byte = weights[index >> 1];
            uint8_t nibble = (index & 1u) ? byte >> 4 : byte & 0xFu;
            int32_t weight = (nibble & 8u) ? (int32_t)nibble - 16 : nibble;
            acc += (int64_t)weight * activation[col];
        }
        output[row] = (int32_t)acc;
    }
}

static void swiglu_gemv_i8_i64_reference(const int8_t *weights,
    const int8_t *activation, int32_t *output, uint32_t rows, uint32_t k)
{
    for (uint32_t row = 0; row < rows; ++row) {
        int64_t acc = 0;
        for (uint32_t col = 0; col < k; ++col)
            acc += (int64_t)weights[(size_t)row * k + col] * activation[col];
        output[row] = (int32_t)acc;
    }
}

static uint32_t swiglu_mismatch_count(const int32_t *expected,
    const int32_t *actual, uint32_t count, uint32_t *max_abs_error)
{
    uint32_t mismatches = 0;
    uint32_t max_error = 0;
    for (uint32_t i = 0; i < count; ++i) {
        int64_t delta = (int64_t)expected[i] - actual[i];
        if (delta < 0)
            delta = -delta;
        if (delta)
            ++mismatches;
        if ((uint64_t)delta > max_error)
            max_error = (uint32_t)delta;
    }
    *max_abs_error = max_error;
    return mismatches;
}

static uint32_t swiglu_dot_check(swiglu_matrix_t *matrix, bool int4,
    const int8_t *activation, int32_t *actual, int32_t *expected,
    uint32_t *max_error)
{
    if (int4)
        swiglu_gemv_i4_i64_reference(matrix->weights_i4, activation,
            expected, matrix->rows, matrix->k);
    else
        swiglu_gemv_i8_i64_reference(matrix->weights_i8, activation,
            expected, matrix->rows, matrix->k);
    return swiglu_mismatch_count(expected, actual, matrix->rows, max_error);
}

static void swiglu_input_quantize(const float *input, int8_t *input_i8,
    int16_t *input_i16, uint32_t *ties)
{
    for (uint32_t i = 0; i < SWIGLU_WIDTH; ++i) {
        int8_t q = swiglu_quantize_symmetric_f32(input[i],
            SWIGLU_INPUT_SCALE, 127, ties);
        input_i8[i] = q;
        input_i16[i] = q;
    }
}

static void swiglu_epilogue_f32(const int32_t *dot,
    const float *weight_scale, float activation_scale, const float *bias,
    float *output, uint32_t rows)
{
    for (uint32_t row = 0; row < rows; ++row) {
        float scaled_dot = (float)dot[row] * weight_scale[row];
        float scaled_activation = scaled_dot * activation_scale;
        output[row] = scaled_activation + bias[row];
    }
}

static __attribute__((noinline)) void swiglu_silu_product_f32(
    const float *gate, const float *up, float *product, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i) {
        float sigmoid = 1.0f / (1.0f + expf(-gate[i]));
        float activated = gate[i] * sigmoid;
        product[i] = activated * up[i];
    }
}

static swiglu_quant_stats_t swiglu_intermediate_quantize(
    const float *product, int8_t *quantized, int16_t *quantized_i16,
    uint32_t count)
{
    swiglu_quant_stats_t stats = {0};
    for (uint32_t i = 0; i < count; ++i) {
        float abs_value = fabsf(product[i]);
        if (abs_value > stats.max_abs)
            stats.max_abs = abs_value;
    }
    stats.zero = stats.max_abs == 0.0f;
    stats.scale = stats.zero ? 1.0f : stats.max_abs / 127.0f;
    for (uint32_t i = 0; i < count; ++i) {
        int32_t rounded = swiglu_round_ties_even_f32(
            product[i] / stats.scale, &stats.ties);
        if (rounded > 127 || rounded < -127)
            ++stats.clipped;
        if (rounded > 127)
            rounded = 127;
        else if (rounded < -127)
            rounded = -127;
        quantized[i] = (int8_t)rounded;
        quantized_i16[i] = (int16_t)rounded;
    }
    return stats;
}

static uint32_t swiglu_output_checksum(const float *values, uint32_t count)
{
    uint32_t hash = 2166136261u;
    for (uint32_t i = 0; i < count; ++i) {
        union { float f; uint32_t u; } bits = { .f = values[i] };
        hash = (hash ^ (uint8_t)bits.u) * 16777619u;
        hash = (hash ^ (uint8_t)(bits.u >> 8)) * 16777619u;
        hash = (hash ^ (uint8_t)(bits.u >> 16)) * 16777619u;
        hash = (hash ^ (uint8_t)(bits.u >> 24)) * 16777619u;
    }
    return hash;
}

static double swiglu_silu_f64(double value)
{
    return value / (1.0 + exp(-value));
}

static uint64_t swiglu_error_micro(double error)
{
    double scaled = fabs(error) * 1000000.0;
    return scaled >= (double)UINT64_MAX ? UINT64_MAX :
        (uint64_t)(scaled + 0.5);
}

static void swiglu_set_max_error(uint64_t *maximum, double error)
{
    uint64_t value = swiglu_error_micro(error);
    if (value > *maximum)
        *maximum = value;
}

static void swiglu_measure_accuracy(const swiglu_matrix_t *gate_matrix,
    const swiglu_matrix_t *up_matrix, const swiglu_matrix_t *down_matrix,
    bool int4, const swiglu_work_t *work, float hidden_scale,
    uint64_t metrics[9])
{
    const float *gate_scale = int4 ? gate_matrix->scale_i4 : gate_matrix->scale_i8;
    const float *up_scale = int4 ? up_matrix->scale_i4 : up_matrix->scale_i8;
    const float *down_scale = int4 ? down_matrix->scale_i4 : down_matrix->scale_i8;
    const double x_scale = SWIGLU_INPUT_SCALE;
    for (uint32_t row = 0; row < SWIGLU_HIDDEN; ++row) {
        double gate_ref = gate_matrix->bias[row];
        double up_ref = up_matrix->bias[row];
        for (uint32_t col = 0; col < SWIGLU_WIDTH; ++col) {
            double input = work->input_f32[col];
            gate_ref += (double)swiglu_source_weight(SWIGLU_GATE, row,
                col, SWIGLU_WIDTH) * input;
            up_ref += (double)swiglu_source_weight(SWIGLU_UP, row,
                col, SWIGLU_WIDTH) * input;
        }
        double gate_quantized = (double)work->gate_dot[row] *
            (double)gate_scale[row] * x_scale + gate_matrix->bias[row];
        double up_quantized = (double)work->up_dot[row] *
            (double)up_scale[row] * x_scale + up_matrix->bias[row];
        swiglu_set_max_error(&metrics[0], gate_quantized - gate_ref);
        swiglu_set_max_error(&metrics[1], up_quantized - up_ref);
        swiglu_set_max_error(&metrics[2],
            (double)work->gate_f32[row] - gate_quantized);
        swiglu_set_max_error(&metrics[3],
            (double)work->up_f32[row] - up_quantized);

        double product_ref = swiglu_silu_f64(gate_ref) * up_ref;
        work->product_reference[row] = product_ref;
        double product_from_fp32_projection =
            swiglu_silu_f64((double)work->gate_f32[row]) *
            (double)work->up_f32[row];
        swiglu_set_max_error(&metrics[4],
            (double)work->product_f32[row] - product_from_fp32_projection);
        swiglu_set_max_error(&metrics[5],
            (double)work->hidden_i8[row] * (double)hidden_scale -
            (double)work->product_f32[row]);
    }

    for (uint32_t row = 0; row < SWIGLU_WIDTH; ++row) {
        double down_quantized = (double)work->down_dot[row] *
            (double)down_scale[row] * (double)hidden_scale +
            down_matrix->bias[row];
        double down_weight_reference = down_matrix->bias[row];
        double full_reference = down_matrix->bias[row];
        for (uint32_t col = 0; col < SWIGLU_HIDDEN; ++col) {
            double dequantized_hidden =
                (double)work->hidden_i8[col] * (double)hidden_scale;
            down_weight_reference +=
                (double)swiglu_source_weight(SWIGLU_DOWN, row, col,
                    SWIGLU_HIDDEN) * dequantized_hidden;
            full_reference +=
                (double)swiglu_source_weight(SWIGLU_DOWN, row, col,
                    SWIGLU_HIDDEN) * work->product_reference[col];
        }
        swiglu_set_max_error(&metrics[6],
            down_quantized - down_weight_reference);
        swiglu_set_max_error(&metrics[7],
            (double)work->output_f32[row] - down_quantized);
        swiglu_set_max_error(&metrics[8],
            (double)work->output_f32[row] - full_reference);
    }
}

static void swiglu_free_all(swiglu_matrix_t matrices[SWIGLU_MATRIX_COUNT],
    swiglu_work_t *work)
{
    for (uint32_t i = 0; i < SWIGLU_MATRIX_COUNT; ++i)
        swiglu_matrix_free(&matrices[i]);
    swiglu_work_free(work);
}

void benchmark_swiglu_block(void)
{
    static const float tie_values[] = {
        0.5f, 1.5f, 2.5f, 3.5f, -0.5f, -1.5f, -2.5f, -3.5f,
    };
    static const int32_t tie_expected[] = {0, 2, 2, 4, 0, -2, -2, -4};
    uint32_t tie_mismatches = 0;
    for (uint32_t i = 0; i < sizeof(tie_values) / sizeof(tie_values[0]); ++i)
        if (swiglu_round_ties_even_f32(tie_values[i], NULL) != tie_expected[i])
            ++tie_mismatches;

    debugf("T64BENCH,SWIGLU_SEMANTICS,width=128,hidden=512,"
        "weights=int4_rowwise_symmetric_max_over_7_clamp[-7,7]_or_int8_max_over_127_clamp[-127,127],"
        "rounding=nearest_ties_even,input=int8_scale_1_over_128,"
        "gate_up_epilogue=(float(dot)*weight_scale)*input_scale+bias,"
        "activation=sigmoid_f32=1/(1+expf(-gate)),"
        "silu_f32=gate*sigmoid_f32,product=silu_f32*up_fp32,"
        "intermediate_scale=max_abs(product)/127_or_1_if_zero,"
        "intermediate_int8=nearest_ties_even_clamp[-127,127],"
        "down_epilogue=(float(dot)*weight_scale)*intermediate_scale+bias,"
        "bias=float32,fp32_contraction=disabled_by_target_no_fused_multiply_add\n");
    debugf("T64BENCH,SWIGLU_RNE_CHECK,%" PRIu32 ",%" PRIu32 "\n",
        tie_mismatches, (uint32_t)(sizeof(tie_values) / sizeof(tie_values[0])));

    struct mallinfo heap_before = mallinfo();
    swiglu_matrix_t matrices[SWIGLU_MATRIX_COUNT] = {
        {.name = "gate"}, {.name = "up"}, {.name = "down"},
    };
    swiglu_work_t work = {0};
    uint32_t i4_ties = 0;
    uint32_t i8_ties = 0;
    uint32_t zero_rows = 0;
    uint32_t setup_start = TICKS_READ();
    bool allocated = swiglu_matrix_allocate(&matrices[SWIGLU_GATE], "gate",
            SWIGLU_GATE, SWIGLU_HIDDEN, SWIGLU_WIDTH,
            &i4_ties, &i8_ties, &zero_rows) &&
        swiglu_matrix_allocate(&matrices[SWIGLU_UP], "up",
            SWIGLU_UP, SWIGLU_HIDDEN, SWIGLU_WIDTH,
            &i4_ties, &i8_ties, &zero_rows) &&
        swiglu_matrix_allocate(&matrices[SWIGLU_DOWN], "down",
            SWIGLU_DOWN, SWIGLU_WIDTH, SWIGLU_HIDDEN,
            &i4_ties, &i8_ties, &zero_rows) &&
        swiglu_work_allocate(&work);
    uint32_t setup_ticks = TICKS_READ() - setup_start;
    if (!allocated) {
        debugf("T64BENCH,SWIGLU_SKIP,allocation_failed\n");
        swiglu_free_all(matrices, &work);
        return;
    }

    rspq_block_t *blocks_i4[SWIGLU_MATRIX_COUNT] = {0};
    rspq_block_t *blocks_i8[SWIGLU_MATRIX_COUNT] = {0};
    uint32_t command_build_start = TICKS_READ();
    for (uint32_t i = 0; i < SWIGLU_MATRIX_COUNT; ++i) {
        const int16_t *activation = i == SWIGLU_DOWN ?
            work.hidden_i16 : work.input_i16;
        int32_t *dot = i == SWIGLU_GATE ? work.gate_dot :
            i == SWIGLU_UP ? work.up_dot : work.down_dot;
        blocks_i4[i] = gemv_i4_make_block(matrices[i].weights_i4,
            activation, dot, matrices[i].k, matrices[i].rows);
        blocks_i8[i] = gemv_make_block(matrices[i].weights_i8_i16,
            activation, dot, matrices[i].k, matrices[i].rows);
        if (!blocks_i4[i] || !blocks_i8[i])
            break;
    }
    uint32_t command_build_ticks = TICKS_READ() - command_build_start;
    bool blocks_ok = true;
    for (uint32_t i = 0; i < SWIGLU_MATRIX_COUNT; ++i)
        if (!blocks_i4[i] || !blocks_i8[i])
            blocks_ok = false;
    if (!blocks_ok) {
        debugf("T64BENCH,SWIGLU_SKIP,command_creation_failed\n");
        for (uint32_t i = 0; i < SWIGLU_MATRIX_COUNT; ++i) {
            if (blocks_i4[i]) rspq_block_free(blocks_i4[i]);
            if (blocks_i8[i]) rspq_block_free(blocks_i8[i]);
        }
        swiglu_free_all(matrices, &work);
        return;
    }

    struct mallinfo heap_after = mallinfo();
    uint32_t weight_count = 2u * SWIGLU_HIDDEN * SWIGLU_WIDTH +
        SWIGLU_WIDTH * SWIGLU_HIDDEN;
    uint32_t row_count = 2u * SWIGLU_HIDDEN + SWIGLU_WIDTH;
    uint32_t i4_bytes = weight_count / 2u;
    uint32_t i8_bytes = weight_count;
    uint32_t i8_rsp_bytes = weight_count * sizeof(int16_t);
    uint32_t scale_bytes = row_count * sizeof(float);
    uint32_t bias_bytes = row_count * sizeof(float);
    union { float f; uint32_t u; } input_scale_bits = {
        .f = SWIGLU_INPUT_SCALE,
    };
    debugf("T64BENCH,SWIGLU_META,width=%u,hidden=%u,samples=%u,"
        "input_scale_bits=0x%08" PRIx32 ",i4_weight_bytes=%" PRIu32 ","
        "i4_scale_bytes=%" PRIu32 ",i8_source_bytes=%" PRIu32 ","
        "i8_rsp_expanded_bytes=%" PRIu32 ",i8_scale_bytes=%" PRIu32 ","
        "bias_bytes=%" PRIu32 ",zero_rows=%" PRIu32 ","
        "i4_quant_ties=%" PRIu32 ",i8_quant_ties=%" PRIu32 ","
        "weight_setup_ticks=%" PRIu32 ",command_build_ticks=%" PRIu32 "\n",
        SWIGLU_WIDTH, SWIGLU_HIDDEN, SWIGLU_SAMPLES,
        input_scale_bits.u, i4_bytes, scale_bytes, i8_bytes, i8_rsp_bytes,
        scale_bytes, bias_bytes, zero_rows, i4_ties, i8_ties, setup_ticks,
        command_build_ticks);
    debugf("T64BENCH,SWIGLU_MEMORY,heap_arena_before=%" PRIu32 ","
        "heap_arena_after=%" PRIu32 ",heap_used_before=%" PRIu32 ","
        "heap_used_after=%" PRIu32 ",heap_free_after=%" PRIu32 ","
        "heap_live_delta=%" PRIu32 "\n",
        (uint32_t)heap_before.arena, (uint32_t)heap_after.arena,
        (uint32_t)heap_before.uordblks, (uint32_t)heap_after.uordblks,
        (uint32_t)heap_after.fordblks,
        (uint32_t)(heap_after.uordblks - heap_before.uordblks));

    for (uint32_t sample = 0; sample < SWIGLU_SAMPLES; ++sample) {
        for (uint32_t col = 0; col < SWIGLU_WIDTH; ++col) {
            int32_t q = sample == SWIGLU_SAMPLES - 1u ? 0 :
                (int32_t)((col * 61u + sample * 47u + 13u) % 255u) - 127;
            work.input_f32[col] = (float)q * SWIGLU_INPUT_SCALE;
        }

        for (uint32_t order = 0; order < 2; ++order) {
            bool int4 = ((sample + order) & 1u) == 0;
            const char *path = int4 ? "rsp_i4" : "rsp_i8";
            rspq_block_t **blocks = int4 ? blocks_i4 : blocks_i8;
            const float *gate_scale = int4 ? matrices[SWIGLU_GATE].scale_i4 :
                matrices[SWIGLU_GATE].scale_i8;
            const float *up_scale = int4 ? matrices[SWIGLU_UP].scale_i4 :
                matrices[SWIGLU_UP].scale_i8;
            const float *down_scale = int4 ? matrices[SWIGLU_DOWN].scale_i4 :
                matrices[SWIGLU_DOWN].scale_i8;

            uint32_t full_start = TICKS_READ();
            uint32_t prep_start = TICKS_READ();
            uint32_t input_ties = 0;
            swiglu_input_quantize(work.input_f32, work.input_i8,
                work.input_i16, &input_ties);
            uint32_t prep_ticks = TICKS_READ() - prep_start;

            uint32_t command_start = TICKS_READ();
            rspq_block_run(blocks[SWIGLU_GATE]);
            rspq_wait();
            uint32_t gate_command_ticks = TICKS_READ() - command_start;
            uint32_t epilogue_start = TICKS_READ();
            swiglu_epilogue_f32(work.gate_dot, gate_scale,
                SWIGLU_INPUT_SCALE, matrices[SWIGLU_GATE].bias,
                work.gate_f32, SWIGLU_HIDDEN);
            uint32_t gate_epilogue_ticks = TICKS_READ() - epilogue_start;

            command_start = TICKS_READ();
            rspq_block_run(blocks[SWIGLU_UP]);
            rspq_wait();
            uint32_t up_command_ticks = TICKS_READ() - command_start;
            epilogue_start = TICKS_READ();
            swiglu_epilogue_f32(work.up_dot, up_scale,
                SWIGLU_INPUT_SCALE, matrices[SWIGLU_UP].bias,
                work.up_f32, SWIGLU_HIDDEN);
            uint32_t up_epilogue_ticks = TICKS_READ() - epilogue_start;

            uint32_t activation_start = TICKS_READ();
            swiglu_silu_product_f32(work.gate_f32, work.up_f32,
                work.product_f32, SWIGLU_HIDDEN);
            uint32_t activation_ticks = TICKS_READ() - activation_start;
            uint32_t quantize_start = TICKS_READ();
            swiglu_quant_stats_t quant_stats = swiglu_intermediate_quantize(
                work.product_f32, work.hidden_i8, work.hidden_i16,
                SWIGLU_HIDDEN);
            uint32_t intermediate_ticks = TICKS_READ() - quantize_start;

            command_start = TICKS_READ();
            rspq_block_run(blocks[SWIGLU_DOWN]);
            rspq_wait();
            uint32_t down_command_ticks = TICKS_READ() - command_start;
            epilogue_start = TICKS_READ();
            swiglu_epilogue_f32(work.down_dot, down_scale,
                quant_stats.scale, matrices[SWIGLU_DOWN].bias,
                work.output_f32, SWIGLU_WIDTH);
            uint32_t down_epilogue_ticks = TICKS_READ() - epilogue_start;
            uint32_t consume_start = TICKS_READ();
            uint32_t checksum = swiglu_output_checksum(work.output_f32,
                SWIGLU_WIDTH);
            uint32_t consume_ticks = TICKS_READ() - consume_start;
            uint32_t full_ticks = TICKS_READ() - full_start;

            uint32_t gate_max_error = 0;
            uint32_t up_max_error = 0;
            uint32_t down_max_error = 0;
            uint32_t gate_mismatches = swiglu_dot_check(
                &matrices[SWIGLU_GATE], int4, work.input_i8,
                work.gate_dot, work.expected, &gate_max_error);
            uint32_t up_mismatches = swiglu_dot_check(
                &matrices[SWIGLU_UP], int4, work.input_i8,
                work.up_dot, work.expected, &up_max_error);
            uint32_t down_mismatches = swiglu_dot_check(
                &matrices[SWIGLU_DOWN], int4, work.hidden_i8,
                work.down_dot, work.expected, &down_max_error);

            uint64_t accuracy[9] = {0};
            swiglu_measure_accuracy(&matrices[SWIGLU_GATE],
                &matrices[SWIGLU_UP], &matrices[SWIGLU_DOWN], int4,
                &work, quant_stats.scale, accuracy);
            union { float f; uint32_t u; } scale_bits = {
                .f = quant_stats.scale,
            };
            union { float f; uint32_t u; } max_bits = {
                .f = quant_stats.max_abs,
            };

            debugf("T64BENCH,SWIGLU_TIMING,%s,%" PRIu32 ","
                "%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ","
                "%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ","
                "%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                path, sample, prep_ticks, gate_command_ticks,
                gate_epilogue_ticks, up_command_ticks, up_epilogue_ticks,
                activation_ticks, intermediate_ticks, down_command_ticks,
                down_epilogue_ticks, consume_ticks, full_ticks, checksum);
            debugf("T64BENCH,SWIGLU_CORRECTNESS,%s,%" PRIu32 ","
                "%" PRIu32 ",%" PRIu32 ",%" PRIu32 ","
                "%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                path, sample, gate_mismatches, up_mismatches,
                down_mismatches, gate_max_error, up_max_error,
                down_max_error);
            debugf("T64BENCH,SWIGLU_ACCURACY,%s,%" PRIu32 ","
                "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ","
                "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ","
                "%" PRIu64 "\n",
                path, sample, accuracy[0], accuracy[1], accuracy[2],
                accuracy[3], accuracy[4], accuracy[5], accuracy[6],
                accuracy[7], accuracy[8]);
            debugf("T64BENCH,SWIGLU_INTERMEDIATE,%s,%" PRIu32 ","
                "scale=0x%08" PRIx32 ",max_abs=0x%08" PRIx32 ","
                "ties=%" PRIu32 ",clipped=%" PRIu32 ",zero=%" PRIu32 ","
                "input_ties=%" PRIu32 "\n",
                path, sample, scale_bits.u, max_bits.u, quant_stats.ties,
                quant_stats.clipped, quant_stats.zero, input_ties);
        }
    }

    for (uint32_t i = 0; i < SWIGLU_MATRIX_COUNT; ++i) {
        rspq_block_free(blocks_i4[i]);
        rspq_block_free(blocks_i8[i]);
    }
    swiglu_free_all(matrices, &work);
}
