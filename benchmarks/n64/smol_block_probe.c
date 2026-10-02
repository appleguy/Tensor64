#include <libdragon.h>

#include <inttypes.h>
#include <math.h>
#include <malloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rsp/gemv_i4.h"
#include "model_trace.h"
#include "smol_block_probe.h"

#define SMOL_BLOCK_FILE "model_weights.bin"
#define SMOL_BLOCK_HEADER_BYTES 128u
#define SMOL_BLOCK_WEIGHT_COUNT 8u
#define SMOL_BLOCK_WEIGHT_ENTRY_BYTES 32u
#define SMOL_BLOCK_GROUP_SIZE 64u
#define SMOL_BLOCK_REFERENCE_ENTRY_BYTES 24u
#define SMOL_BLOCK_REF_COUNT 33u
#define SMOL_ORACLE_REF_OFFSET 16u
#define SMOL_FULL_PREFILL_ORACLE_REF 32u
#define SMOL_ACTIVATION_DUMP_CHUNK 48u

enum {
    SMOL_REF_EMBEDDING = 0,
    SMOL_REF_INPUT_NORM = 1,
    SMOL_REF_Q_PROJECTION = 2,
    SMOL_REF_Q_ROPE = 3,
    SMOL_REF_K_ROPE = 4,
    SMOL_REF_V_PROJECTION = 5,
    SMOL_REF_ATTENTION_CONTEXT = 6,
    SMOL_REF_O_PROJECTION = 7,
    SMOL_REF_ATTENTION_RESIDUAL = 8,
    SMOL_REF_POST_NORM = 9,
    SMOL_REF_GATE = 10,
    SMOL_REF_UP = 11,
    SMOL_REF_SWIGLU = 12,
    SMOL_REF_DOWN = 13,
    SMOL_REF_BLOCK_OUTPUT_SINGLE_QUERY = 14,
    SMOL_REF_BLOCK_OUTPUT_FULL_PREFILL = 15,
};

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t groups;
    uint32_t signed_codes;
    uint32_t packed_offset;
    uint32_t scales_offset;
    uint32_t biases_offset;
    uint32_t packed_bytes;
} smol_matrix_t;

typedef struct {
    uint32_t id;
    uint32_t rows;
    uint32_t cols;
    uint32_t offset;
    uint32_t bytes;
    uint32_t dtype;
} smol_reference_t;

typedef struct {
    uint32_t quant_ticks;
    uint32_t block_setup_ticks;
    uint32_t rsp_ticks;
    uint32_t epilogue_ticks;
} smol_projection_timing_t;

static uint32_t read_be_u32(const uint8_t *bytes)
{
    return ((uint32_t)bytes[0] << 24) |
        ((uint32_t)bytes[1] << 16) |
        ((uint32_t)bytes[2] << 8) | bytes[3];
}

static float read_le_f32(const uint8_t *bytes)
{
    uint32_t bits = (uint32_t)bytes[0] |
        ((uint32_t)bytes[1] << 8) |
        ((uint32_t)bytes[2] << 16) |
        ((uint32_t)bytes[3] << 24);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static char hex_digit(uint32_t value)
{
    return (char)(value < 10u ? '0' + value : 'a' + value - 10u);
}

static void dump_hidden_state(uint32_t layer_index, const float *values,
    uint32_t count)
{
    char line[640];
    for (uint32_t offset = 0; offset < count;
         offset += SMOL_ACTIVATION_DUMP_CHUNK) {
        uint32_t chunk = count - offset;
        if (chunk > SMOL_ACTIVATION_DUMP_CHUNK)
            chunk = SMOL_ACTIVATION_DUMP_CHUNK;
        int prefix = snprintf(line, sizeof(line),
            "T64BENCH,SMOL_ACTIVATION,layer=%" PRIu32
            ",offset=%" PRIu32 ",count=%" PRIu32 ",hex=",
            layer_index, offset, chunk);
        if (prefix < 0 || (size_t)prefix + (size_t)chunk * 8u + 1u >
            sizeof(line))
            return;
        size_t cursor = (size_t)prefix;
        for (uint32_t i = 0; i < chunk; ++i) {
            uint32_t bits;
            memcpy(&bits, &values[offset + i], sizeof(bits));
            for (int nibble = 7; nibble >= 0; --nibble)
                line[cursor++] = hex_digit((bits >> (nibble * 4)) & 0xFu);
        }
        line[cursor] = '\0';
        debugf("%s\n", line);
    }
}

static bool pack_range_ok(uint32_t offset, uint32_t bytes, uint32_t total)
{
    return offset <= total && bytes <= total - offset;
}

static void smol_block_error(const char *reason, uint32_t detail)
{
    debugf("T64BENCH,SMOL_BLOCK_ERROR,%s,%" PRIu32 "\n", reason, detail);
    console_set_render_mode(RENDER_MANUAL);
    console_clear();
    printf("SMOL BLOCK TRACE ERROR\n\n%s\nvalue: %" PRIu32 "\n",
        reason, detail);
    console_render();
}

static bool read_matrix_directory(const uint8_t *pack, uint32_t total,
    uint32_t offset, smol_matrix_t entries[SMOL_BLOCK_WEIGHT_COUNT])
{
    const uint32_t directory_bytes =
        SMOL_BLOCK_WEIGHT_COUNT * SMOL_BLOCK_WEIGHT_ENTRY_BYTES;
    if (!pack_range_ok(offset, directory_bytes, total))
        return false;

    for (uint32_t i = 0; i < SMOL_BLOCK_WEIGHT_COUNT; ++i) {
        const uint8_t *record = pack + offset +
            i * SMOL_BLOCK_WEIGHT_ENTRY_BYTES;
        smol_matrix_t *entry = &entries[i];
        entry->rows = read_be_u32(record + 0);
        entry->cols = read_be_u32(record + 4);
        entry->groups = read_be_u32(record + 8);
        entry->signed_codes = read_be_u32(record + 12);
        entry->packed_offset = read_be_u32(record + 16);
        entry->scales_offset = read_be_u32(record + 20);
        entry->biases_offset = read_be_u32(record + 24);
        entry->packed_bytes = read_be_u32(record + 28);
        if (entry->rows == 0 || entry->cols == 0 ||
            entry->cols % SMOL_BLOCK_GROUP_SIZE != 0 ||
            entry->groups != entry->cols / SMOL_BLOCK_GROUP_SIZE ||
            entry->signed_codes > 1 ||
            entry->packed_bytes != entry->rows * entry->cols / 2u ||
            !pack_range_ok(entry->packed_offset, entry->packed_bytes, total) ||
            !pack_range_ok(entry->scales_offset,
                entry->rows * entry->groups * sizeof(float), total) ||
            !pack_range_ok(entry->biases_offset,
                entry->rows * entry->groups * sizeof(float), total))
            return false;
    }
    return entries[0].signed_codes == 0;
}

static bool read_reference_directory(const uint8_t *pack, uint32_t total,
    uint32_t offset, uint32_t count,
    smol_reference_t entries[SMOL_BLOCK_REF_COUNT])
{
    if (count != SMOL_BLOCK_REF_COUNT ||
        !pack_range_ok(offset, count * SMOL_BLOCK_REFERENCE_ENTRY_BYTES, total))
        return false;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *record = pack + offset +
            i * SMOL_BLOCK_REFERENCE_ENTRY_BYTES;
        smol_reference_t *entry = &entries[i];
        entry->id = read_be_u32(record + 0);
        entry->rows = read_be_u32(record + 4);
        entry->cols = read_be_u32(record + 8);
        entry->offset = read_be_u32(record + 12);
        entry->bytes = read_be_u32(record + 16);
        entry->dtype = read_be_u32(record + 20);
        if (entry->id != i || entry->dtype != 1 || entry->rows == 0 ||
            entry->cols == 0 || entry->bytes !=
                entry->rows * entry->cols * sizeof(float) ||
            !pack_range_ok(entry->offset, entry->bytes, total))
            return false;
    }
    return true;
}

static float nibble_value(const uint8_t *packed, uint32_t index)
{
    uint8_t byte = packed[index >> 1];
    return (float)((index & 1u) ? (byte >> 4) : (byte & 0x0Fu));
}

static void dequantize_embedding_rows(const uint8_t *pack,
    const smol_matrix_t *matrix, float *embeddings)
{
    const uint8_t *codes = pack + matrix->packed_offset;
    const uint8_t *scales = pack + matrix->scales_offset;
    const uint8_t *biases = pack + matrix->biases_offset;
    uint32_t row_bytes_per_group = SMOL_BLOCK_GROUP_SIZE / 2u;

    for (uint32_t row = 0; row < matrix->rows; ++row) {
        for (uint32_t group = 0; group < matrix->groups; ++group) {
            size_t group_offset = ((size_t)group * matrix->rows + row) *
                row_bytes_per_group;
            size_t meta_offset = ((size_t)row * matrix->groups + group) * 4u;
            float scale = read_le_f32(scales + meta_offset);
            float bias = read_le_f32(biases + meta_offset);
            for (uint32_t col = 0; col < SMOL_BLOCK_GROUP_SIZE; ++col) {
                uint32_t packed_index = group_offset * 2u + col;
                embeddings[(size_t)row * matrix->cols +
                    group * SMOL_BLOCK_GROUP_SIZE + col] =
                    scale * nibble_value(codes, (uint32_t)packed_index) + bias;
            }
        }
    }
}

static void rms_norm(const float *input, float *output, uint32_t rows,
    uint32_t width, const uint8_t *weight_bytes, float epsilon)
{
    for (uint32_t row = 0; row < rows; ++row) {
        const float *source = input + (size_t)row * width;
        float *target = output + (size_t)row * width;
        double square_sum = 0.0;
        for (uint32_t i = 0; i < width; ++i)
            square_sum += (double)source[i] * source[i];
        float inverse = 1.0f / sqrtf((float)(square_sum / width) + epsilon);
        for (uint32_t i = 0; i < width; ++i) {
            float weight = read_le_f32(weight_bytes + (size_t)i * 4u);
            target[i] = (source[i] * inverse) * weight;
        }
    }
}

static bool run_groupwise_projection(const uint8_t *codes,
    const uint8_t *scale_bytes, const uint8_t *bias_bytes,
    uint32_t rows, uint32_t cols, const float *input, uint32_t vectors,
    float *output, smol_projection_timing_t *timing)
{
    if (cols == 0 || cols % SMOL_BLOCK_GROUP_SIZE != 0 || vectors == 0 ||
        rows == 0 || rows % 16u != 0)
        return false;
    uint32_t groups = cols / SMOL_BLOCK_GROUP_SIZE;
    size_t dot_values = (size_t)groups * rows;
    int16_t *quantized = malloc_uncached((size_t)cols * sizeof(int16_t));
    int32_t *dots = malloc_uncached(dot_values * sizeof(int32_t));
    int32_t *group_sums = malloc((size_t)groups * sizeof(int32_t));
    float *activation_scale = malloc(sizeof(float));
    rspq_block_t **blocks = malloc((size_t)groups * sizeof(rspq_block_t *));
    if (!quantized || !dots || !group_sums || !activation_scale || !blocks) {
        if (quantized) free_uncached(quantized);
        if (dots) free_uncached(dots);
        if (group_sums) free(group_sums);
        if (activation_scale) free(activation_scale);
        if (blocks) free(blocks);
        return false;
    }

    for (uint32_t vector = 0; vector < vectors; ++vector) {
        uint32_t quant_start = TICKS_READ();
        const float *source = input + (size_t)vector * cols;
        float max_abs = 0.0f;
        for (uint32_t col = 0; col < cols; ++col) {
            float value = fabsf(source[col]);
            if (value > max_abs)
                max_abs = value;
        }
        float scale = max_abs == 0.0f ? 1.0f : max_abs / 32767.0f;
        *activation_scale = scale;
        for (uint32_t col = 0; col < cols; ++col) {
            long rounded = lrintf(source[col] / scale);
            if (rounded > 32767) rounded = 32767;
            if (rounded < -32767) rounded = -32767;
            quantized[col] = (int16_t)rounded;
        }
        for (uint32_t group = 0; group < groups; ++group) {
            int32_t sum = 0;
            for (uint32_t col = 0; col < SMOL_BLOCK_GROUP_SIZE; ++col)
                sum += quantized[group * SMOL_BLOCK_GROUP_SIZE + col];
            group_sums[group] = sum;
        }
        timing->quant_ticks += TICKS_READ() - quant_start;

        uint32_t setup_start = TICKS_READ();
        for (uint32_t group = 0; group < groups; ++group) {
            const uint8_t *group_weights = codes +
                (size_t)group * rows * (SMOL_BLOCK_GROUP_SIZE / 2u);
            const int16_t *group_activation = quantized +
                group * SMOL_BLOCK_GROUP_SIZE;
            int32_t *group_output = dots + (size_t)group * rows;
            blocks[group] = gemv_i4_make_block(group_weights,
                group_activation, group_output, SMOL_BLOCK_GROUP_SIZE, rows);
            if (!blocks[group]) {
                timing->block_setup_ticks += TICKS_READ() - setup_start;
                for (uint32_t j = 0; j < group; ++j)
                    rspq_block_free(blocks[j]);
                free_uncached(quantized);
                free_uncached(dots);
                free(group_sums);
                free(activation_scale);
                free(blocks);
                return false;
            }
        }
        timing->block_setup_ticks += TICKS_READ() - setup_start;

        uint32_t rsp_start = TICKS_READ();
        for (uint32_t group = 0; group < groups; ++group)
            rspq_block_run(blocks[group]);
        rspq_wait();
        timing->rsp_ticks += TICKS_READ() - rsp_start;

        uint32_t epilogue_start = TICKS_READ();
        for (uint32_t row = 0; row < rows; ++row) {
            float accumulated = 0.0f;
            for (uint32_t group = 0; group < groups; ++group) {
                size_t metadata = ((size_t)row * groups + group) * 4u;
                float weight_scale = read_le_f32(scale_bytes + metadata);
                float weight_bias = read_le_f32(bias_bytes + metadata);
                int32_t dot = dots[(size_t)group * rows + row];
                int32_t activation_sum = group_sums[group];
                accumulated += (weight_scale * (float)dot +
                    (weight_bias + 8.0f * weight_scale) * (float)activation_sum) *
                    *activation_scale;
            }
            output[(size_t)vector * rows + row] = accumulated;
        }
        timing->epilogue_ticks += TICKS_READ() - epilogue_start;

        for (uint32_t group = 0; group < groups; ++group) {
            rspq_block_free(blocks[group]);
            blocks[group] = NULL;
        }
    }
    free_uncached(quantized);
    free_uncached(dots);
    free(group_sums);
    free(activation_scale);
    free(blocks);
    return true;
}

static bool compare_reference_named(const uint8_t *pack,
    const smol_reference_t *reference, uint32_t expected_id,
    const float *actual, uint32_t count, const char *record_name)
{
    if (reference->id != expected_id || reference->bytes != count * 4u)
        return false;
    const uint8_t *expected = pack + reference->offset;
    double squared = 0.0;
    float max_error = 0.0f;
    uint32_t mismatch_001 = 0;
    bool finite = true;
    for (uint32_t i = 0; i < count; ++i) {
        float reference_value = read_le_f32(expected + (size_t)i * 4u);
        float error = fabsf(actual[i] - reference_value);
        if (!isfinite(actual[i])) finite = false;
        if (error > max_error) max_error = error;
        if (error > 0.01f) ++mismatch_001;
        squared += (double)error * error;
    }
    uint32_t max_micro = (uint32_t)(max_error * 1000000.0f + 0.5f);
    uint32_t rmse_micro = (uint32_t)(sqrt(squared / count) * 1000000.0 + 0.5);
    debugf("T64BENCH,SMOL_BLOCK_%s,id=%" PRIu32 ",count=%" PRIu32
        ",max_error_micro=%" PRIu32 ",rmse_micro=%" PRIu32
        ",mismatch_over_0p01=%" PRIu32 ",finite=%u\n",
        record_name, expected_id, count, max_micro, rmse_micro, mismatch_001,
        finite ? 1u : 0u);
    return finite;
}

static bool compare_reference(const uint8_t *pack,
    const smol_reference_t *reference, uint32_t expected_id,
    const float *actual, uint32_t count)
{
    bool matches_reference = compare_reference_named(pack, reference,
        expected_id, actual, count, "STAGE");
    bool matches_oracle = compare_reference_named(pack,
        reference + SMOL_ORACLE_REF_OFFSET,
        expected_id + SMOL_ORACLE_REF_OFFSET, actual, count, "ORACLE_STAGE");
    return matches_reference && matches_oracle;
}

static void rotate_rope_vector(float *vector, uint32_t position,
    uint32_t head_dim, float theta)
{
    const uint32_t half = head_dim / 2u;
    for (uint32_t pair = 0; pair < half; ++pair) {
        float exponent = -2.0f * (float)pair / (float)head_dim;
        float inverse_frequency = powf(theta, exponent);
        float angle = (float)position * inverse_frequency;
        float cosine = cosf(angle);
        float sine = sinf(angle);
        float first = vector[pair];
        float second = vector[pair + half];
        vector[pair] = first * cosine - second * sine;
        vector[pair + half] = first * sine + second * cosine;
    }
}

static void apply_rope(float *values, uint32_t rows, uint32_t heads,
    uint32_t head_dim, float theta)
{
    for (uint32_t position = 0; position < rows; ++position) {
        for (uint32_t head = 0; head < heads; ++head) {
            float *vector = values +
                ((size_t)position * heads + head) * head_dim;
            rotate_rope_vector(vector, position, head_dim, theta);
        }
    }
}

static void grouped_query_attention(const float *query, const float *keys,
    const float *values, float *context, uint32_t seq_len,
    uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim)
{
    float scores[128];
    float probabilities[128];
    float scale = 1.0f / sqrtf((float)head_dim);
    uint32_t heads_per_kv = q_heads / kv_heads;
    for (uint32_t target = 0; target < seq_len; ++target) {
        uint32_t causal_len = target + 1u;
        for (uint32_t head = 0; head < q_heads; ++head) {
            uint32_t kv_head = head / heads_per_kv;
            const float *q = query +
                (size_t)target * (q_heads * head_dim) +
                (size_t)head * head_dim;
            float maximum = -INFINITY;
            for (uint32_t position = 0; position < causal_len; ++position) {
                const float *k = keys +
                    ((size_t)position * kv_heads + kv_head) * head_dim;
                float dot = 0.0f;
                for (uint32_t i = 0; i < head_dim; ++i)
                    dot += q[i] * k[i];
                scores[position] = dot * scale;
                if (scores[position] > maximum) maximum = scores[position];
            }
            float denominator = 0.0f;
            for (uint32_t position = 0; position < causal_len; ++position) {
                probabilities[position] = expf(scores[position] - maximum);
                denominator += probabilities[position];
            }
            for (uint32_t position = 0; position < causal_len; ++position)
                probabilities[position] /= denominator;
            float *out = context +
                (size_t)target * (q_heads * head_dim) +
                (size_t)head * head_dim;
            for (uint32_t i = 0; i < head_dim; ++i) {
                float sum = 0.0f;
                for (uint32_t position = 0; position < causal_len; ++position) {
                    const float *v = values +
                        ((size_t)position * kv_heads + kv_head) * head_dim;
                    sum += probabilities[position] * v[i];
                }
                out[i] = sum;
            }
        }
    }
}

static void silu_product_in_place(float *gate, const float *up,
    uint32_t rows, uint32_t width)
{
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t i = 0; i < width; ++i) {
            size_t index = (size_t)row * width + i;
            float value = gate[index];
            float sigmoid;
            if (value >= 0.0f) {
                float z = expf(-value);
                sigmoid = 1.0f / (1.0f + z);
            } else {
                float z = expf(value);
                sigmoid = z / (1.0f + z);
            }
            gate[index] = (value * sigmoid) * up[index];
        }
    }
}

bool benchmark_smol_block_probe(void)
{
    uint32_t read_start = TICKS_READ();
    int fs_status = benchmark_dfs_init();
    int rom_bytes = dfs_rom_size(SMOL_BLOCK_FILE);
    if (fs_status != DFS_ESUCCESS || rom_bytes < (int)SMOL_BLOCK_HEADER_BYTES) {
        smol_block_error("missing_asset_or_short_file", (uint32_t)rom_bytes);
        return false;
    }
    int opened = dfs_open(SMOL_BLOCK_FILE);
    if (opened < 0) {
        smol_block_error("open_failed", (uint32_t)opened);
        return false;
    }
    uint32_t handle = (uint32_t)opened;
    uint8_t header[SMOL_BLOCK_HEADER_BYTES];
    if (dfs_read(header, 1, sizeof(header), handle) != (int)sizeof(header) ||
        memcmp(header, "T64SMB01", 8u) != 0 || read_be_u32(header + 8) != 1u) {
        dfs_close(handle);
        smol_block_error("invalid_pack_header", 0);
        return false;
    }
    uint32_t total_bytes = read_be_u32(header + 12);
    uint32_t seq_len = read_be_u32(header + 16);
    uint32_t target_position = read_be_u32(header + 20);
    uint32_t hidden = read_be_u32(header + 24);
    uint32_t ffn_width = read_be_u32(header + 28);
    uint32_t q_heads = read_be_u32(header + 32);
    uint32_t kv_heads = read_be_u32(header + 36);
    uint32_t head_dim = read_be_u32(header + 40);
    uint32_t group_size = read_be_u32(header + 44);
    uint32_t token_offset = read_be_u32(header + 48);
    uint32_t norm1_offset = read_be_u32(header + 52);
    uint32_t norm2_offset = read_be_u32(header + 56);
    uint32_t weight_dir_offset = read_be_u32(header + 60);
    uint32_t ref_dir_offset = read_be_u32(header + 64);
    uint32_t ref_count = read_be_u32(header + 68);
    uint32_t data_offset = read_be_u32(header + 72);
    float rope_theta = read_le_f32(header + 76);
    float rms_epsilon = read_le_f32(header + 80);
    uint32_t layer_index = read_be_u32(header + 84);
    uint32_t input_state_offset = read_be_u32(header + 88);

    if (total_bytes != (uint32_t)rom_bytes || seq_len == 0 ||
        seq_len > 128u || target_position + 1u != seq_len ||
        hidden != 576u || ffn_width != 1536u || q_heads != 9u ||
        kv_heads != 3u || head_dim != 64u || group_size != 64u ||
        layer_index >= 30u ||
        q_heads * head_dim != hidden || hidden % group_size != 0 ||
        !pack_range_ok(token_offset, seq_len * 4u, total_bytes) ||
        !pack_range_ok(norm1_offset, hidden * 4u, total_bytes) ||
        !pack_range_ok(norm2_offset, hidden * 4u, total_bytes) ||
        (layer_index == 0u && input_state_offset != 0u) ||
        (layer_index > 0u && !pack_range_ok(input_state_offset,
            seq_len * hidden * 4u, total_bytes)) ||
        data_offset > total_bytes) {
        dfs_close(handle);
        smol_block_error("unexpected_pack_dimensions_or_offsets", total_bytes);
        return false;
    }

    uint8_t *pack = malloc(total_bytes);
    if (!pack) {
        dfs_close(handle);
        smol_block_error("pack_allocation_failed", total_bytes);
        return false;
    }
    memcpy(pack, header, sizeof(header));
    int remainder = dfs_read(pack + sizeof(header), 1,
        total_bytes - sizeof(header), handle);
    uint32_t read_ticks = TICKS_READ() - read_start;
    dfs_close(handle);
    if (remainder != (int)(total_bytes - sizeof(header))) {
        free(pack);
        smol_block_error("short_pack_read", (uint32_t)remainder);
        return false;
    }

    smol_matrix_t matrices[SMOL_BLOCK_WEIGHT_COUNT];
    smol_reference_t references[SMOL_BLOCK_REF_COUNT];
    if (!read_matrix_directory(pack, total_bytes, weight_dir_offset, matrices) ||
        !read_reference_directory(pack, total_bytes, ref_dir_offset,
            ref_count, references) || matrices[0].rows != seq_len ||
        matrices[0].cols != hidden || matrices[1].rows != hidden ||
        matrices[1].cols != hidden || matrices[2].rows != kv_heads * head_dim ||
        matrices[2].cols != hidden || matrices[3].rows != kv_heads * head_dim ||
        matrices[3].cols != hidden || matrices[4].rows != hidden ||
        matrices[4].cols != hidden || matrices[5].rows != ffn_width ||
        matrices[5].cols != hidden || matrices[6].rows != ffn_width ||
        matrices[6].cols != hidden || matrices[7].rows != hidden ||
        matrices[7].cols != ffn_width) {
        free(pack);
        smol_block_error("invalid_tensor_directory", weight_dir_offset);
        return false;
    }
    for (uint32_t i = 1; i < SMOL_BLOCK_WEIGHT_COUNT; ++i) {
        if (!matrices[i].signed_codes) {
            free(pack);
            smol_block_error("projection_weights_not_signed", i);
            return false;
        }
    }
    uint32_t token_ids[128];
    for (uint32_t i = 0; i < seq_len; ++i)
        token_ids[i] = read_be_u32(pack + token_offset + i * 4u);

    size_t packed_weight_bytes = 0;
    for (uint32_t i = 0; i < SMOL_BLOCK_WEIGHT_COUNT; ++i)
        packed_weight_bytes += matrices[i].packed_bytes;
    uint8_t *rsp_codes = malloc_uncached(packed_weight_bytes);
    if (!rsp_codes) {
        free(pack);
        smol_block_error("rsp_weight_buffer_allocation_failed",
            (uint32_t)packed_weight_bytes);
        return false;
    }
    const uint8_t *matrix_codes[SMOL_BLOCK_WEIGHT_COUNT];
    uint32_t copy_start = TICKS_READ();
    size_t copy_offset = 0;
    for (uint32_t i = 0; i < SMOL_BLOCK_WEIGHT_COUNT; ++i) {
        matrix_codes[i] = rsp_codes + copy_offset;
        memcpy(rsp_codes + copy_offset, pack + matrices[i].packed_offset,
            matrices[i].packed_bytes);
        copy_offset += matrices[i].packed_bytes;
    }
    uint32_t weight_copy_ticks = TICKS_READ() - copy_start;

    uint32_t kv_width = kv_heads * head_dim;
    float *embedding = NULL;
    float *normalized = NULL;
    float *q_projected = NULL;
    float *k_projected = NULL;
    float *v_projected = NULL;
    float *context = NULL;
    float *gate = NULL;
    float *up = NULL;
    embedding = malloc((size_t)seq_len * hidden * sizeof(float));
    normalized = malloc((size_t)seq_len * hidden * sizeof(float));
    q_projected = malloc((size_t)seq_len * hidden * sizeof(float));
    k_projected = malloc((size_t)seq_len * kv_width * sizeof(float));
    v_projected = malloc((size_t)seq_len * kv_width * sizeof(float));
    context = malloc((size_t)seq_len * hidden * sizeof(float));
    gate = malloc((size_t)seq_len * ffn_width * sizeof(float));
    up = malloc((size_t)seq_len * ffn_width * sizeof(float));
    bool allocated = embedding && normalized && q_projected && k_projected &&
        v_projected && context && gate && up;
    if (!allocated) {
        smol_block_error("activation_allocation_failed", 0);
        goto cleanup;
    }

    uint32_t embedding_start = TICKS_READ();
    if (layer_index == 0u) {
        dequantize_embedding_rows(pack, &matrices[0], embedding);
    } else {
        for (size_t i = 0; i < (size_t)seq_len * hidden; ++i)
            embedding[i] = read_le_f32(pack + input_state_offset + i * 4u);
    }
    uint32_t embedding_ticks = TICKS_READ() - embedding_start;
    if (!compare_reference(pack, &references[SMOL_REF_EMBEDDING],
        SMOL_REF_EMBEDDING, embedding, seq_len * hidden))
        goto cleanup;

    uint32_t norm_start = TICKS_READ();
    rms_norm(embedding, normalized, seq_len, hidden,
        pack + norm1_offset, rms_epsilon);
    uint32_t norm1_ticks = TICKS_READ() - norm_start;
    if (!compare_reference(pack, &references[SMOL_REF_INPUT_NORM],
        SMOL_REF_INPUT_NORM, normalized, seq_len * hidden))
        goto cleanup;

    rspq_init();
    gemv_i4_init();
    smol_projection_timing_t qkv_timing = {0};
    if (!run_groupwise_projection(matrix_codes[1],
        pack + matrices[1].scales_offset, pack + matrices[1].biases_offset,
        hidden, hidden, normalized, seq_len, q_projected, &qkv_timing) ||
        !run_groupwise_projection(matrix_codes[2],
        pack + matrices[2].scales_offset, pack + matrices[2].biases_offset,
        kv_width, hidden, normalized, seq_len, k_projected, &qkv_timing) ||
        !run_groupwise_projection(matrix_codes[3],
        pack + matrices[3].scales_offset, pack + matrices[3].biases_offset,
        kv_width, hidden, normalized, seq_len, v_projected, &qkv_timing)) {
        smol_block_error("qkv_rsp_projection_failed", 0);
        goto cleanup;
    }
    uint32_t target_offset = target_position * hidden;
    if (!compare_reference(pack, &references[SMOL_REF_Q_PROJECTION],
        SMOL_REF_Q_PROJECTION, q_projected + target_offset, hidden) ||
        !compare_reference(pack, &references[SMOL_REF_V_PROJECTION],
        SMOL_REF_V_PROJECTION, v_projected, seq_len * kv_width))
        goto cleanup;

    uint32_t rope_attention_start = TICKS_READ();
    apply_rope(q_projected, seq_len, q_heads, head_dim, rope_theta);
    apply_rope(k_projected, seq_len, kv_heads, head_dim, rope_theta);
    grouped_query_attention(q_projected, k_projected, v_projected, context,
        seq_len, q_heads, kv_heads, head_dim);
    uint32_t rope_attention_ticks = TICKS_READ() - rope_attention_start;
    if (!compare_reference(pack, &references[SMOL_REF_Q_ROPE],
        SMOL_REF_Q_ROPE, q_projected + target_offset, hidden) ||
        !compare_reference(pack, &references[SMOL_REF_K_ROPE],
        SMOL_REF_K_ROPE, k_projected, seq_len * kv_width) ||
        !compare_reference(pack, &references[SMOL_REF_ATTENTION_CONTEXT],
        SMOL_REF_ATTENTION_CONTEXT, context + target_offset, hidden))
        goto cleanup;

    smol_projection_timing_t output_timing = {0};
    /* Same-width in-place projection is safe with per-vector input staging. */
    if (!run_groupwise_projection(matrix_codes[4],
        pack + matrices[4].scales_offset, pack + matrices[4].biases_offset,
        hidden, hidden, context, seq_len, context, &output_timing)) {
        smol_block_error("o_projection_failed", 0);
        goto cleanup;
    }

    uint32_t residual_norm_start = TICKS_READ();
    for (size_t i = 0; i < (size_t)seq_len * hidden; ++i)
        embedding[i] += context[i];
    if (!compare_reference(pack, &references[SMOL_REF_O_PROJECTION],
        SMOL_REF_O_PROJECTION, context + target_offset, hidden) ||
        !compare_reference(pack, &references[SMOL_REF_ATTENTION_RESIDUAL],
        SMOL_REF_ATTENTION_RESIDUAL, embedding + target_offset, hidden))
        goto cleanup;
    rms_norm(embedding, normalized, seq_len, hidden,
        pack + norm2_offset, rms_epsilon);
    uint32_t residual_norm_ticks = TICKS_READ() - residual_norm_start;
    if (!compare_reference(pack, &references[SMOL_REF_POST_NORM],
        SMOL_REF_POST_NORM, normalized + target_offset, hidden))
        goto cleanup;

    smol_projection_timing_t mlp_timing = {0};
    if (!run_groupwise_projection(matrix_codes[5],
        pack + matrices[5].scales_offset, pack + matrices[5].biases_offset,
        ffn_width, hidden, normalized, seq_len, gate, &mlp_timing) ||
        !run_groupwise_projection(matrix_codes[6],
        pack + matrices[6].scales_offset, pack + matrices[6].biases_offset,
        ffn_width, hidden, normalized, seq_len, up, &mlp_timing)) {
        smol_block_error("gate_up_rsp_projection_failed", 0);
        goto cleanup;
    }
    uint32_t ffn_target_offset = target_position * ffn_width;
    if (!compare_reference(pack, &references[SMOL_REF_GATE],
        SMOL_REF_GATE, gate + ffn_target_offset, ffn_width) ||
        !compare_reference(pack, &references[SMOL_REF_UP],
        SMOL_REF_UP, up + ffn_target_offset, ffn_width))
        goto cleanup;

    uint32_t swiglu_start = TICKS_READ();
    silu_product_in_place(gate, up, seq_len, ffn_width);
    uint32_t swiglu_ticks = TICKS_READ() - swiglu_start;
    if (!compare_reference(pack, &references[SMOL_REF_SWIGLU],
        SMOL_REF_SWIGLU, gate + ffn_target_offset, ffn_width))
        goto cleanup;

    if (!run_groupwise_projection(matrix_codes[7],
        pack + matrices[7].scales_offset, pack + matrices[7].biases_offset,
        hidden, ffn_width, gate, seq_len, context, &mlp_timing)) {
        smol_block_error("down_rsp_projection_failed", 0);
        goto cleanup;
    }
    if (!compare_reference(pack, &references[SMOL_REF_DOWN],
        SMOL_REF_DOWN, context + target_offset, hidden))
        goto cleanup;
    uint32_t final_residual_start = TICKS_READ();
    for (size_t i = 0; i < (size_t)seq_len * hidden; ++i)
        embedding[i] += context[i];
    uint32_t final_residual_ticks = TICKS_READ() - final_residual_start;
    uint32_t mlp_activation_ticks = swiglu_ticks + final_residual_ticks;
    if (!compare_reference(pack, &references[SMOL_REF_BLOCK_OUTPUT_SINGLE_QUERY],
        SMOL_REF_BLOCK_OUTPUT_SINGLE_QUERY, embedding + target_offset, hidden) ||
        !compare_reference(pack, &references[SMOL_REF_BLOCK_OUTPUT_FULL_PREFILL],
        SMOL_REF_BLOCK_OUTPUT_FULL_PREFILL, embedding + target_offset, hidden) ||
        !compare_reference_named(pack,
            &references[SMOL_FULL_PREFILL_ORACLE_REF],
            SMOL_FULL_PREFILL_ORACLE_REF, embedding, seq_len * hidden,
            "PREFILL_ORACLE"))
        goto cleanup;

    size_t activation_bytes =
        (4u * (size_t)seq_len * hidden +
         2u * (size_t)seq_len * kv_width +
         2u * (size_t)seq_len * ffn_width) * sizeof(float);
    size_t explicit_live_bytes = (size_t)total_bytes + packed_weight_bytes +
        activation_bytes;
    size_t projection_scratch_bytes = 0;
    for (uint32_t i = 1; i < SMOL_BLOCK_WEIGHT_COUNT; ++i) {
        size_t groups = matrices[i].groups;
        size_t scratch = (size_t)matrices[i].cols * sizeof(int16_t) +
            groups * matrices[i].rows * sizeof(int32_t) +
            groups * sizeof(int32_t) + sizeof(float) +
            groups * sizeof(rspq_block_t *);
        if (scratch > projection_scratch_bytes)
            projection_scratch_bytes = scratch;
    }
    size_t tracked_peak_bytes = explicit_live_bytes + projection_scratch_bytes;
    uint32_t kv_state_bytes = 2u * seq_len * kv_width * sizeof(float);
    uint32_t projection_ticks = qkv_timing.quant_ticks +
        qkv_timing.block_setup_ticks + qkv_timing.rsp_ticks +
        qkv_timing.epilogue_ticks + output_timing.quant_ticks +
        output_timing.block_setup_ticks + output_timing.rsp_ticks +
        output_timing.epilogue_ticks + mlp_timing.quant_ticks +
        mlp_timing.block_setup_ticks + mlp_timing.rsp_ticks +
        mlp_timing.epilogue_ticks;
    uint32_t total_ticks = read_ticks + weight_copy_ticks + embedding_ticks +
        norm1_ticks + projection_ticks + rope_attention_ticks +
        residual_norm_ticks + mlp_activation_ticks;
    debugf("T64BENCH,SMOL_PREFILL_RESULT,layer=%" PRIu32
        ",seq_len=%" PRIu32
        ",target_pos=%" PRIu32 ",target_id=%" PRIu32
        ",matrix_bytes=%" PRIu32 ",pack_bytes=%" PRIu32
        ",kv_state_bytes=%" PRIu32 ",activation_bytes=%" PRIu32
        ",explicit_live_bytes=%" PRIu32
        ",projection_scratch_bytes=%" PRIu32
        ",tracked_peak_bytes=%" PRIu32 ",rdram_bytes=%" PRIu32
        ",read_ticks=%" PRIu32 ",weight_copy_ticks=%" PRIu32
        ",embedding_ticks=%" PRIu32 ",norm1_ticks=%" PRIu32
        ",qkv_quant_ticks=%" PRIu32 ",qkv_setup_ticks=%" PRIu32
        ",qkv_rsp_ticks=%" PRIu32 ",qkv_epilogue_ticks=%" PRIu32
        ",rope_attention_ticks=%" PRIu32 ",o_proj_ticks=%" PRIu32
        ",residual_norm_ticks=%" PRIu32
        ",mlp_quant_ticks=%" PRIu32 ",mlp_setup_ticks=%" PRIu32
        ",mlp_rsp_ticks=%" PRIu32 ",mlp_epilogue_ticks=%" PRIu32
        ",mlp_activation_ticks=%" PRIu32
        ",total_ticks=%" PRIu32 "\n",
        layer_index, seq_len, target_position, token_ids[target_position],
        (uint32_t)(packed_weight_bytes - matrices[0].packed_bytes),
        total_bytes, kv_state_bytes, (uint32_t)activation_bytes,
        (uint32_t)explicit_live_bytes, (uint32_t)projection_scratch_bytes,
        (uint32_t)tracked_peak_bytes, (uint32_t)get_memory_size(), read_ticks,
        weight_copy_ticks, embedding_ticks, norm1_ticks,
        qkv_timing.quant_ticks, qkv_timing.block_setup_ticks,
        qkv_timing.rsp_ticks, qkv_timing.epilogue_ticks,
        rope_attention_ticks, output_timing.quant_ticks +
            output_timing.block_setup_ticks + output_timing.rsp_ticks +
            output_timing.epilogue_ticks, residual_norm_ticks,
        mlp_timing.quant_ticks, mlp_timing.block_setup_ticks,
        mlp_timing.rsp_ticks, mlp_timing.epilogue_ticks,
        mlp_activation_ticks, total_ticks);
    console_set_render_mode(RENDER_MANUAL);
    console_clear();
    printf("SMOL LAYER %" PRIu32 " CAUSAL PREFILL\n\n", layer_index);
    printf("Prompt: %" PRIu32 " tokens; all positions computed\n", seq_len);
    printf("Pack/activation: %" PRIu32 " / %" PRIu32 " bytes\n",
        total_bytes, (uint32_t)activation_bytes);
    printf("Tracked live/peak: %" PRIu32 " / %" PRIu32 " bytes\n",
        (uint32_t)explicit_live_bytes, (uint32_t)tracked_peak_bytes);
    printf("Read/weight copy: %" PRIu32 " / %" PRIu32 " ticks\n",
        read_ticks, weight_copy_ticks);
    printf("All causal block outputs match refs; see log.\n");
    console_render();
    dump_hidden_state(layer_index, embedding, seq_len * hidden);
    debugf("T64BENCH,SMOL_PREFILL_DONE,1\nT64BENCH,DONE\n");
    fflush(stderr);

    free_uncached(rsp_codes);
    free(pack);
    free(embedding);
    free(normalized);
    free(q_projected);
    free(k_projected);
    free(v_projected);
    free(context);
    free(gate);
    free(up);
    return true;

cleanup:
    free_uncached(rsp_codes);
    free(pack);
    free(embedding);
    free(normalized);
    free(q_projected);
    free(k_projected);
    free(v_projected);
    free(context);
    free(gate);
    free(up);
    debugf("T64BENCH,SMOL_PREFILL_DONE,0\nT64BENCH,DONE\n");
    fflush(stderr);
    return false;
}
