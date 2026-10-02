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
#include "smol_layer_probe.h"

#define SMOL_LAYER_PACK_FILE "model_weights.bin"
#define SMOL_LAYER_HEADER_BYTES 64u
#define SMOL_LAYER_ROWS 576u
#define SMOL_LAYER_COLS 576u
#define SMOL_LAYER_GROUP_SIZE 64u
#define SMOL_LAYER_GROUPS 9u
#define SMOL_LAYER_WEIGHT_BYTES (SMOL_LAYER_ROWS * SMOL_LAYER_COLS / 2u)
#define SMOL_LAYER_GROUP_WEIGHT_BYTES (SMOL_LAYER_ROWS * SMOL_LAYER_GROUP_SIZE / 2u)
#define SMOL_LAYER_SCALE_BYTES (SMOL_LAYER_ROWS * SMOL_LAYER_GROUPS * 4u)
#define SMOL_LAYER_ACTIVATION_BYTES (SMOL_LAYER_COLS * 2u)
#define SMOL_LAYER_REFERENCE_BYTES (SMOL_LAYER_ROWS * 4u)
#define SMOL_LAYER_ACTIVATION_SCALE_BYTES 4u
#define SMOL_LAYER_PAYLOAD_BYTES (SMOL_LAYER_WEIGHT_BYTES + \
    2u * SMOL_LAYER_SCALE_BYTES + SMOL_LAYER_ACTIVATION_BYTES + \
    2u * SMOL_LAYER_REFERENCE_BYTES + SMOL_LAYER_ACTIVATION_SCALE_BYTES)

static uint32_t read_be_u32(const uint8_t *bytes)
{
    return ((uint32_t)bytes[0] << 24) |
        ((uint32_t)bytes[1] << 16) |
        ((uint32_t)bytes[2] << 8) | bytes[3];
}

static uint32_t read_le_u32(const uint8_t *bytes)
{
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
        ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

static int16_t read_le_i16(const uint8_t *bytes)
{
    uint16_t value = (uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8);
    return (int16_t)value;
}

static float read_le_f32(const uint8_t *bytes)
{
    uint32_t bits = read_le_u32(bytes);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static void smol_layer_probe_error(const char *reason, int detail)
{
    debugf("T64BENCH,SMOL_LAYER_ERROR,%s,%d\n", reason, detail);
    console_set_render_mode(RENDER_MANUAL);
    console_clear();
    printf("SMOL LAYER PROBE ERROR\n\n%s\nvalue: %d\n", reason, detail);
    console_render();
}

bool benchmark_smol_layer_probe(void)
{
    int fs_status = benchmark_dfs_init();
    int rom_bytes = dfs_rom_size(SMOL_LAYER_PACK_FILE);
    if (fs_status != DFS_ESUCCESS || rom_bytes !=
        (int)(SMOL_LAYER_HEADER_BYTES + SMOL_LAYER_PAYLOAD_BYTES)) {
        smol_layer_probe_error("missing_asset_or_unexpected_size", rom_bytes);
        return false;
    }

    int opened = dfs_open(SMOL_LAYER_PACK_FILE);
    if (opened < 0) {
        smol_layer_probe_error("open_failed", opened);
        return false;
    }
    uint32_t handle = (uint32_t)opened;
    uint8_t header[SMOL_LAYER_HEADER_BYTES];
    bool header_ok = dfs_read(header, 1, sizeof(header), handle) ==
        (int)sizeof(header) && memcmp(header, "T64G64Q2", 8u) == 0 &&
        read_be_u32(header + 8) == 1u &&
        read_be_u32(header + 12) == SMOL_LAYER_ROWS &&
        read_be_u32(header + 16) == SMOL_LAYER_COLS &&
        read_be_u32(header + 20) == SMOL_LAYER_GROUP_SIZE &&
        read_be_u32(header + 24) == SMOL_LAYER_GROUPS &&
        read_be_u32(header + 28) == SMOL_LAYER_WEIGHT_BYTES &&
        read_be_u32(header + 32) == SMOL_LAYER_ROWS * SMOL_LAYER_GROUPS &&
        read_be_u32(header + 36) == SMOL_LAYER_ROWS * SMOL_LAYER_GROUPS &&
        read_be_u32(header + 40) == SMOL_LAYER_COLS &&
        read_be_u32(header + 44) == SMOL_LAYER_ROWS &&
        read_be_u32(header + 48) == 1u &&
        read_be_u32(header + 52) == 1u &&
        read_be_u32(header + 56) == SMOL_LAYER_ROWS &&
        read_be_u32(header + 60) == 0u;
    if (!header_ok) {
        smol_layer_probe_error("invalid_pack_header", 0);
        dfs_close(handle);
        return false;
    }

    uint8_t *payload = malloc(SMOL_LAYER_PAYLOAD_BYTES);
    uint8_t *group_weights = malloc_uncached(SMOL_LAYER_WEIGHT_BYTES);
    int16_t *activations = malloc_uncached(SMOL_LAYER_COLS * sizeof(int16_t));
    int32_t *dots = malloc_uncached(SMOL_LAYER_GROUPS * SMOL_LAYER_ROWS * sizeof(int32_t));
    float *output = malloc(SMOL_LAYER_ROWS * sizeof(float));
    if (!payload || !group_weights || !activations || !dots || !output) {
        smol_layer_probe_error("allocation_failed", SMOL_LAYER_PAYLOAD_BYTES);
        if (payload) free(payload);
        if (group_weights) free_uncached(group_weights);
        if (activations) free_uncached(activations);
        if (dots) free_uncached(dots);
        if (output) free(output);
        dfs_close(handle);
        return false;
    }

    uint32_t read_start = TICKS_READ();
    int payload_read = dfs_read(payload, 1, SMOL_LAYER_PAYLOAD_BYTES, handle);
    uint32_t read_ticks = TICKS_READ() - read_start;
    dfs_close(handle);
    if (payload_read != (int)SMOL_LAYER_PAYLOAD_BYTES) {
        smol_layer_probe_error("short_payload_read", payload_read);
        free(payload);
        free_uncached(group_weights);
        free_uncached(activations);
        free_uncached(dots);
        free(output);
        return false;
    }

    const uint8_t *packed = payload;
    const uint8_t *scales = packed + SMOL_LAYER_WEIGHT_BYTES;
    const uint8_t *biases = scales + SMOL_LAYER_SCALE_BYTES;
    const uint8_t *activation_data = biases + SMOL_LAYER_SCALE_BYTES;
    const uint8_t *reference = activation_data + SMOL_LAYER_ACTIVATION_BYTES;
    const uint8_t *activation_scale_data = reference + SMOL_LAYER_REFERENCE_BYTES;
    const uint8_t *model_reference = activation_scale_data +
        SMOL_LAYER_ACTIVATION_SCALE_BYTES;
    float activation_scale = read_le_f32(activation_scale_data);
    int32_t group_sum[SMOL_LAYER_GROUPS] = {0};

    uint32_t unpack_start = TICKS_READ();
    for (uint32_t i = 0; i < SMOL_LAYER_COLS; ++i)
        activations[i] = read_le_i16(activation_data + i * 2u);
    for (uint32_t group = 0; group < SMOL_LAYER_GROUPS; ++group) {
        for (uint32_t col = 0; col < SMOL_LAYER_GROUP_SIZE; ++col)
            group_sum[group] += activations[group * SMOL_LAYER_GROUP_SIZE + col];
        for (uint32_t row = 0; row < SMOL_LAYER_ROWS; ++row) {
            size_t target_row = ((size_t)group * SMOL_LAYER_ROWS + row) *
                (SMOL_LAYER_GROUP_SIZE / 2u);
            size_t source_row = (size_t)row * SMOL_LAYER_COLS +
                group * SMOL_LAYER_GROUP_SIZE;
            for (uint32_t col = 0; col < SMOL_LAYER_GROUP_SIZE; col += 2u) {
                size_t source_even = source_row + col;
                uint8_t source_byte = packed[source_even >> 1];
                uint8_t code0 = source_byte & 0x0Fu;
                uint8_t code1 = source_byte >> 4;
                uint8_t signed0 = (uint8_t)((code0 - 8u) & 0x0Fu);
                uint8_t signed1 = (uint8_t)((code1 - 8u) & 0x0Fu);
                group_weights[target_row + col / 2u] =
                    (uint8_t)(signed0 | (signed1 << 4));
            }
        }
    }
    uint32_t unpack_ticks = TICKS_READ() - unpack_start;

    rspq_init();
    gemv_i4_init();
    rspq_block_t *blocks[SMOL_LAYER_GROUPS];
    for (uint32_t group = 0; group < SMOL_LAYER_GROUPS; ++group) {
        blocks[group] = gemv_i4_make_block(
            group_weights + group * SMOL_LAYER_GROUP_WEIGHT_BYTES,
            activations + group * SMOL_LAYER_GROUP_SIZE,
            dots + group * SMOL_LAYER_ROWS,
            SMOL_LAYER_GROUP_SIZE, SMOL_LAYER_ROWS);
        if (!blocks[group]) {
            smol_layer_probe_error("rsp_command_allocation_failed", group);
            for (uint32_t i = 0; i < group; ++i)
                rspq_block_free(blocks[i]);
            free(payload);
            free_uncached(group_weights);
            free_uncached(activations);
            free_uncached(dots);
            free(output);
            return false;
        }
    }

    uint32_t compute_start = TICKS_READ();
    for (uint32_t group = 0; group < SMOL_LAYER_GROUPS; ++group)
        rspq_block_run(blocks[group]);
    rspq_wait();
    uint32_t rsp_ticks = TICKS_READ() - compute_start;

    uint32_t epilogue_start = TICKS_READ();
    for (uint32_t row = 0; row < SMOL_LAYER_ROWS; ++row) {
        float value = 0.0f;
        for (uint32_t group = 0; group < SMOL_LAYER_GROUPS; ++group) {
            size_t meta = ((size_t)row * SMOL_LAYER_GROUPS + group) * 4u;
            float scale = read_le_f32(scales + meta);
            float bias = read_le_f32(biases + meta);
            int32_t dot = dots[(size_t)group * SMOL_LAYER_ROWS + row];
            value += (scale * (float)dot + (bias + 8.0f * scale) *
                (float)group_sum[group]) * activation_scale;
        }
        output[row] = value;
    }
    uint32_t epilogue_ticks = TICKS_READ() - epilogue_start;
    uint32_t total_compute_ticks = rsp_ticks + epilogue_ticks;

    double squared_error = 0.0;
    double model_squared_error = 0.0;
    float max_abs_error = 0.0f;
    float model_max_abs_error = 0.0f;
    uint32_t exact_mismatches = 0;
    uint32_t mismatch_001 = 0;
    for (uint32_t row = 0; row < SMOL_LAYER_ROWS; ++row) {
        float expected = read_le_f32(reference + row * 4u);
        float expected_model = read_le_f32(model_reference + row * 4u);
        float error = fabsf(output[row] - expected);
        float model_error = fabsf(output[row] - expected_model);
        if (output[row] != expected)
            ++exact_mismatches;
        if (error > max_abs_error)
            max_abs_error = error;
        if (model_error > model_max_abs_error)
            model_max_abs_error = model_error;
        if (error > 0.01f)
            ++mismatch_001;
        squared_error += (double)error * error;
        model_squared_error += (double)model_error * model_error;
    }
    uint32_t rmse_micro = (uint32_t)(sqrt(squared_error / SMOL_LAYER_ROWS) *
        1000000.0 + 0.5);
    uint32_t model_rmse_micro = (uint32_t)(sqrt(model_squared_error / SMOL_LAYER_ROWS) *
        1000000.0 + 0.5);
    uint32_t max_error_micro = (uint32_t)(max_abs_error * 1000000.0 + 0.5);
    uint32_t model_max_error_micro = (uint32_t)(model_max_abs_error * 1000000.0 + 0.5);
    uint32_t total_ticks = read_ticks + unpack_ticks + total_compute_ticks;
    uint32_t working_buffer_bytes = SMOL_LAYER_PAYLOAD_BYTES + SMOL_LAYER_WEIGHT_BYTES +
        SMOL_LAYER_COLS * sizeof(int16_t) +
        SMOL_LAYER_GROUPS * SMOL_LAYER_ROWS * sizeof(int32_t) +
        SMOL_LAYER_ROWS * sizeof(float);
    bool matched = mismatch_001 == 0;

    debugf("T64BENCH,SMOL_LAYER_QPROJ,rows=%" PRIu32 ",cols=%" PRIu32
        ",groups=%" PRIu32 ",payload_bytes=%" PRIu32
        ",group_weight_bytes=%" PRIu32 ",rdram_bytes=%" PRIu32
        ",working_buffer_bytes=%" PRIu32 ",read_ticks=%" PRIu32
        ",unpack_ticks=%" PRIu32 ",rsp_ticks=%" PRIu32
        ",epilogue_ticks=%" PRIu32 ",total_ticks=%" PRIu32
        ",max_error_micro=%" PRIu32 ",rmse_micro=%" PRIu32
        ",mismatch_exact=%" PRIu32 ",mismatch_over_0p01=%" PRIu32
        ",model_max_error_micro=%" PRIu32 ",model_rmse_micro=%" PRIu32 "\n",
        (uint32_t)SMOL_LAYER_ROWS, (uint32_t)SMOL_LAYER_COLS,
        (uint32_t)SMOL_LAYER_GROUPS, (uint32_t)SMOL_LAYER_PAYLOAD_BYTES,
        (uint32_t)SMOL_LAYER_WEIGHT_BYTES, (uint32_t)get_memory_size(),
        working_buffer_bytes, read_ticks, unpack_ticks, rsp_ticks,
        epilogue_ticks, total_ticks, max_error_micro, rmse_micro,
        exact_mismatches, mismatch_001, model_max_error_micro, model_rmse_micro);
    console_set_render_mode(RENDER_MANUAL);
    console_clear();
    printf("SMOL LAYER 0 Q PROJECTION\n\n");
    printf("Shape/groups: 576x576 / 9x64\n");
    printf("Payload: %" PRIu32 " bytes; buffers: %" PRIu32 " bytes\n",
        (uint32_t)SMOL_LAYER_PAYLOAD_BYTES, working_buffer_bytes);
    printf("Read/unpack: %" PRIu32 " / %" PRIu32 " ticks\n",
        read_ticks, unpack_ticks);
    printf("RSP/epilogue: %" PRIu32 " / %" PRIu32 " ticks\n",
        rsp_ticks, epilogue_ticks);
    printf("Total: %" PRIu32 " ticks (%" PRIu32 " ms guest)\n", total_ticks,
        (uint32_t)((uint64_t)total_ticks * 1000u / TICKS_PER_SECOND));
    printf("Quantized-input max/RMSE: %" PRIu32 " / %" PRIu32 " micro\n",
        max_error_micro, rmse_micro);
    printf("Original-model max error: %" PRIu32 " micro\n",
        model_max_error_micro);
    printf("Quantized-input match at 0.01: %s\n", matched ? "yes" : "no");
    console_render();

    for (uint32_t group = 0; group < SMOL_LAYER_GROUPS; ++group)
        rspq_block_free(blocks[group]);
    free(payload);
    free_uncached(group_weights);
    free_uncached(activations);
    free_uncached(dots);
    free(output);
    return matched;
}
