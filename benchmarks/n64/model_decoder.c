#include <libdragon.h>

#include <inttypes.h>
#ifndef T64_MODEL_NATIVE_HOST
#include <malloc.h>
#endif
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "model_decoder.h"
#include "rsp/gemv.h"

#define MODEL_VOCAB 8192u
#define MODEL_DIM 128u
#define MODEL_LAYERS 6u
#define MODEL_CONTEXT 128u
#define MODEL_ATTENTION_LAYERS 2u
#define MODEL_FFN_DIM 256u
#define MODEL_HEADS 4u
#define MODEL_KV_HEADS 2u
#define MODEL_HEAD_DIM 32u
#define MODEL_EPSILON 1.0e-5f
#define MODEL_QMAX 127

#ifndef T64_MODEL_DECODE_TOKENS
#define T64_MODEL_DECODE_TOKENS 100u
#endif
#define MODEL_DECODE_TOKENS T64_MODEL_DECODE_TOKENS

#ifndef T64_MODEL_PROMPT_FIXTURE
#define T64_MODEL_PROMPT_FIXTURE 3
#endif

#ifndef T64_MODEL_INTERACTIVE_UI
#define T64_MODEL_INTERACTIVE_UI 0
#endif
#ifndef T64_MODEL_UI_AUTORUN
#define T64_MODEL_UI_AUTORUN 0
#endif

#ifndef T64_MODEL_TOP_K
#if T64_MODEL_INTERACTIVE_UI
#define T64_MODEL_TOP_K 40u
#else
#define T64_MODEL_TOP_K 0u
#endif
#endif

#ifndef T64_MODEL_TEMPERATURE_MILLI
#define T64_MODEL_TEMPERATURE_MILLI 800u
#endif

#ifndef T64_MODEL_SAMPLER_SEED
#define T64_MODEL_SAMPLER_SEED 10600u
#endif

#if T64_MODEL_TOP_K < 0
#error "T64_MODEL_TOP_K cannot be negative"
#endif

#if T64_MODEL_TOP_K > MODEL_VOCAB
#error "T64_MODEL_TOP_K cannot exceed the model vocabulary"
#endif

#if T64_MODEL_TOP_K > 0 && T64_MODEL_TEMPERATURE_MILLI <= 0
#error "sampling temperature must be positive when top-k sampling is enabled"
#endif

#if T64_MODEL_TOP_K > 0
#if T64_MODEL_TOP_K > 256
#error "T64_MODEL_TOP_K is capped at 256 to bound decoder stack use"
#endif
static uint32_t model_sampler_rng_state;
#define MODEL_SAMPLER_MODE "topk"
#else
#define MODEL_SAMPLER_MODE "greedy"
#endif

#ifndef T64_CAPTURE_FULL_LOGITS
#define T64_CAPTURE_FULL_LOGITS 0
#endif

#ifndef T64_CAPTURE_FULL_LOGITS_EXTENDED
#define T64_CAPTURE_FULL_LOGITS_EXTENDED 0
#endif

#ifndef T64_MODEL_LIFECYCLE
#define T64_MODEL_LIFECYCLE 0
#endif

#ifndef T64_MODEL_RSP
#define T64_MODEL_RSP 0
#endif

#ifndef T64_MODEL_RSP_DIRECT_READOUT
#define T64_MODEL_RSP_DIRECT_READOUT 0
#endif

#ifndef T64_MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS
#define T64_MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS 0
#endif

#ifndef T64_MODEL_RSP_STAGED_NON_READOUT
#define T64_MODEL_RSP_STAGED_NON_READOUT T64_MODEL_RSP
#endif

#if T64_MODEL_RSP_DIRECT_READOUT && !T64_MODEL_RSP
#error "T64_MODEL_RSP_DIRECT_READOUT requires T64_MODEL_RSP"
#endif

#if T64_MODEL_RSP_STAGED_NON_READOUT && !T64_MODEL_RSP
#error "T64_MODEL_RSP_STAGED_NON_READOUT requires T64_MODEL_RSP"
#endif

#if T64_MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS && !T64_MODEL_RSP_DIRECT_READOUT
#error "T64_MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS requires T64_MODEL_RSP_DIRECT_READOUT"
#endif

#if T64_MODEL_RSP && !T64_MODEL_RSP_DIRECT_READOUT && !T64_MODEL_RSP_STAGED_NON_READOUT
#error "T64_MODEL_RSP requires at least one active RSP route"
#endif

#ifndef T64_MODEL_PROFILE
#define T64_MODEL_PROFILE 0
#endif

#ifndef T64_MODEL_NUMERIC_TRACE
#define T64_MODEL_NUMERIC_TRACE 0
#endif

#ifndef T64_MODEL_FFN_SUBSTEP_TRACE
#define T64_MODEL_FFN_SUBSTEP_TRACE 0
#endif

#ifndef T64_MODEL_NUMERIC_TRACE_POSITION_START
#define T64_MODEL_NUMERIC_TRACE_POSITION_START 52u
#endif

#ifndef T64_MODEL_NUMERIC_TRACE_POSITION_END
#define T64_MODEL_NUMERIC_TRACE_POSITION_END 56u
#endif

enum {
    TENSOR_DTYPE_INT8_ROW_SCALED = 1,
    TENSOR_DTYPE_FP32 = 3,
    LINEAR_PHASE_PREFILL = 0,
    LINEAR_PHASE_DECODE = 1,
    LINEAR_ROLE_MIXER = 0,
    LINEAR_ROLE_FFN = 1,
    LINEAR_ROLE_READOUT = 2,
    LINEAR_PHASE_COUNT = 2,
    LINEAR_ROLE_COUNT = 3,
};

#if T64_MODEL_PROFILE
typedef struct {
    uint64_t calls;
    uint64_t total_ticks;
    uint64_t quantize_ticks;
    uint64_t cpu_dot_epilogue_ticks;
    uint64_t activation_widen_ticks;
    uint64_t weight_stage_ticks;
    uint64_t rsp_command_wait_ticks;
    uint64_t fp32_epilogue_ticks;
} linear_profile_t;

static linear_profile_t linear_profiles[LINEAR_PHASE_COUNT][LINEAR_ROLE_COUNT];
static uint32_t linear_profile_phase = LINEAR_PHASE_PREFILL;
#endif

#if T64_MODEL_RSP
static rspq_block_t *rsp_k128_block;
static rspq_block_t *rsp_k256_block;
#if T64_MODEL_RSP_DIRECT_READOUT
static rspq_block_t *rsp_readout_i8_block;
#endif
static const model_runtime_t *rsp_bound_runtime;
static const uint8_t *rsp_bound_pack;
static uint32_t rsp_block_setup_ticks;
#endif

/* IDs are exported by the same frozen tokenizer used by the host reference. */
static const uint16_t prompt_3_ids[] = {41, 78, 4362, 1405};
static const char *const prompt_3_text = "In 1945 Japan";
static const uint16_t prompt_8_ids[] = {
    36, 581, 261, 1076, 860, 282, 261, 1613, 305, 969, 72, 1248, 12
};
static const char *const prompt_8_text = "During the early years of the twentieth century,";
static const uint16_t prompt_16_ids[] = {
    52, 258, 965, 3748, 337, 261, 2688, 320, 261, 4970, 2095, 282,
    4712, 286, 4643, 1998, 261, 2441
};
static const char *const prompt_16_text =
    "The main reason for the change was the growing cost of maintaining equipment across the region";

#if T64_MODEL_PROMPT_FIXTURE == 3
#define device_prompt_ids prompt_3_ids
#define prompt_text prompt_3_text
#elif T64_MODEL_PROMPT_FIXTURE == 8
#define device_prompt_ids prompt_8_ids
#define prompt_text prompt_8_text
#elif T64_MODEL_PROMPT_FIXTURE == 16
#define device_prompt_ids prompt_16_ids
#define prompt_text prompt_16_text
#else
#error "MODEL_PROMPT_FIXTURE must be 3, 8, or 16"
#endif

#if T64_MODEL_INTERACTIVE_UI
typedef struct {
    const char *text;
    const uint16_t *ids;
    uint32_t token_count;
    uint32_t word_count;
} model_prompt_fixture_t;

static const model_prompt_fixture_t model_prompt_fixtures[] = {
    {prompt_3_text, prompt_3_ids,
        sizeof(prompt_3_ids) / sizeof(prompt_3_ids[0]), 3u},
    {prompt_8_text, prompt_8_ids,
        sizeof(prompt_8_ids) / sizeof(prompt_8_ids[0]), 8u},
    {prompt_16_text, prompt_16_ids,
        sizeof(prompt_16_ids) / sizeof(prompt_16_ids[0]), 16u},
};

static uint16_t model_ui_generated_ids[100];
static uint32_t model_ui_generated_count;
static bool model_ui_cancelled;
static uint8_t *model_ui_tokenizer_asset;
static uint32_t model_ui_tokenizer_pool_offset;
static uint32_t model_ui_tokenizer_pool_bytes;
static uint32_t model_ui_output_text_bytes;
static uint32_t model_ui_utf8_continuations;
static bool model_ui_tokenizer_available;
static char model_ui_output_text[4096];

enum {
    MODEL_UI_TOKENIZER_HEADER_BYTES = 56,
    MODEL_UI_TOKENIZER_RECORD_BYTES = 6,
};

static uint32_t model_ui_read_be_u32(const uint8_t *bytes)
{
    return ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
        ((uint32_t)bytes[2] << 8) | (uint32_t)bytes[3];
}

static uint16_t model_ui_read_be_u16(const uint8_t *bytes)
{
    return (uint16_t)(((uint16_t)bytes[0] << 8) | bytes[1]);
}

static bool model_ui_load_tokenizer(const model_runtime_t *runtime)
{
    static const uint8_t expected_magic[8] = {'T', '6', '4', 'T', 'O', 'K', '1', 0};
    const char *asset_path = "model_tokenizer.bin";
    int rom_bytes = dfs_rom_size(asset_path);
    if (!runtime || rom_bytes < MODEL_UI_TOKENIZER_HEADER_BYTES)
        return false;
    int opened = dfs_open(asset_path);
    if (opened < 0)
        return false;
    uint32_t handle = (uint32_t)opened;
    int file_bytes = dfs_size(handle);
    if (file_bytes != rom_bytes || file_bytes < MODEL_UI_TOKENIZER_HEADER_BYTES) {
        dfs_close(handle);
        return false;
    }
    uint8_t *asset = malloc((size_t)file_bytes);
    if (!asset) {
        dfs_close(handle);
        return false;
    }
    bool read_ok = dfs_read(asset, 1, file_bytes, handle) == file_bytes;
    dfs_close(handle);
    if (!read_ok) {
        free(asset);
        return false;
    }

    uint32_t vocabulary = model_ui_read_be_u32(asset + 12);
    uint32_t records_bytes = model_ui_read_be_u32(asset + 16);
    uint32_t pool_bytes = model_ui_read_be_u32(asset + 20);
    uint32_t expected_records = MODEL_VOCAB * MODEL_UI_TOKENIZER_RECORD_BYTES;
    uint64_t expected_file_bytes = (uint64_t)MODEL_UI_TOKENIZER_HEADER_BYTES +
        records_bytes + pool_bytes;
    if (memcmp(asset, expected_magic, sizeof(expected_magic)) != 0 ||
        model_ui_read_be_u32(asset + 8) != 1u || vocabulary != MODEL_VOCAB ||
        records_bytes != expected_records ||
        expected_file_bytes != (uint64_t)file_bytes ||
        memcmp(asset + 24, runtime->tokenizer_hash, 32) != 0) {
        free(asset);
        return false;
    }
    uint32_t pool_offset = MODEL_UI_TOKENIZER_HEADER_BYTES + records_bytes;
    for (uint32_t id = 0; id < MODEL_VOCAB; ++id) {
        const uint8_t *record = asset + MODEL_UI_TOKENIZER_HEADER_BYTES +
            id * MODEL_UI_TOKENIZER_RECORD_BYTES;
        uint32_t offset = model_ui_read_be_u32(record);
        uint32_t length = model_ui_read_be_u16(record + 4);
        if ((uint64_t)offset + length > pool_bytes) {
            free(asset);
            return false;
        }
    }
    if (model_ui_tokenizer_asset)
        free(model_ui_tokenizer_asset);
    model_ui_tokenizer_asset = asset;
    model_ui_tokenizer_pool_offset = pool_offset;
    model_ui_tokenizer_pool_bytes = pool_bytes;
    model_ui_tokenizer_available = true;
    return true;
}

static void model_ui_append_character(char character)
{
    if (model_ui_output_text_bytes + 1u >= sizeof(model_ui_output_text)) {
        const uint32_t keep = sizeof(model_ui_output_text) / 2u;
        memmove(model_ui_output_text,
            model_ui_output_text + model_ui_output_text_bytes - keep, keep);
        model_ui_output_text_bytes = keep;
    }
    model_ui_output_text[model_ui_output_text_bytes++] = character;
    model_ui_output_text[model_ui_output_text_bytes] = '\0';
}

static void model_ui_append_token_text(uint16_t token_id)
{
    const uint8_t *record = model_ui_tokenizer_asset +
        MODEL_UI_TOKENIZER_HEADER_BYTES +
        (uint32_t)token_id * MODEL_UI_TOKENIZER_RECORD_BYTES;
    uint32_t offset = model_ui_read_be_u32(record);
    uint32_t length = model_ui_read_be_u16(record + 4);
    if ((uint64_t)offset + length > model_ui_tokenizer_pool_bytes)
        return;
    const uint8_t *piece = model_ui_tokenizer_asset +
        model_ui_tokenizer_pool_offset + offset;
    for (uint32_t i = 0; i < length; ++i) {
        uint8_t byte = piece[i];
        if (model_ui_utf8_continuations != 0u) {
            if ((byte & 0xc0u) == 0x80u) {
                --model_ui_utf8_continuations;
                continue;
            }
            model_ui_utf8_continuations = 0u;
        }
        if (byte == '\n') {
            model_ui_append_character('\n');
        } else if (byte == '\r') {
            continue;
        } else if (byte == '\t') {
            model_ui_append_character(' ');
        } else if (byte >= 0x20u && byte <= 0x7eu) {
            model_ui_append_character((char)byte);
        } else if (byte >= 0xc2u && byte <= 0xdfu) {
            model_ui_utf8_continuations = 1u;
            model_ui_append_character('?');
        } else if (byte >= 0xe0u && byte <= 0xefu) {
            model_ui_utf8_continuations = 2u;
            model_ui_append_character('?');
        } else if (byte >= 0xf0u && byte <= 0xf4u) {
            model_ui_utf8_continuations = 3u;
            model_ui_append_character('?');
        } else {
            model_ui_append_character('?');
        }
    }
}

static void model_ui_show_progress(const char *prompt_text,
    const char *phase, uint32_t phase_count, uint32_t phase_total)
{
    console_clear();
    printf("Tensor64 prompt demo\n\n");
    printf("Prompt:\n%s\n\n", prompt_text);
    if (strcmp(phase, "Generating") == 0) {
        printf("%s: %" PRIu32 "/%" PRIu32 " tokens\n", phase,
            phase_count, phase_total);
        if (model_ui_tokenizer_available) {
            printf("Generated text:\n");
            uint32_t first = model_ui_output_text_bytes > 500u ?
                model_ui_output_text_bytes - 500u : 0u;
            printf("%s\n", model_ui_output_text + first);
        } else {
            printf("Output token IDs (no matching tokenizer asset):\n");
            uint32_t first = model_ui_generated_count > 80u ?
                model_ui_generated_count - 80u : 0u;
            for (uint32_t i = first; i < model_ui_generated_count; ++i) {
                printf("%u ", (unsigned)model_ui_generated_ids[i]);
                if (((i - first + 1u) % 8u) == 0u)
                    printf("\n");
            }
        }
        printf("\n\nB: stop generation\n");
    } else {
        printf("%s: %" PRIu32 "/%" PRIu32 " prompt tokens\n",
            phase, phase_count, phase_total);
        printf("B: cancel\n");
    }
    console_render();
}

static bool model_ui_poll_cancel(void)
{
    joypad_poll();
    joypad_buttons_t pressed = joypad_get_buttons_pressed(JOYPAD_PORT_1);
    joypad_buttons_t current = joypad_get_buttons(JOYPAD_PORT_1);
    return pressed.b || current.b;
}

static void model_ui_wait_for_release(void)
{
    for (;;) {
        joypad_poll();
        if (joypad_get_buttons(JOYPAD_PORT_1).raw == 0u)
            return;
        wait_ms(16);
    }
}

#endif

#if T64_MODEL_LIFECYCLE
static const uint16_t lifecycle_alternate_prompt_ids[] = {
    36, 581, 261, 1076, 860, 282, 261, 1613, 305, 969, 72, 1248, 12
};
static const char *lifecycle_alternate_prompt_text =
    "During the early years of the twentieth century,";
static uint16_t lifecycle_reference_ids[MODEL_CONTEXT];
static float lifecycle_reference_logits[3][MODEL_VOCAB];
static bool lifecycle_reference_vectors_seen[3];
static uint32_t lifecycle_reference_id_count;
static bool lifecycle_replay_ids_match = true;
static bool lifecycle_replay_vectors_match = true;
#endif

static const uint32_t conv_slot[MODEL_LAYERS] = {0, 1, UINT32_MAX, 2, UINT32_MAX, 3};
static const uint32_t attention_slot[MODEL_LAYERS] = {
    UINT32_MAX, UINT32_MAX, 0, UINT32_MAX, 1, UINT32_MAX
};
static float rope_inverse_frequency[MODEL_HEAD_DIM / 2];
#if T64_MODEL_NUMERIC_TRACE
static uint16_t active_trace_token_id;
static uint32_t active_trace_position;
static uint32_t active_trace_layer;
static void emit_numeric_trace(uint32_t token_id, uint32_t position,
    uint32_t layer, const char *stage, const float *values, uint32_t count);
#endif

#if T64_MODEL_NUMERIC_TRACE || T64_MODEL_FFN_SUBSTEP_TRACE
static uint32_t numeric_trace_float_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}
#endif

static bool layer_is_convolution(const model_runtime_t *runtime, uint32_t layer)
{
    return runtime->variant == MODEL_VARIANT_SHORTCONV_PERIODIC_GQA &&
        conv_slot[layer] != UINT32_MAX;
}

static uint32_t layer_attention_slot(const model_runtime_t *runtime,
    uint32_t layer)
{
    return runtime->variant == MODEL_VARIANT_DENSE_GQA ? layer :
        attention_slot[layer];
}

static uint32_t runtime_attention_layers(const model_runtime_t *runtime)
{
    return runtime->variant == MODEL_VARIANT_DENSE_GQA ? MODEL_LAYERS :
        MODEL_ATTENTION_LAYERS;
}

static size_t runtime_conv_state_bytes(const model_runtime_t *runtime)
{
    return runtime->variant == MODEL_VARIANT_SHORTCONV_PERIODIC_GQA ?
        (size_t)4u * 2u * MODEL_DIM * sizeof(float) : 0u;
}

static float read_fp32(const uint8_t *bytes)
{
#if defined(T64_MODEL_NATIVE_HOST)
    uint32_t bits = ((uint32_t)bytes[0] << 24) |
        ((uint32_t)bytes[1] << 16) | ((uint32_t)bytes[2] << 8) | bytes[3];
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
#else
    float value;
    memcpy(&value, bytes, sizeof(value));
    return value;
#endif
}

static const model_tensor_view_t *find_tensor(const model_runtime_t *runtime,
    const char *name)
{
    size_t expected_bytes = strlen(name);
    for (uint32_t i = 0; i < runtime->tensor_count; ++i) {
        const model_tensor_view_t *view = &runtime->tensors[i];
        if (view->name_bytes == expected_bytes &&
            memcmp(view->name, name, expected_bytes) == 0)
            return view;
    }
    return NULL;
}

static int32_t round_ties_even_f32(float value)
{
    int32_t sign = value < 0.0f ? -1 : 1;
    float magnitude = fabsf(value);
    float lower_f = floorf(magnitude);
    int32_t lower = (int32_t)lower_f;
    float fraction = magnitude - lower_f;
    bool round_up = fraction > 0.5f ||
        (fraction == 0.5f && (lower & 1));
    return sign * (lower + (round_up ? 1 : 0));
}

static float quantize_activation(const float *input, int8_t *quantized,
    uint32_t columns)
{
    float maximum = 0.0f;
    for (uint32_t i = 0; i < columns; ++i) {
        float magnitude = fabsf(input[i]);
        if (magnitude > maximum)
            maximum = magnitude;
    }
    float scale = maximum > 0.0f ? maximum / (float)MODEL_QMAX : 1.0f;
    for (uint32_t i = 0; i < columns; ++i) {
        int32_t value = round_ties_even_f32(input[i] / scale);
        if (value > MODEL_QMAX)
            value = MODEL_QMAX;
        else if (value < -MODEL_QMAX)
            value = -MODEL_QMAX;
        quantized[i] = (int8_t)value;
    }
    return scale;
}

#if !T64_MODEL_RSP || !T64_MODEL_RSP_STAGED_NON_READOUT
static uint32_t linear_cpu_dot(const model_tensor_view_t *tensor,
    const int8_t *weights, const int8_t *activation, uint32_t rows,
    uint32_t columns, float activation_scale, float *output)
{
#if T64_MODEL_PROFILE
    uint32_t start = TICKS_READ();
#endif
    for (uint32_t row = 0; row < rows; ++row) {
        int32_t dot = 0;
        const int8_t *weight_row = weights + (size_t)row * columns;
        for (uint32_t column = 0; column < columns; ++column)
            dot += (int32_t)weight_row[column] * (int32_t)activation[column];
        float row_scale = read_fp32(tensor->scales + (size_t)row * sizeof(float));
        float scaled_dot = (float)dot * row_scale;
        float scaled_activation = scaled_dot * activation_scale;
        output[row] = scaled_activation;
    }
#if T64_MODEL_PROFILE
    return TICKS_READ() - start;
#else
    return 0;
#endif
}
#endif

#if T64_MODEL_FFN_SUBSTEP_TRACE
static void emit_ffn_substep(uint32_t position, uint32_t layer,
    uint32_t index, const char *stage, float value)
{
    debugf("T64MATH,position=%" PRIu32 ",layer=%" PRIu32
        ",index=%" PRIu32 ",stage=%s,bits=%08" PRIx32 "\n",
        position, layer, index, stage, numeric_trace_float_bits(value));
}
#endif

#if T64_MODEL_PROFILE
static uint32_t linear_role(const char *name)
{
    if (strcmp(name, "embedding.weight") == 0)
        return LINEAR_ROLE_READOUT;
    if (strstr(name, ".feed_forward.") != NULL)
        return LINEAR_ROLE_FFN;
    return LINEAR_ROLE_MIXER;
}
#endif

#if T64_MODEL_RSP
static bool prepare_rsp_blocks(const model_runtime_t *runtime)
{
    if (rsp_bound_runtime == runtime && rsp_bound_pack == runtime->pack
#if T64_MODEL_RSP_STAGED_NON_READOUT
        && rsp_k128_block && rsp_k256_block
#endif
#if T64_MODEL_RSP_DIRECT_READOUT
        && rsp_readout_i8_block
#endif
        )
        return true;
    model_decoder_release();
    const model_runtime_workspace_t *work = &runtime->workspace;
#if T64_MODEL_RSP_STAGED_NON_READOUT
    if (!work->weight_tile || !work->activation_i16 || !work->hidden_i16 ||
        !work->dot_i32)
        return false;
#endif
    uint32_t start = TICKS_READ();
#if T64_MODEL_RSP_STAGED_NON_READOUT
    rsp_k128_block = gemv_make_block(work->weight_tile, work->activation_i16,
        work->dot_i32, 128u, 8u);
    rsp_k256_block = gemv_make_block(work->weight_tile, work->hidden_i16,
        work->dot_i32, 256u, 4u);
    if (!rsp_k128_block || !rsp_k256_block) {
        model_decoder_release();
        return false;
    }
#endif
#if T64_MODEL_RSP_DIRECT_READOUT
    const model_tensor_view_t *readout = find_tensor(runtime, "embedding.weight");
    if (!readout || readout->rank != 2 ||
        readout->dimensions[0] != MODEL_VOCAB ||
        readout->dimensions[1] != MODEL_DIM ||
        readout->data_bytes != MODEL_VOCAB * MODEL_DIM ||
        !work->activation_i8 || !work->readout_dot_i32) {
        model_decoder_release();
        return false;
    }
    /* dfs_read fills the cached model pack; flush it once before RSP DMA. */
    data_cache_hit_writeback(readout->data, readout->data_bytes);
    rsp_readout_i8_block = gemv_make_i8_k128_block(
        (const int8_t *)readout->data, work->activation_i8,
        work->readout_dot_i32, MODEL_VOCAB);
    if (!rsp_readout_i8_block) {
        model_decoder_release();
        return false;
    }
#endif
    rsp_block_setup_ticks = TICKS_READ() - start;
    rsp_bound_runtime = runtime;
    rsp_bound_pack = runtime->pack;
#if T64_MODEL_RSP_DIRECT_READOUT
    debugf("T64BENCH,MODEL_RSP_BLOCK_SETUP,ticks=%" PRIu32
        ",blocks=%" PRIu32 ",staged_non_readout=%u,direct_readout_rows=%" PRIu32
        ",direct_readout_k=128,readout_dot_bytes=%" PRIu32 "\n",
        rsp_block_setup_ticks,
        (uint32_t)(T64_MODEL_RSP_STAGED_NON_READOUT ? 3u : 1u),
        (unsigned)T64_MODEL_RSP_STAGED_NON_READOUT, (uint32_t)MODEL_VOCAB,
        (uint32_t)(MODEL_VOCAB * sizeof(int32_t)));
#else
    debugf("T64BENCH,MODEL_RSP_BLOCK_SETUP,ticks=%" PRIu32
        ",blocks=2,weight_tile_bytes=2048,k128_tile_rows=8,k256_tile_rows=4\n",
        rsp_block_setup_ticks);
#endif
    return true;
}
#endif

#if T64_MODEL_RSP_DIRECT_READOUT && T64_MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS
static bool benchmark_rsp_i8_edge_fixtures(const model_runtime_t *runtime)
{
    const model_runtime_workspace_t *work = &runtime->workspace;
    const uint32_t rows = 16u;
    const uint32_t scenarios = 8u;
    const uint32_t output_offset = 8u;
    const int32_t guard_sentinel = INT32_C(0x5A5A5A5A);
    int8_t *test_weights = malloc_uncached((size_t)rows * MODEL_DIM);
    if (!test_weights || !work->activation_i8 || !work->dot_i32) {
        if (test_weights)
            free_uncached(test_weights);
        return false;
    }

    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t column = 0; column < MODEL_DIM; ++column) {
            uint32_t source_column = row >= 8u ?
                (column + 13u) % MODEL_DIM : column;
            int32_t value;
            switch (row % 8u) {
            case 0: value = 127; break;
            case 1: value = -128; break;
            case 2: value = (source_column & 1u) ? 127 : -128; break;
            case 3: value = source_column < MODEL_DIM / 2u ? 127 : -128; break;
            case 4: value = source_column == 0 ? -128 : 0; break;
            case 5: value = source_column == MODEL_DIM - 1u ? 127 : 0; break;
            case 6: value = 0; break;
            default: value = (int32_t)((source_column * 73u + 19u) & 0xFFu) - 128;
            }
            test_weights[(size_t)row * MODEL_DIM + column] = (int8_t)value;
        }
    }

    rspq_block_t *block = gemv_make_i8_k128_block(test_weights,
        work->activation_i8, work->dot_i32 + output_offset, rows);
    if (!block) {
        free_uncached(test_weights);
        return false;
    }

    uint32_t mismatches = 0;
    uint32_t guard_mismatches = 0;
    uint64_t max_abs_dot = 0;
    for (uint32_t scenario = 0; scenario < scenarios; ++scenario) {
        for (uint32_t column = 0; column < MODEL_DIM; ++column) {
            int32_t value;
            switch (scenario) {
            case 0: value = 127; break;
            case 1: value = -127; break;
            case 2: value = 0; break;
            case 3: value = (column & 1u) ? -127 : 127; break;
            case 4: value = -128; break;
            case 5: value = (int32_t)((column * 73u + 19u) & 0xFFu) - 128; break;
            case 6: value = column == 47u ? -128 : 0; break;
            default: value = column == 83u ? 127 : 0;
            }
            work->activation_i8[column] = (int8_t)value;
        }

        for (uint32_t index = 0; index < 3u * MODEL_DIM; ++index)
            work->dot_i32[index] = guard_sentinel;
        rspq_block_run(block);
        rspq_wait();
        for (uint32_t row = 0; row < rows; ++row) {
            int64_t expected = 0;
            for (uint32_t column = 0; column < MODEL_DIM; ++column) {
                expected += (int64_t)test_weights[(size_t)row * MODEL_DIM + column] *
                    (int64_t)work->activation_i8[column];
            }
            uint64_t magnitude = (uint64_t)(expected < 0 ? -expected : expected);
            if (magnitude > max_abs_dot)
                max_abs_dot = magnitude;
            if (expected != (int64_t)work->dot_i32[output_offset + row]) {
                if (mismatches < 4u) {
                    debugf("T64BENCH,MODEL_RSP_I8_EDGE_MISMATCH,scenario=%" PRIu32
                        ",row=%" PRIu32 ",expected=%" PRId64 ",actual=%" PRId32 "\n",
                        scenario, row, expected, work->dot_i32[output_offset + row]);
                }
                ++mismatches;
            }
        }
        for (uint32_t index = 0; index < 3u * MODEL_DIM; ++index) {
            bool is_output = index >= output_offset && index < output_offset + rows;
            if (!is_output && work->dot_i32[index] != guard_sentinel)
                ++guard_mismatches;
        }
    }

    rspq_block_free(block);
    free_uncached(test_weights);
    debugf("T64BENCH,MODEL_RSP_I8_EDGE_RESULT,scenarios=%" PRIu32
        ",rows=%" PRIu32 ",output_offset=%" PRIu32 ",mismatches=%" PRIu32
        ",guard_mismatches=%" PRIu32 ",max_abs_dot=%" PRIu64 ",result=%s\n",
        scenarios, rows, output_offset, mismatches, guard_mismatches, max_abs_dot,
        mismatches == 0 && guard_mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0 && guard_mismatches == 0;
}
#endif

static bool linear(const model_runtime_t *runtime, const char *name,
    const float *input, float *output)
{
#if T64_MODEL_PROFILE
    uint32_t total_start = TICKS_READ();
    uint32_t quantize_ticks = 0;
    uint32_t cpu_dot_epilogue_ticks = 0;
    uint32_t activation_widen_ticks = 0;
    uint32_t weight_stage_ticks = 0;
    uint32_t rsp_command_wait_ticks = 0;
    uint32_t fp32_epilogue_ticks = 0;
#endif
    const model_tensor_view_t *tensor = find_tensor(runtime, name);
    if (!tensor || tensor->dtype != TENSOR_DTYPE_INT8_ROW_SCALED ||
        tensor->rank != 2 || !tensor->scales)
        return false;
    uint32_t rows = tensor->dimensions[0];
    uint32_t columns = tensor->dimensions[1];
    if (columns > MODEL_FFN_DIM || rows > MODEL_VOCAB)
        return false;

    model_runtime_workspace_t *work = (model_runtime_workspace_t *)&runtime->workspace;
    int8_t *activation = columns <= MODEL_DIM ? work->activation_i8 : work->hidden_i8;
#if T64_MODEL_PROFILE
    uint32_t component_start = TICKS_READ();
#endif
    float activation_scale = quantize_activation(input, activation, columns);
#if T64_MODEL_NUMERIC_TRACE
    char trace_stage[96];
    float quantized_trace[MODEL_FFN_DIM];
    snprintf(trace_stage, sizeof(trace_stage), "linear_input.%s", name);
    emit_numeric_trace(active_trace_token_id, active_trace_position,
        active_trace_layer, trace_stage, input, columns);
    for (uint32_t i = 0; i < columns; ++i)
        quantized_trace[i] = (float)activation[i];
    snprintf(trace_stage, sizeof(trace_stage), "linear_quantized.%s", name);
    emit_numeric_trace(active_trace_token_id, active_trace_position,
        active_trace_layer, trace_stage, quantized_trace, columns);
    snprintf(trace_stage, sizeof(trace_stage), "linear_scale.%s", name);
    emit_numeric_trace(active_trace_token_id, active_trace_position,
        active_trace_layer, trace_stage, &activation_scale, 1u);
#endif
#if T64_MODEL_PROFILE
    quantize_ticks = TICKS_READ() - component_start;
#endif
    const int8_t *weights = (const int8_t *)tensor->data;

#if T64_MODEL_RSP
#if T64_MODEL_RSP_DIRECT_READOUT
    if (strcmp(name, "embedding.weight") == 0 && columns == MODEL_DIM) {
        if (rows != MODEL_VOCAB || !prepare_rsp_blocks(runtime) ||
            !rsp_readout_i8_block ||
            !work->readout_dot_i32)
            return false;
#if T64_MODEL_PROFILE
        component_start = TICKS_READ();
#endif
        rspq_block_run(rsp_readout_i8_block);
        rspq_wait();
#if T64_MODEL_PROFILE
        rsp_command_wait_ticks = TICKS_READ() - component_start;
        component_start = TICKS_READ();
#endif
        for (uint32_t row = 0; row < rows; ++row) {
            float row_scale = read_fp32(tensor->scales +
                (size_t)row * sizeof(float));
            float scaled_dot = (float)work->readout_dot_i32[row] * row_scale;
            float scaled_activation = scaled_dot * activation_scale;
            output[row] = scaled_activation;
        }
#if T64_MODEL_PROFILE
        fp32_epilogue_ticks = TICKS_READ() - component_start;
#endif
    } else
#endif
#if T64_MODEL_RSP_STAGED_NON_READOUT
    {
        if ((columns != MODEL_DIM && columns != MODEL_FFN_DIM) ||
            !prepare_rsp_blocks(runtime))
            return false;
        int16_t *activation_i16 = columns == MODEL_DIM ?
            work->activation_i16 : work->hidden_i16;
#if T64_MODEL_PROFILE
        component_start = TICKS_READ();
#endif
        for (uint32_t column = 0; column < columns; ++column)
            activation_i16[column] = (int16_t)activation[column];
#if T64_MODEL_PROFILE
        activation_widen_ticks = TICKS_READ() - component_start;
#endif

        uint32_t tile_rows = columns == MODEL_DIM ? 8u : 4u;
        if (rows % tile_rows != 0)
            return false;
        rspq_block_t *block = columns == MODEL_DIM ? rsp_k128_block : rsp_k256_block;
        for (uint32_t row_base = 0; row_base < rows; row_base += tile_rows) {
#if T64_MODEL_PROFILE
            component_start = TICKS_READ();
#endif
            for (uint32_t row = 0; row < tile_rows; ++row) {
                const int8_t *source = weights +
                    (size_t)(row_base + row) * columns;
                int16_t *destination = work->weight_tile + (size_t)row * columns;
                for (uint32_t column = 0; column < columns; ++column)
                    destination[column] = (int16_t)source[column];
            }
#if T64_MODEL_PROFILE
            weight_stage_ticks += TICKS_READ() - component_start;
            component_start = TICKS_READ();
#endif
            rspq_block_run(block);
            rspq_wait();
#if T64_MODEL_PROFILE
            rsp_command_wait_ticks += TICKS_READ() - component_start;
            component_start = TICKS_READ();
#endif
            for (uint32_t row = 0; row < tile_rows; ++row) {
                float row_scale = read_fp32(tensor->scales +
                    (size_t)(row_base + row) * sizeof(float));
                float scaled_dot = (float)work->dot_i32[row] * row_scale;
                float scaled_activation = scaled_dot * activation_scale;
                output[row_base + row] = scaled_activation;
            }
#if T64_MODEL_PROFILE
            fp32_epilogue_ticks += TICKS_READ() - component_start;
#endif
        }
    }
#else
    {
#if T64_MODEL_PROFILE
        cpu_dot_epilogue_ticks = linear_cpu_dot(tensor, weights, activation,
            rows, columns, activation_scale, output);
#else
        (void)linear_cpu_dot(tensor, weights, activation, rows, columns,
            activation_scale, output);
#endif
    }
#endif
#else
#if T64_MODEL_PROFILE
    cpu_dot_epilogue_ticks = linear_cpu_dot(tensor, weights, activation,
        rows, columns, activation_scale, output);
#else
    (void)linear_cpu_dot(tensor, weights, activation, rows, columns,
        activation_scale, output);
#endif
#endif

#if T64_MODEL_PROFILE
    linear_profile_t *profile = &linear_profiles[linear_profile_phase][linear_role(name)];
    ++profile->calls;
    profile->total_ticks += TICKS_READ() - total_start;
    profile->quantize_ticks += quantize_ticks;
    profile->cpu_dot_epilogue_ticks += cpu_dot_epilogue_ticks;
    profile->activation_widen_ticks += activation_widen_ticks;
    profile->weight_stage_ticks += weight_stage_ticks;
    profile->rsp_command_wait_ticks += rsp_command_wait_ticks;
    profile->fp32_epilogue_ticks += fp32_epilogue_ticks;
#endif
    return true;
}

#if T64_MODEL_PROFILE
static void reset_linear_profile(void)
{
    memset(linear_profiles, 0, sizeof(linear_profiles));
    linear_profile_phase = LINEAR_PHASE_PREFILL;
}

static void emit_linear_profile(const char *trial_label)
{
#if T64_MODEL_RSP
#if T64_MODEL_RSP_DIRECT_READOUT
#if T64_MODEL_RSP_STAGED_NON_READOUT
    const char *backend = "rsp_i16_staged_int8_plus_direct_i8_readout";
#else
    const char *backend = "cpu_int8_plus_direct_i8_readout";
#endif
#else
#if T64_MODEL_RSP_STAGED_NON_READOUT
    const char *backend = "rsp_i16_staged_int8";
#else
    const char *backend = "cpu_int8";
#endif
#endif
#else
    const char *backend = "cpu_int8";
#endif
    static const char *phase_names[LINEAR_PHASE_COUNT] = {"prefill", "decode"};
    static const char *role_names[LINEAR_ROLE_COUNT] = {"mixer", "ffn", "readout"};
    for (uint32_t phase = 0; phase < LINEAR_PHASE_COUNT; ++phase) {
        for (uint32_t role = 0; role < LINEAR_ROLE_COUNT; ++role) {
            const linear_profile_t *item = &linear_profiles[phase][role];
            debugf("T64BENCH,MODEL_LINEAR_PROFILE,trial=%s,backend=%s,phase=%s,role=%s"
                ",calls=%" PRIu64 ",total_ticks=%" PRIu64
                ",quantize_ticks=%" PRIu64 ",cpu_dot_epilogue_ticks=%" PRIu64
                ",activation_widen_ticks=%" PRIu64 ",weight_stage_ticks=%" PRIu64
                ",rsp_command_wait_ticks=%" PRIu64 ",fp32_epilogue_ticks=%" PRIu64 "\n",
                trial_label, backend, phase_names[phase], role_names[role],
                item->calls, item->total_ticks, item->quantize_ticks,
                item->cpu_dot_epilogue_ticks, item->activation_widen_ticks,
                item->weight_stage_ticks, item->rsp_command_wait_ticks,
                item->fp32_epilogue_ticks);
        }
    }
}
#endif

static bool embedding(const model_runtime_t *runtime, uint16_t token_id,
    float *output)
{
    const model_tensor_view_t *table = find_tensor(runtime, "embedding.weight");
    if (!table || table->dtype != TENSOR_DTYPE_INT8_ROW_SCALED ||
        token_id >= MODEL_VOCAB)
        return false;
    const int8_t *row = (const int8_t *)table->data + (size_t)token_id * MODEL_DIM;
    float scale = read_fp32(table->scales + token_id * sizeof(float));
    for (uint32_t i = 0; i < MODEL_DIM; ++i)
        output[i] = (float)row[i] * scale;
    return true;
}

static bool rms_norm(const model_runtime_t *runtime, const char *name,
    const float *input, float *output)
{
    const model_tensor_view_t *tensor = find_tensor(runtime, name);
    if (!tensor || tensor->dtype != TENSOR_DTYPE_FP32 || tensor->rank != 1 ||
        tensor->dimensions[0] != MODEL_DIM)
        return false;
    float sum_squares = 0.0f;
    for (uint32_t i = 0; i < MODEL_DIM; ++i)
        sum_squares += input[i] * input[i];
    float mean_square = sum_squares / (float)MODEL_DIM;
    float inverse_rms = 1.0f / sqrtf(mean_square + MODEL_EPSILON);
    for (uint32_t i = 0; i < MODEL_DIM; ++i) {
        float weight = read_fp32(tensor->data + i * sizeof(float));
        output[i] = (input[i] * inverse_rms) * weight;
    }
    return true;
}

#if T64_MODEL_NUMERIC_TRACE
static void emit_numeric_trace(uint32_t token_id, uint32_t position,
    uint32_t layer, const char *stage, const float *values, uint32_t count)
{
    enum { VALUES_PER_RECORD = 16, LINE_BYTES = 320 };
    if (position < T64_MODEL_NUMERIC_TRACE_POSITION_START ||
        position > T64_MODEL_NUMERIC_TRACE_POSITION_END)
        return;
    for (uint32_t base = 0; base < count; base += VALUES_PER_RECORD) {
        uint32_t chunk = count - base;
        if (chunk > VALUES_PER_RECORD)
            chunk = VALUES_PER_RECORD;
        char line[LINE_BYTES];
        int length = snprintf(line, sizeof(line),
            "T64TRACE,position=%" PRIu32 ",token_id=%" PRIu32
        ",layer=%" PRIu32 ",stage=%s,base=%" PRIu32
        ",count=%" PRIu32 ",total=%" PRIu32 ",bits=",
        position, token_id, layer, stage, base, chunk, count);
        if (length < 0 || (size_t)length >= sizeof(line))
            return;
        for (uint32_t offset = 0; offset < chunk; ++offset) {
            int appended = snprintf(line + length,
                sizeof(line) - (size_t)length,
                offset == 0u ? "%08" PRIx32 : ",%08" PRIx32,
                numeric_trace_float_bits(values[base + offset]));
            if (appended < 0 ||
                (size_t)appended >= sizeof(line) - (size_t)length)
                return;
            length += appended;
        }
        debugf("%s\n", line);
    }
}
#endif

static void rotate_rope(float *head, uint32_t position)
{
    for (uint32_t pair = 0; pair < MODEL_HEAD_DIM / 2; ++pair) {
        float angle = (float)position * rope_inverse_frequency[pair];
        float cosine = cosf(angle);
        float sine = sinf(angle);
        float even = head[2u * pair];
        float odd = head[2u * pair + 1u];
        head[2u * pair] = even * cosine - odd * sine;
        head[2u * pair + 1u] = even * sine + odd * cosine;
    }
}

static bool conv_mixer(const model_runtime_t *runtime, uint32_t layer,
    const float *input, float *output)
{
    char name[64];
    model_runtime_workspace_t *work = (model_runtime_workspace_t *)&runtime->workspace;
    snprintf(name, sizeof(name), "layers.%" PRIu32 ".mixer.in_proj.weight", layer);
    if (!linear(runtime, name, input, work->mixer_projection))
        return false;

    const float *b = work->mixer_projection;
    const float *c = work->mixer_projection + MODEL_DIM;
    const float *raw = work->mixer_projection + 2u * MODEL_DIM;
    const model_tensor_view_t *kernel = NULL;
    snprintf(name, sizeof(name), "layers.%" PRIu32 ".mixer.kernel", layer);
    kernel = find_tensor(runtime, name);
    if (!kernel || kernel->dtype != TENSOR_DTYPE_INT8_ROW_SCALED ||
        kernel->rank != 2 || kernel->dimensions[0] != MODEL_DIM ||
        kernel->dimensions[1] != 3)
        return false;

    uint32_t slot = conv_slot[layer];
    if (slot == UINT32_MAX || !work->conv_state)
        return false;
    float *history = work->conv_state +
        (size_t)slot * 2u * MODEL_DIM;
    int8_t *kernel_codes = (int8_t *)kernel->data;
    for (uint32_t channel = 0; channel < MODEL_DIM; ++channel) {
        float gated = b[channel] * raw[channel];
        work->attention_output[channel] = gated;
        float scale = read_fp32(kernel->scales + channel * sizeof(float));
        float w0 = (float)kernel_codes[channel * 3u + 0u] * scale;
        float w1 = (float)kernel_codes[channel * 3u + 1u] * scale;
        float w2 = (float)kernel_codes[channel * 3u + 2u] * scale;
        float mixed = history[channel] * w0;
        mixed += history[MODEL_DIM + channel] * w1;
        mixed += gated * w2;
        work->hidden_b[channel] = mixed;
    }
    /* Save b*raw only after every channel consumed the old two-vector history. */
    memmove(history, history + MODEL_DIM, MODEL_DIM * sizeof(float));
    memcpy(history + MODEL_DIM, work->attention_output, MODEL_DIM * sizeof(float));
    for (uint32_t channel = 0; channel < MODEL_DIM; ++channel)
        work->attention_output[channel] = c[channel] * work->hidden_b[channel];

    snprintf(name, sizeof(name), "layers.%" PRIu32 ".mixer.out_proj.weight", layer);
    return linear(runtime, name, work->attention_output, output);
}

static bool attention_mixer(const model_runtime_t *runtime, uint32_t layer,
    uint16_t token_id, uint32_t position, const float *input, float *output)
{
    char name[64];
    model_runtime_workspace_t *work = (model_runtime_workspace_t *)&runtime->workspace;
    float *q = work->mixer_projection;
    float *k = q + MODEL_DIM;
    float *v = k + MODEL_KV_HEADS * MODEL_HEAD_DIM;
    snprintf(name, sizeof(name), "layers.%" PRIu32 ".mixer.q_proj.weight", layer);
    if (!linear(runtime, name, input, q))
        return false;
    snprintf(name, sizeof(name), "layers.%" PRIu32 ".mixer.k_proj.weight", layer);
    if (!linear(runtime, name, input, k))
        return false;
    snprintf(name, sizeof(name), "layers.%" PRIu32 ".mixer.v_proj.weight", layer);
    if (!linear(runtime, name, input, v))
        return false;

    for (uint32_t head = 0; head < MODEL_HEADS; ++head)
        rotate_rope(q + head * MODEL_HEAD_DIM, position);
    for (uint32_t head = 0; head < MODEL_KV_HEADS; ++head)
        rotate_rope(k + head * MODEL_HEAD_DIM, position);

#if T64_MODEL_NUMERIC_TRACE
    emit_numeric_trace(token_id, position, layer, "attention.q_rotated",
        q, MODEL_DIM);
    emit_numeric_trace(token_id, position, layer, "attention.k_rotated",
        k, MODEL_KV_HEADS * MODEL_HEAD_DIM);
    emit_numeric_trace(token_id, position, layer, "attention.v", v,
        MODEL_KV_HEADS * MODEL_HEAD_DIM);
#endif

    model_runtime_workspace_t *mutable_work = (model_runtime_workspace_t *)&runtime->workspace;
    uint32_t slot = layer_attention_slot(runtime, layer);
    size_t kv_layer_stride = (size_t)MODEL_KV_HEADS * MODEL_CONTEXT * MODEL_HEAD_DIM;
    float *keys = mutable_work->kv_state + (size_t)(slot * 2u) * kv_layer_stride;
    float *values = keys + kv_layer_stride;
    for (uint32_t head = 0; head < MODEL_KV_HEADS; ++head) {
        memcpy(keys + ((size_t)head * MODEL_CONTEXT + position) * MODEL_HEAD_DIM,
            k + head * MODEL_HEAD_DIM, MODEL_HEAD_DIM * sizeof(float));
        memcpy(values + ((size_t)head * MODEL_CONTEXT + position) * MODEL_HEAD_DIM,
            v + head * MODEL_HEAD_DIM, MODEL_HEAD_DIM * sizeof(float));
    }

    uint32_t length = position + 1u;
    float inverse_sqrt_head = 1.0f / sqrtf((float)MODEL_HEAD_DIM);
    for (uint32_t query_head = 0; query_head < MODEL_HEADS; ++query_head) {
        uint32_t kv_head = query_head / (MODEL_HEADS / MODEL_KV_HEADS);
        float *scores = work->attention_scores + query_head * MODEL_CONTEXT;
        const float *query = q + query_head * MODEL_HEAD_DIM;
        const float *key_head = keys + (size_t)kv_head * MODEL_CONTEXT * MODEL_HEAD_DIM;
        float maximum = -INFINITY;
        for (uint32_t t = 0; t < length; ++t) {
            const float *key = key_head + (size_t)t * MODEL_HEAD_DIM;
            float dot = 0.0f;
            for (uint32_t j = 0; j < MODEL_HEAD_DIM; ++j)
                dot += query[j] * key[j];
            scores[t] = dot * inverse_sqrt_head;
            if (scores[t] > maximum)
                maximum = scores[t];
        }
#if T64_MODEL_NUMERIC_TRACE
        char trace_stage[40];
        snprintf(trace_stage, sizeof(trace_stage),
            "attention.scores.head%" PRIu32, query_head);
        emit_numeric_trace(token_id, position, layer, trace_stage, scores, length);
#endif
        float sum = 0.0f;
        for (uint32_t t = 0; t < length; ++t) {
            scores[t] = expf(scores[t] - maximum);
            sum += scores[t];
        }
        for (uint32_t t = 0; t < length; ++t)
            scores[t] /= sum;
#if T64_MODEL_NUMERIC_TRACE
        snprintf(trace_stage, sizeof(trace_stage),
            "attention.probs.head%" PRIu32, query_head);
        emit_numeric_trace(token_id, position, layer, trace_stage, scores, length);
#endif
        float *head_output = work->attention_output + query_head * MODEL_HEAD_DIM;
        for (uint32_t j = 0; j < MODEL_HEAD_DIM; ++j) {
            float accumulated = 0.0f;
            for (uint32_t t = 0; t < length; ++t) {
                const float *value = values +
                    ((size_t)kv_head * MODEL_CONTEXT + t) * MODEL_HEAD_DIM;
                accumulated += scores[t] * value[j];
            }
            head_output[j] = accumulated;
        }
    }

#if T64_MODEL_NUMERIC_TRACE
    emit_numeric_trace(token_id, position, layer, "attention.weighted_values",
        work->attention_output, MODEL_DIM);
#endif

    snprintf(name, sizeof(name), "layers.%" PRIu32 ".mixer.out_proj.weight", layer);
    return linear(runtime, name, work->attention_output, output);
}

static bool decoder_step(model_runtime_t *runtime, uint16_t token_id,
    uint32_t position, float *logits)
{
    model_runtime_workspace_t *work = &runtime->workspace;
#if T64_MODEL_NUMERIC_TRACE
    active_trace_token_id = token_id;
    active_trace_position = position;
    active_trace_layer = 0u;
#endif
    if (position >= MODEL_CONTEXT || !embedding(runtime, token_id, work->hidden_a))
        return false;

    for (uint32_t layer = 0; layer < MODEL_LAYERS; ++layer) {
#if T64_MODEL_NUMERIC_TRACE
        active_trace_layer = layer;
#endif
        char name[64];
        snprintf(name, sizeof(name), "layers.%" PRIu32 ".operator_norm.weight", layer);
        if (!rms_norm(runtime, name, work->hidden_a, work->hidden_b))
            return false;
#if T64_MODEL_NUMERIC_TRACE
        emit_numeric_trace(token_id, position, layer, "operator_input",
            work->hidden_b, MODEL_DIM);
#endif
        bool mixer_ok = layer_is_convolution(runtime, layer) ?
            conv_mixer(runtime, layer, work->hidden_b, work->hidden_b) :
            attention_mixer(runtime, layer, token_id, position,
                work->hidden_b, work->hidden_b);
        if (!mixer_ok)
            return false;
#if T64_MODEL_NUMERIC_TRACE
        emit_numeric_trace(token_id, position, layer, "mixer_output",
            work->hidden_b, MODEL_DIM);
#endif
        for (uint32_t i = 0; i < MODEL_DIM; ++i)
            work->hidden_a[i] += work->hidden_b[i];
#if T64_MODEL_NUMERIC_TRACE
        emit_numeric_trace(token_id, position, layer, "residual_after_mixer",
            work->hidden_a, MODEL_DIM);
#endif

        snprintf(name, sizeof(name), "layers.%" PRIu32 ".ffn_norm.weight", layer);
        if (!rms_norm(runtime, name, work->hidden_a, work->hidden_b))
            return false;
#if T64_MODEL_NUMERIC_TRACE
        emit_numeric_trace(token_id, position, layer, "ffn_input",
            work->hidden_b, MODEL_DIM);
#endif
        snprintf(name, sizeof(name), "layers.%" PRIu32 ".feed_forward.gate.weight", layer);
        if (!linear(runtime, name, work->hidden_b, work->ffn_gate))
            return false;
#if T64_MODEL_NUMERIC_TRACE
        emit_numeric_trace(token_id, position, layer, "ffn_gate",
            work->ffn_gate, MODEL_FFN_DIM);
#endif
        snprintf(name, sizeof(name), "layers.%" PRIu32 ".feed_forward.up.weight", layer);
        if (!linear(runtime, name, work->hidden_b, work->ffn_up))
            return false;
#if T64_MODEL_NUMERIC_TRACE
        emit_numeric_trace(token_id, position, layer, "ffn_up",
            work->ffn_up, MODEL_FFN_DIM);
#endif
        for (uint32_t i = 0; i < MODEL_FFN_DIM; ++i) {
            float exp_argument = -work->ffn_gate[i];
            float exp_result = expf(exp_argument);
            float denominator = 1.0f + exp_result;
            float sigmoid = 1.0f / denominator;
            float silu = work->ffn_gate[i] * sigmoid;
            float product = silu * work->ffn_up[i];
            work->ffn_product[i] = product;
#if T64_MODEL_FFN_SUBSTEP_TRACE
            if (position == 0u && layer == 0u && i == 28u) {
                emit_ffn_substep(position, layer, i, "gate", work->ffn_gate[i]);
                emit_ffn_substep(position, layer, i, "up", work->ffn_up[i]);
                emit_ffn_substep(position, layer, i, "exp_argument", exp_argument);
                emit_ffn_substep(position, layer, i, "exp_result", exp_result);
                emit_ffn_substep(position, layer, i, "denominator", denominator);
                emit_ffn_substep(position, layer, i, "sigmoid", sigmoid);
                emit_ffn_substep(position, layer, i, "silu", silu);
                emit_ffn_substep(position, layer, i, "product", product);
            }
#endif
        }
#if T64_MODEL_NUMERIC_TRACE
        emit_numeric_trace(token_id, position, layer, "ffn_product",
            work->ffn_product, MODEL_FFN_DIM);
#endif
        snprintf(name, sizeof(name), "layers.%" PRIu32 ".feed_forward.down.weight", layer);
        if (!linear(runtime, name, work->ffn_product, work->hidden_b))
            return false;
#if T64_MODEL_NUMERIC_TRACE
        emit_numeric_trace(token_id, position, layer, "ffn_down",
            work->hidden_b, MODEL_DIM);
#endif
        for (uint32_t i = 0; i < MODEL_DIM; ++i)
            work->hidden_a[i] += work->hidden_b[i];
#if T64_MODEL_NUMERIC_TRACE
        emit_numeric_trace(token_id, position, layer, "layer_output",
            work->hidden_a, MODEL_DIM);
#endif
    }

#if T64_MODEL_NUMERIC_TRACE
    active_trace_layer = MODEL_LAYERS;
#endif
    if (!rms_norm(runtime, "final_norm.weight", work->hidden_a, work->hidden_b) ||
        !linear(runtime, "embedding.weight", work->hidden_b, logits))
        return false;
#if T64_MODEL_NUMERIC_TRACE
    emit_numeric_trace(token_id, position, MODEL_LAYERS, "final_norm",
        work->hidden_b, MODEL_DIM);
#endif
    return true;
}

static void top_two(const float *logits, uint32_t *first_id, float *first_value,
    uint32_t *second_id, float *second_value)
{
    *first_id = 0;
    *second_id = 1;
    if (logits[*second_id] > logits[*first_id]) {
        uint32_t id = *first_id;
        *first_id = *second_id;
        *second_id = id;
    }
    for (uint32_t i = 2; i < MODEL_VOCAB; ++i) {
        if (logits[i] > logits[*first_id]) {
            *second_id = *first_id;
            *first_id = i;
        } else if (logits[i] > logits[*second_id]) {
            *second_id = i;
        }
    }
    *first_value = logits[*first_id];
    *second_value = logits[*second_id];
}

#if T64_MODEL_TOP_K > 0
typedef struct {
    float logit;
    uint16_t token_id;
} sampler_candidate_t;

static bool sampler_candidate_better(
    const sampler_candidate_t *left, const sampler_candidate_t *right)
{
    return left->logit > right->logit ||
        (left->logit == right->logit && left->token_id < right->token_id);
}

static uint32_t sampler_random_u32(void)
{
    uint32_t value = model_sampler_rng_state;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    model_sampler_rng_state = value;
    return value;
}

static uint32_t sample_top_k(const float *logits)
{
    sampler_candidate_t heap[T64_MODEL_TOP_K];
    uint32_t heap_count = 0;
    for (uint32_t token_id = 0; token_id < MODEL_VOCAB; ++token_id) {
        sampler_candidate_t candidate = {logits[token_id], (uint16_t)token_id};
        if (heap_count < T64_MODEL_TOP_K) {
            uint32_t slot = heap_count++;
            heap[slot] = candidate;
            while (slot > 0u) {
                uint32_t parent = (slot - 1u) / 2u;
                if (!sampler_candidate_better(&heap[parent], &heap[slot]))
                    break;
                sampler_candidate_t swap = heap[parent];
                heap[parent] = heap[slot];
                heap[slot] = swap;
                slot = parent;
            }
        } else if (sampler_candidate_better(&candidate, &heap[0])) {
            heap[0] = candidate;
            uint32_t slot = 0u;
            for (;;) {
                uint32_t left = slot * 2u + 1u;
                uint32_t right = left + 1u;
                uint32_t worst = slot;
                if (left < heap_count &&
                    sampler_candidate_better(&heap[worst], &heap[left]))
                    worst = left;
                if (right < heap_count &&
                    sampler_candidate_better(&heap[worst], &heap[right]))
                    worst = right;
                if (worst == slot)
                    break;
                sampler_candidate_t swap = heap[slot];
                heap[slot] = heap[worst];
                heap[worst] = swap;
                slot = worst;
            }
        }
    }

    float max_logit = heap[0].logit;
    for (uint32_t i = 1; i < heap_count; ++i) {
        if (heap[i].logit > max_logit)
            max_logit = heap[i].logit;
    }
    float temperature = (float)T64_MODEL_TEMPERATURE_MILLI / 1000.0f;
    float weights[T64_MODEL_TOP_K];
    float total_weight = 0.0f;
    for (uint32_t i = 0; i < heap_count; ++i) {
        weights[i] = expf((heap[i].logit - max_logit) / temperature);
        total_weight += weights[i];
    }
    if (!(total_weight > 0.0f) || !isfinite(total_weight))
        return heap[0].token_id;

    float uniform = (float)(sampler_random_u32() >> 8) *
        (1.0f / 16777216.0f);
    float threshold = uniform * total_weight;
    float cumulative = 0.0f;
    for (uint32_t i = 0; i < heap_count; ++i) {
        cumulative += weights[i];
        if (threshold < cumulative)
            return heap[i].token_id;
    }
    return heap[0].token_id;
}
#endif

static uint32_t select_next_token(const float *logits, uint32_t greedy_id)
{
#if T64_MODEL_TOP_K > 0
    (void)greedy_id;
    return sample_top_k(logits);
#else
    (void)logits;
    return greedy_id;
#endif
}

#if defined(T64_MODEL_NATIVE_HOST)
/* Replay a fixed, externally supplied token prefix through the production C
 * decoder. This intentionally reports predictions without feeding them back:
 * every build sees the same inputs at every position. */
bool t64_model_native_trace(model_runtime_t *runtime,
    const uint16_t *generated_ids, uint32_t generated_count,
    uint32_t trace_end)
{
    const uint32_t prompt_count =
        (uint32_t)(sizeof(device_prompt_ids) / sizeof(device_prompt_ids[0]));
    uint32_t position_count = trace_end + 1u;
    uint32_t needed_generated_ids = position_count >= prompt_count ?
        position_count - prompt_count + 1u : 0u;
    if (!runtime || !runtime->pack || !runtime->tensors ||
        !runtime->workspace.kv_state || !runtime->workspace.logits ||
        !generated_ids || position_count > MODEL_CONTEXT ||
        needed_generated_ids > generated_count)
        return false;

    for (uint32_t pair = 0; pair < MODEL_HEAD_DIM / 2; ++pair) {
        float exponent = ((float)(2u * pair) / (float)MODEL_HEAD_DIM) *
            logf(10000.0f);
        rope_inverse_frequency[pair] = expf(-exponent);
    }
    memset(runtime->workspace.kv_state, 0,
        runtime->workspace.state_bytes);
    if (runtime->workspace.conv_state)
        memset(runtime->workspace.conv_state, 0,
            runtime_conv_state_bytes(runtime));

    debugf("T64HOST,REPLAY_START,prompt_tokens=%" PRIu32
        ",generated_prefix_tokens=%" PRIu32 ",trace_end=%" PRIu32 "\n",
        prompt_count, generated_count, trace_end);
    for (uint32_t position = 0; position < position_count; ++position) {
        uint16_t input_id = position < prompt_count ?
            device_prompt_ids[position] : generated_ids[position - prompt_count];
        if (!decoder_step(runtime, input_id, position,
                runtime->workspace.logits)) {
            debugf("T64HOST,REPLAY_ERROR,position=%" PRIu32 "\n", position);
            return false;
        }
        if (position + 1u >= prompt_count) {
            uint32_t ordinal = position + 1u - prompt_count;
            uint32_t predicted_id, second_id;
            float predicted_value, second_value;
            top_two(runtime->workspace.logits, &predicted_id, &predicted_value,
                &second_id, &second_value);
            debugf("T64HOST,PREDICTION,ordinal=%" PRIu32
                ",position=%" PRIu32 ",input_id=%u,predicted_id=%" PRIu32
                ",expected_id=%u,top0=%.9g,top1_id=%" PRIu32
                ",top1=%.9g\n", ordinal, position, input_id, predicted_id,
                (unsigned)generated_ids[ordinal], (double)predicted_value,
                second_id, (double)second_value);
        }
    }
    debugf("T64HOST,REPLAY_DONE,positions=%" PRIu32 "\n", position_count);
    return true;
}
#endif

#if T64_CAPTURE_FULL_LOGITS || T64_MODEL_LIFECYCLE
static bool should_capture_full_logits(uint32_t ordinal)
{
#if T64_CAPTURE_FULL_LOGITS_EXTENDED
    return ordinal == 0u || ordinal == 49u || ordinal == 53u ||
        ordinal == 55u || ordinal == 59u || ordinal == 71u ||
        ordinal == 77u || ordinal == 80u || ordinal == 99u;
#else
    return ordinal == 0u || ordinal == 49u || ordinal == 99u;
#endif
}

static void emit_full_logits(uint32_t ordinal, uint32_t position,
    const float *logits)
{
    enum { VALUES_PER_RECORD = 16, LINE_BYTES = 512 };
    for (uint32_t base = 0; base < MODEL_VOCAB; base += VALUES_PER_RECORD) {
        char line[LINE_BYTES];
        int length = snprintf(line, sizeof(line),
            "T64BENCH,MODEL_DECODE_FULL,ordinal=%" PRIu32
            ",position=%" PRIu32 ",base=%" PRIu32 ",values=",
            ordinal, position, base);
        if (length < 0 || (size_t)length >= sizeof(line)) {
            debugf("T64BENCH,MODEL_DECODE_FULL_ERROR,format_header\n");
            return;
        }
        for (uint32_t offset = 0; offset < VALUES_PER_RECORD; ++offset) {
            uint32_t token_id = base + offset;
            int appended = snprintf(line + length, sizeof(line) - (size_t)length,
                offset == 0u ? "%.9g" : ",%.9g",
                (double)logits[token_id]);
            if (appended < 0 || (size_t)appended >= sizeof(line) - (size_t)length) {
                debugf("T64BENCH,MODEL_DECODE_FULL_ERROR,format_value,"
                    "ordinal=%" PRIu32 ",base=%" PRIu32 "\n", ordinal, base);
                return;
            }
            length += appended;
        }
        debugf("%s\n", line);
    }
}
#endif

#if T64_MODEL_LIFECYCLE
static int lifecycle_vector_slot(uint32_t ordinal)
{
    static const uint32_t ordinals[] = {0u, 49u, 99u};
    for (uint32_t slot = 0; slot < sizeof(ordinals) / sizeof(ordinals[0]); ++slot) {
        if (ordinals[slot] == ordinal)
            return (int)slot;
    }
    return -1;
}

static void observe_lifecycle_logits(uint32_t trial_index, uint32_t ordinal,
    const float *logits)
{
    int slot = lifecycle_vector_slot(ordinal);
    if (slot < 0)
        return;
    if (trial_index == 0u) {
        memcpy(lifecycle_reference_logits[slot], logits,
            MODEL_VOCAB * sizeof(float));
        lifecycle_reference_vectors_seen[slot] = true;
    } else if (trial_index == 2u) {
        if (!lifecycle_reference_vectors_seen[slot] ||
            memcmp(lifecycle_reference_logits[slot], logits,
                MODEL_VOCAB * sizeof(float)) != 0)
            lifecycle_replay_vectors_match = false;
    }
}
#endif

static bool decode_request_fits_context(uint32_t prompt_count,
    uint32_t output_count)
{
    return prompt_count > 0u && prompt_count <= MODEL_CONTEXT &&
        output_count > 0u && output_count <= MODEL_CONTEXT - prompt_count;
}

static bool run_decode_trial(model_runtime_t *runtime,
    const uint16_t *active_prompt_ids, uint32_t prompt_count,
    const char *active_prompt_text, uint32_t output_count,
    const char *trial_label, uint32_t trial_index)
{
#if !T64_MODEL_LIFECYCLE
    (void)trial_label;
    (void)trial_index;
#endif
    if (!runtime || !runtime->pack || !runtime->tensors ||
        !runtime->workspace.kv_state ||
        (runtime->variant == MODEL_VARIANT_SHORTCONV_PERIODIC_GQA &&
            !runtime->workspace.conv_state) ||
        !runtime->workspace.prompt_ids || !runtime->workspace.logits)
        return false;
    if (!decode_request_fits_context(prompt_count, output_count)) {
        debugf("T64BENCH,MODEL_DECODE_ERROR,context_overflow,prompt_tokens=%" PRIu32
            ",new_tokens=%" PRIu32 ",context=%" PRIu32 "\n",
            prompt_count, output_count, (uint32_t)MODEL_CONTEXT);
        return false;
    }
#if T64_MODEL_PROFILE
    reset_linear_profile();
#endif
    for (uint32_t pair = 0; pair < MODEL_HEAD_DIM / 2; ++pair) {
        float exponent = ((float)(2u * pair) / (float)MODEL_HEAD_DIM) * logf(10000.0f);
        rope_inverse_frequency[pair] = expf(-exponent);
    }
    memset(runtime->workspace.kv_state, 0,
        runtime_attention_layers(runtime) * 2u * MODEL_KV_HEADS * MODEL_CONTEXT *
        MODEL_HEAD_DIM * sizeof(float));
    size_t conv_state_bytes = runtime_conv_state_bytes(runtime);
    if (conv_state_bytes != 0u)
        memset(runtime->workspace.conv_state, 0, conv_state_bytes);
    memcpy(runtime->workspace.prompt_ids, active_prompt_ids,
        prompt_count * sizeof(uint16_t));
    struct mallinfo decode_heap_before = mallinfo();
    heap_stats_t system_heap_before = {0};
    heap_stats_t system_heap_after = {0};
    sys_get_heap_stats(&system_heap_before);
    size_t sampled_peak_uordblks = decode_heap_before.uordblks;
    uint32_t heap_sample_count = 0;
#if T64_MODEL_TOP_K > 0
    model_sampler_rng_state = (uint32_t)T64_MODEL_SAMPLER_SEED;
    if (model_sampler_rng_state == 0u)
        model_sampler_rng_state = 0x6D2B79F5u;
#endif

#if T64_MODEL_LIFECYCLE
    debugf("T64BENCH,MODEL_LIFECYCLE_TRIAL_START,trial=%s,prompt=%s,"
        "prompt_tokens=%" PRIu32 ",new_tokens=%" PRIu32 ",context=%" PRIu32 "\n",
        trial_label, active_prompt_text, prompt_count, output_count,
        (uint32_t)MODEL_CONTEXT);
#endif
#if T64_MODEL_RSP
#if T64_MODEL_RSP_DIRECT_READOUT
#if T64_MODEL_RSP_STAGED_NON_READOUT
    const char *decode_mode = "rsp_i16_staged_plus_direct_i8_readout_" MODEL_SAMPLER_MODE;
#else
    const char *decode_mode = "cpu_int8_plus_direct_i8_readout_" MODEL_SAMPLER_MODE;
#endif
#else
#if T64_MODEL_RSP_STAGED_NON_READOUT
    const char *decode_mode = "rsp_i16_tile_staged_int8_" MODEL_SAMPLER_MODE;
#else
    const char *decode_mode = "scalar_cpu_int8_" MODEL_SAMPLER_MODE;
#endif
#endif
#else
    const char *decode_mode = "scalar_cpu_int8_" MODEL_SAMPLER_MODE;
#endif
    const char *variant_name = runtime->variant == MODEL_VARIANT_DENSE_GQA ?
        "dense_gqa" : "shortconv_periodic_gqa";
    debugf("T64BENCH,MODEL_DECODE_START,variant=%s,prompt=%s,"
        "prompt_tokens=%" PRIu32 ",new_tokens=%" PRIu32
        ",context=%" PRIu32 ",mode=%s,sampler_top_k=%u"
        ",temperature_milli=%u,sampler_seed=%u\n",
        variant_name, active_prompt_text, prompt_count, output_count, (uint32_t)MODEL_CONTEXT,
        decode_mode, (unsigned)T64_MODEL_TOP_K,
        (unsigned)T64_MODEL_TEMPERATURE_MILLI,
        (unsigned)T64_MODEL_SAMPLER_SEED);
    float *logits = runtime->workspace.logits;
    uint32_t next_id = 0, second_id = 0;
    float next_value = 0.0f, second_value = 0.0f;
    uint32_t last_prefill_ticks = 0;
    uint32_t last_selection_ticks = 0;
#if T64_MODEL_INTERACTIVE_UI
    model_ui_generated_count = 0u;
    model_ui_output_text_bytes = 0u;
    model_ui_output_text[0] = '\0';
    model_ui_utf8_continuations = 0u;
#endif
    for (uint32_t i = 0; i < prompt_count; ++i) {
        uint32_t start = TICKS_READ();
        bool ok = decoder_step(runtime, active_prompt_ids[i], i, logits);
        uint32_t ticks = TICKS_READ() - start;
        struct mallinfo sampled_heap = mallinfo();
        if (sampled_heap.uordblks > sampled_peak_uordblks)
            sampled_peak_uordblks = sampled_heap.uordblks;
        ++heap_sample_count;
        if (!ok) {
            debugf("T64BENCH,MODEL_DECODE_ERROR,step_failed,position=%" PRIu32
                ",token=%" PRIu32 "\n", i, (uint32_t)active_prompt_ids[i]);
            return false;
        }
        uint32_t first_id, runner_up_id;
        float first_value, runner_up_value;
        uint32_t select_start = TICKS_READ();
        top_two(logits, &first_id, &first_value,
            &runner_up_id, &runner_up_value);
        last_selection_ticks = TICKS_READ() - select_start;
        next_id = first_id;
        if (i + 1u == prompt_count) {
            select_start = TICKS_READ();
            next_id = select_next_token(logits, first_id);
            last_selection_ticks += TICKS_READ() - select_start;
        }
        debugf("T64BENCH,MODEL_DECODE_STEP,position=%" PRIu32
            ",phase=prefill,input_id=%" PRIu32 ",next_id=%" PRIu32
            ",top0_id=%" PRIu32 ",top0_micro=%" PRId32 ",top1_id=%" PRIu32
            ",top1_micro=%" PRId32 ",ticks=%" PRIu32
            ",selection_ticks=%" PRIu32 "\n",
            i, (uint32_t)active_prompt_ids[i], next_id, first_id,
            (int32_t)lrintf(first_value * 1000000.0f), runner_up_id,
            (int32_t)lrintf(runner_up_value * 1000000.0f), ticks,
            last_selection_ticks);
        next_value = first_value;
        second_id = runner_up_id;
        second_value = runner_up_value;
        if (i + 1u == prompt_count)
            last_prefill_ticks = ticks;
#if T64_MODEL_INTERACTIVE_UI
        model_ui_show_progress(active_prompt_text, "Prefill", i + 1u,
            prompt_count);
        if (model_ui_poll_cancel()) {
            model_ui_cancelled = true;
            return false;
        }
#endif
    }
#if T64_MODEL_PROFILE
    linear_profile_phase = LINEAR_PHASE_DECODE;
#endif
#if T64_CAPTURE_FULL_LOGITS || T64_MODEL_LIFECYCLE
    if (should_capture_full_logits(0u))
        emit_full_logits(0u, prompt_count - 1u, logits);
#endif
#if T64_MODEL_LIFECYCLE
    observe_lifecycle_logits(trial_index, 0u, logits);
#endif
    uint16_t *sequence = runtime->workspace.prompt_ids;
    uint32_t sequence_length = prompt_count;
    uint32_t generated_hash = 2166136261u;
    for (uint32_t ordinal = 0; ordinal < output_count; ++ordinal) {
        if (ordinal > 0) {
            uint32_t input_id = sequence[sequence_length - 1u];
            uint32_t position = sequence_length - 1u;
            uint32_t start = TICKS_READ();
            bool ok = decoder_step(runtime, (uint16_t)input_id, position, logits);
            uint32_t ticks = TICKS_READ() - start;
            struct mallinfo sampled_heap = mallinfo();
            if (sampled_heap.uordblks > sampled_peak_uordblks)
                sampled_peak_uordblks = sampled_heap.uordblks;
            ++heap_sample_count;
            if (!ok) {
                debugf("T64BENCH,MODEL_DECODE_ERROR,step_failed,position=%" PRIu32
                    ",token=%" PRIu32 "\n", position, input_id);
                return false;
            }
#if T64_CAPTURE_FULL_LOGITS || T64_MODEL_LIFECYCLE
            if (should_capture_full_logits(ordinal))
                emit_full_logits(ordinal, position, logits);
#endif
#if T64_MODEL_LIFECYCLE
            observe_lifecycle_logits(trial_index, ordinal, logits);
#endif
            uint32_t first_id, runner_up_id;
            float first_value, runner_up_value;
            uint32_t select_start = TICKS_READ();
            top_two(logits, &first_id, &first_value,
                &runner_up_id, &runner_up_value);
            next_id = select_next_token(logits, first_id);
            last_selection_ticks = TICKS_READ() - select_start;
            next_value = first_value;
            second_id = runner_up_id;
            second_value = runner_up_value;
            debugf("T64BENCH,MODEL_DECODE_STEP,position=%" PRIu32
                ",phase=decode,input_id=%" PRIu32 ",next_id=%" PRIu32
                ",top0_id=%" PRIu32 ",top0_micro=%" PRId32 ",top1_id=%" PRIu32
                ",top1_micro=%" PRId32 ",ticks=%" PRIu32
                ",selection_ticks=%" PRIu32 "\n",
                position, input_id, next_id, first_id,
                (int32_t)lrintf(first_value * 1000000.0f), runner_up_id,
                (int32_t)lrintf(runner_up_value * 1000000.0f), ticks,
                last_selection_ticks);
            last_prefill_ticks = ticks;
        }
        sequence[sequence_length++] = (uint16_t)next_id;
#if T64_MODEL_INTERACTIVE_UI
        if (ordinal < sizeof(model_ui_generated_ids) /
                sizeof(model_ui_generated_ids[0])) {
            model_ui_generated_ids[ordinal] = (uint16_t)next_id;
            model_ui_generated_count = ordinal + 1u;
        }
        if (model_ui_tokenizer_available)
            model_ui_append_token_text((uint16_t)next_id);
        model_ui_show_progress(active_prompt_text, "Generating",
            ordinal + 1u, output_count);
        if (model_ui_poll_cancel()) {
            model_ui_cancelled = true;
            return false;
        }
#endif
#if T64_MODEL_LIFECYCLE
        if (trial_index == 0u && ordinal < MODEL_CONTEXT)
            lifecycle_reference_ids[ordinal] = (uint16_t)next_id;
        else if (trial_index == 2u &&
            (ordinal >= lifecycle_reference_id_count ||
             lifecycle_reference_ids[ordinal] != (uint16_t)next_id))
            lifecycle_replay_ids_match = false;
#endif
        generated_hash = (generated_hash ^ (uint8_t)next_id) * 16777619u;
        generated_hash = (generated_hash ^ (uint8_t)(next_id >> 8)) * 16777619u;
        debugf("T64BENCH,MODEL_DECODE_TOKEN,ordinal=%" PRIu32
            ",position=%" PRIu32 ",token_id=%" PRIu32 ",ticks=%" PRIu32
            ",selection_ticks=%" PRIu32 "\n",
            ordinal, prompt_count + ordinal, next_id, last_prefill_ticks,
            last_selection_ticks);
    }
#if T64_MODEL_LIFECYCLE
    if (trial_index == 0u)
        lifecycle_reference_id_count = output_count;
#endif
    debugf("T64BENCH,MODEL_DECODE_OUTPUT,generated_tokens=%" PRIu32
        ",first_id=%" PRIu32 ",last_id=%" PRIu32
        ",id_fnv1a=%08" PRIx32 ",top0_micro=%" PRId32
        ",top1_id=%" PRIu32 ",top1_micro=%" PRId32 "\n",
        output_count, (uint32_t)sequence[prompt_count],
        (uint32_t)sequence[prompt_count + output_count - 1u], generated_hash,
        (int32_t)lrintf(next_value * 1000000.0f), second_id,
        (int32_t)lrintf(second_value * 1000000.0f));
    struct mallinfo decode_heap_after = mallinfo();
    sys_get_heap_stats(&system_heap_after);
    uint32_t system_heap_free = system_heap_after.total >= system_heap_after.used ?
        (uint32_t)(system_heap_after.total - system_heap_after.used) : 0;
    debugf("T64BENCH,MODEL_DECODE_HEAP,before_uordblks=%" PRIu32
        ",after_uordblks=%" PRIu32 ",sampled_peak_uordblks=%" PRIu32
        ",sample_points=%" PRIu32 ",system_before_total=%" PRIu32
        ",system_before_used=%" PRIu32 ",system_after_total=%" PRIu32
        ",system_after_used=%" PRIu32 ",system_free=%" PRIu32 "\n",
        (uint32_t)decode_heap_before.uordblks,
        (uint32_t)decode_heap_after.uordblks,
        (uint32_t)sampled_peak_uordblks, heap_sample_count,
        (uint32_t)system_heap_before.total, (uint32_t)system_heap_before.used,
        (uint32_t)system_heap_after.total, (uint32_t)system_heap_after.used,
        system_heap_free);
    debugf("T64BENCH,MODEL_DECODE_DONE,prompt=%s,generated_tokens=%" PRIu32 "\n",
        active_prompt_text, output_count);
#if T64_MODEL_PROFILE
    emit_linear_profile(trial_label);
#endif
#if T64_MODEL_LIFECYCLE
    debugf("T64BENCH,MODEL_LIFECYCLE_TRIAL_DONE,trial=%s,generated_tokens=%" PRIu32
        ",id_fnv1a=%08" PRIx32 ",replay_ids_exact=%u,replay_selected_vectors_exact=%u\n",
        trial_label, output_count, generated_hash,
        (unsigned)(trial_index != 2u || lifecycle_replay_ids_match),
        (unsigned)(trial_index != 2u || lifecycle_replay_vectors_match));
#endif
    return true;
}

#if T64_MODEL_LIFECYCLE
static bool context_arrays_unchanged(const model_runtime_t *runtime,
    const uint8_t *snapshot, size_t kv_bytes, size_t conv_bytes,
    size_t prompt_bytes, size_t logits_bytes)
{
    size_t offset = 0;
    bool unchanged = memcmp(runtime->workspace.kv_state, snapshot + offset,
        kv_bytes) == 0;
    offset += kv_bytes;
    if (conv_bytes != 0u) {
        unchanged = unchanged && memcmp(runtime->workspace.conv_state,
            snapshot + offset, conv_bytes) == 0;
    }
    offset += conv_bytes;
    unchanged = unchanged && memcmp(runtime->workspace.prompt_ids,
        snapshot + offset, prompt_bytes) == 0;
    offset += prompt_bytes;
    unchanged = unchanged && memcmp(runtime->workspace.logits,
        snapshot + offset, logits_bytes) == 0;
    return unchanged;
}

static bool benchmark_context_boundary(model_runtime_t *runtime,
    const uint16_t *active_prompt_ids, uint32_t prompt_count,
    const char *active_prompt_text)
{
    size_t kv_bytes = (size_t)runtime_attention_layers(runtime) * 2u * MODEL_KV_HEADS *
        MODEL_CONTEXT * MODEL_HEAD_DIM * sizeof(float);
    size_t conv_bytes = runtime_conv_state_bytes(runtime);
    size_t prompt_bytes = MODEL_CONTEXT * sizeof(uint16_t);
    size_t logits_bytes = MODEL_VOCAB * sizeof(float);
    size_t snapshot_bytes = kv_bytes + conv_bytes + prompt_bytes + logits_bytes;
    uint8_t *snapshot = malloc(snapshot_bytes);
    if (!snapshot) {
        debugf("T64BENCH,MODEL_CONTEXT_CHECK_ERROR,snapshot_allocation_failed\n");
        return false;
    }

    memset(runtime->workspace.kv_state, 0, kv_bytes);
    if (conv_bytes != 0u)
        memset(runtime->workspace.conv_state, 0, conv_bytes);
    bool last_position_accepted = decoder_step(runtime, active_prompt_ids[0],
        MODEL_CONTEXT - 1u, runtime->workspace.logits);
    bool last_position_finite = last_position_accepted;
    for (uint32_t i = 0; i < MODEL_VOCAB && last_position_finite; ++i)
        last_position_finite = isfinite(runtime->workspace.logits[i]);

    size_t offset = 0;
    memcpy(snapshot + offset, runtime->workspace.kv_state, kv_bytes);
    offset += kv_bytes;
    if (conv_bytes != 0u)
        memcpy(snapshot + offset, runtime->workspace.conv_state, conv_bytes);
    offset += conv_bytes;
    memcpy(snapshot + offset, runtime->workspace.prompt_ids, prompt_bytes);
    offset += prompt_bytes;
    memcpy(snapshot + offset, runtime->workspace.logits, logits_bytes);

    uint32_t over_limit_outputs = MODEL_CONTEXT - prompt_count + 1u;
    bool over_limit_rejected = !run_decode_trial(runtime, active_prompt_ids,
        prompt_count, active_prompt_text, over_limit_outputs, "overflow_probe", 0u);
    bool request_unchanged = context_arrays_unchanged(runtime, snapshot,
        kv_bytes, conv_bytes, prompt_bytes, logits_bytes);

    bool position_128_rejected = !decoder_step(runtime, active_prompt_ids[0],
        MODEL_CONTEXT, runtime->workspace.logits);
    bool step_unchanged = context_arrays_unchanged(runtime, snapshot,
        kv_bytes, conv_bytes, prompt_bytes, logits_bytes);
    debugf("T64BENCH,MODEL_CONTEXT_CHECK,last_position=%" PRIu32
        ",last_position_accepted=%u,last_position_finite=%u"
        ",over_limit_rejected=%u,request_buffers_unchanged=%u"
        ",position_128_rejected=%u,step_buffers_unchanged=%u\n",
        (uint32_t)(MODEL_CONTEXT - 1u), (unsigned)last_position_accepted,
        (unsigned)last_position_finite, (unsigned)over_limit_rejected,
        (unsigned)request_unchanged, (unsigned)position_128_rejected,
        (unsigned)step_unchanged);
    free(snapshot);
    return last_position_accepted && last_position_finite && over_limit_rejected &&
        request_unchanged && position_128_rejected && step_unchanged;
}
#endif

void benchmark_model_decode(model_runtime_t *runtime)
{
    if (!runtime || !runtime->pack || !runtime->tensors)
        return;
#if T64_MODEL_RSP
    if (!prepare_rsp_blocks(runtime)) {
        debugf("T64BENCH,MODEL_RSP_ERROR,block_setup_failed\n");
        return;
    }
#if T64_MODEL_RSP_DIRECT_READOUT_DIAGNOSTICS
    if (!benchmark_rsp_i8_edge_fixtures(runtime)) {
        debugf("T64BENCH,MODEL_RSP_ERROR,i8_edge_fixture_failed\n");
        return;
    }
#endif
#endif
#if T64_MODEL_LIFECYCLE
    static uint32_t trial_index = 0;
    static bool lifecycle_failed = false;
    static const char *trial_labels[] = {"A1", "B", "A2"};
    if (lifecycle_failed || trial_index >= 3u)
        return;
    uint32_t this_trial = trial_index++;
    const uint16_t *active_prompt_ids = device_prompt_ids;
    uint32_t prompt_count = sizeof(device_prompt_ids) / sizeof(device_prompt_ids[0]);
    const char *active_prompt_text = prompt_text;
    if (this_trial == 1u) {
        active_prompt_ids = lifecycle_alternate_prompt_ids;
        prompt_count = sizeof(lifecycle_alternate_prompt_ids) /
            sizeof(lifecycle_alternate_prompt_ids[0]);
        active_prompt_text = lifecycle_alternate_prompt_text;
    }
    uint32_t output_count = MODEL_CONTEXT - prompt_count;
    if (!run_decode_trial(runtime, active_prompt_ids, prompt_count,
            active_prompt_text, output_count, trial_labels[this_trial], this_trial)) {
        lifecycle_failed = true;
        return;
    }
    if (this_trial == 2u) {
        bool context_ok = benchmark_context_boundary(runtime, active_prompt_ids,
            prompt_count, active_prompt_text);
        debugf("T64BENCH,MODEL_LIFECYCLE_RESULT,replay_ids_exact=%u"
            ",replay_selected_vectors_exact=%u,context_checks_pass=%u\n",
            (unsigned)lifecycle_replay_ids_match,
            (unsigned)lifecycle_replay_vectors_match, (unsigned)context_ok);
        lifecycle_failed = !lifecycle_replay_ids_match ||
            !lifecycle_replay_vectors_match || !context_ok;
    }
#else
    uint32_t prompt_count = sizeof(device_prompt_ids) / sizeof(device_prompt_ids[0]);
    (void)run_decode_trial(runtime, device_prompt_ids, prompt_count, prompt_text,
        MODEL_DECODE_TOKENS, "single", 0u);
#endif
}

#if T64_MODEL_INTERACTIVE_UI
static void model_ui_draw_menu(uint32_t selected)
{
    console_clear();
    printf("Tensor64 prompt demo\n\n");
    printf("Choose a prompt with D-pad; A runs it.\n\n");
    for (uint32_t i = 0; i < sizeof(model_prompt_fixtures) /
            sizeof(model_prompt_fixtures[0]); ++i) {
        printf("%s %2u words  %s\n", i == selected ? ">" : " ",
            (unsigned)model_prompt_fixtures[i].word_count,
            i == 0u ? "In 1945 Japan" :
                (i == 1u ? "During the early years..." :
                    "The main reason for the change..."));
    }
    printf("\nSelected prompt:\n%s\n\n",
        model_prompt_fixtures[selected].text);
    printf("Output: %s\n",
        model_ui_tokenizer_available ? "decoded text" : "token IDs");
#if T64_MODEL_TOP_K > 0
    printf("Decode: top-k %u, temperature %u.%03u\n",
        (unsigned)T64_MODEL_TOP_K,
        (unsigned)(T64_MODEL_TEMPERATURE_MILLI / 1000u),
        (unsigned)(T64_MODEL_TEMPERATURE_MILLI % 1000u));
#else
    printf("Decode: greedy\n");
#endif
    printf("A: generate up to 100 tokens\n");
    console_render();
}

static bool model_ui_wait_for_result_action(
    const model_prompt_fixture_t *prompt, bool completed)
{
    model_ui_wait_for_release();
    console_clear();
    printf("Tensor64 prompt demo\n\n");
    printf("Prompt (%" PRIu32 " words):\n%s\n\n", prompt->word_count,
        prompt->text);
    printf("%s after %" PRIu32 " generated tokens.\n\n",
        completed ? "Generation complete" :
            (model_ui_cancelled ? "Generation stopped" : "Decode failed"),
        model_ui_generated_count);
    if (model_ui_tokenizer_available && model_ui_output_text_bytes != 0u) {
        uint32_t first = model_ui_output_text_bytes > 500u ?
            model_ui_output_text_bytes - 500u : 0u;
        printf("Generated text:\n%s\n\n", model_ui_output_text + first);
    }
    printf("A: run again\nB: choose another prompt\n");
    console_render();
    for (;;) {
        joypad_poll();
        joypad_buttons_t pressed = joypad_get_buttons_pressed(JOYPAD_PORT_1);
        if (pressed.a || pressed.b) {
            model_ui_wait_for_release();
            return pressed.a;
        }
        wait_ms(16);
    }
}

void benchmark_model_interactive(model_runtime_t *runtime)
{
    if (!runtime || !runtime->pack || !runtime->tensors) {
        console_clear();
        printf("Tensor64 model is unavailable.\n");
        console_render();
        for (;;) wait_ms(1000);
    }
#if T64_MODEL_RSP
    if (!prepare_rsp_blocks(runtime)) {
        console_clear();
        printf("RSP setup failed. Check the debug log.\n");
        console_render();
        for (;;) wait_ms(1000);
    }
#endif
    model_ui_tokenizer_available = model_ui_load_tokenizer(runtime);
    debugf("T64BENCH,MODEL_UI_TOKENIZER,available=%u\n",
        (unsigned)model_ui_tokenizer_available);
    joypad_init();
#if T64_MODEL_UI_AUTORUN
    const model_prompt_fixture_t *autorun_prompt = &model_prompt_fixtures[0];
    model_ui_show_progress(autorun_prompt->text, "Prefill", 0u,
        autorun_prompt->token_count);
    bool autorun_ok = run_decode_trial(runtime, autorun_prompt->ids,
        autorun_prompt->token_count, autorun_prompt->text, 100u,
        "ui_autorun", 0u);
    (void)model_ui_wait_for_result_action(autorun_prompt, autorun_ok);
#endif
    uint32_t selected = 0u;
    model_ui_draw_menu(selected);
    for (;;) {
        joypad_poll();
        joypad_buttons_t pressed = joypad_get_buttons_pressed(JOYPAD_PORT_1);
        uint32_t next_selected = selected;
        if (pressed.d_up)
            next_selected = selected == 0u ?
                (uint32_t)(sizeof(model_prompt_fixtures) /
                    sizeof(model_prompt_fixtures[0]) - 1u) : selected - 1u;
        else if (pressed.d_down)
            next_selected = (selected + 1u) % (uint32_t)(
                sizeof(model_prompt_fixtures) / sizeof(model_prompt_fixtures[0]));
        if (next_selected != selected) {
            selected = next_selected;
            model_ui_draw_menu(selected);
        }
        if (pressed.a) {
            model_ui_wait_for_release();
            const model_prompt_fixture_t *prompt = &model_prompt_fixtures[selected];
            bool run_again;
            do {
                model_ui_generated_count = 0u;
                model_ui_cancelled = false;
                model_ui_show_progress(prompt->text, "Prefill", 0u,
                    prompt->token_count);
                bool ok = run_decode_trial(runtime, prompt->ids,
                    prompt->token_count, prompt->text, 100u, "ui", 0u);
                run_again = model_ui_wait_for_result_action(prompt, ok);
            } while (run_again);
            model_ui_draw_menu(selected);
        }
        wait_ms(16);
    }
}
#endif

void model_decoder_release(void)
{
#if T64_MODEL_INTERACTIVE_UI
    if (model_ui_tokenizer_asset)
        free(model_ui_tokenizer_asset);
    model_ui_tokenizer_asset = NULL;
    model_ui_tokenizer_available = false;
#endif
#if T64_MODEL_RSP
    if (rsp_k128_block)
        rspq_block_free(rsp_k128_block);
    if (rsp_k256_block)
        rspq_block_free(rsp_k256_block);
#if T64_MODEL_RSP_DIRECT_READOUT
    if (rsp_readout_i8_block)
        rspq_block_free(rsp_readout_i8_block);
    rsp_readout_i8_block = NULL;
#endif
    rsp_k128_block = NULL;
    rsp_k256_block = NULL;
    rsp_bound_runtime = NULL;
    rsp_bound_pack = NULL;
    rsp_block_setup_ticks = 0;
#endif
}
