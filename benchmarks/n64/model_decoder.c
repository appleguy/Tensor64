#include <libdragon.h>

#include <inttypes.h>
#include <malloc.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#include "model_decoder.h"

#define MODEL_TENSOR_COUNT 52u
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
#define MODEL_DECODE_TOKENS 100u

#ifndef T64_MODEL_PROMPT_FIXTURE
#define T64_MODEL_PROMPT_FIXTURE 3
#endif

#ifndef T64_CAPTURE_FULL_LOGITS
#define T64_CAPTURE_FULL_LOGITS 0
#endif

enum {
    TENSOR_DTYPE_INT8_ROW_SCALED = 1,
    TENSOR_DTYPE_FP32 = 3,
};

/* IDs are exported by the same frozen tokenizer used by the host reference. */
#if T64_MODEL_PROMPT_FIXTURE == 3
static const uint16_t device_prompt_ids[] = {41, 78, 4362, 1405};
static const char *prompt_text = "In 1945 Japan";
#elif T64_MODEL_PROMPT_FIXTURE == 8
static const uint16_t device_prompt_ids[] = {
    36, 581, 261, 1076, 860, 282, 261, 1613, 305, 969, 72, 1248, 12
};
static const char *prompt_text = "During the early years of the twentieth century,";
#elif T64_MODEL_PROMPT_FIXTURE == 16
static const uint16_t device_prompt_ids[] = {
    52, 258, 965, 3748, 337, 261, 2688, 320, 261, 4970, 2095, 282,
    4712, 286, 4643, 1998, 261, 2441
};
static const char *prompt_text =
    "The main reason for the change was the growing cost of maintaining equipment across the region";
#else
#error "MODEL_PROMPT_FIXTURE must be 3, 8, or 16"
#endif

static const uint32_t conv_slot[MODEL_LAYERS] = {0, 1, UINT32_MAX, 2, UINT32_MAX, 3};
static const uint32_t attention_slot[MODEL_LAYERS] = {
    UINT32_MAX, UINT32_MAX, 0, UINT32_MAX, 1, UINT32_MAX
};
static float rope_inverse_frequency[MODEL_HEAD_DIM / 2];

static float read_fp32(const uint8_t *bytes)
{
    float value;
    memcpy(&value, bytes, sizeof(value));
    return value;
}

static const model_tensor_view_t *find_tensor(const model_runtime_t *runtime,
    const char *name)
{
    size_t expected_bytes = strlen(name);
    for (uint32_t i = 0; i < MODEL_TENSOR_COUNT; ++i) {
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

static bool linear(const model_runtime_t *runtime, const char *name,
    const float *input, float *output)
{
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
    float activation_scale = quantize_activation(input, activation, columns);
    const int8_t *weights = (const int8_t *)tensor->data;
    for (uint32_t row = 0; row < rows; ++row) {
        int32_t dot = 0;
        const int8_t *weight_row = weights + (size_t)row * columns;
        for (uint32_t column = 0; column < columns; ++column)
            dot += (int32_t)weight_row[column] * (int32_t)activation[column];
        float row_scale = read_fp32(tensor->scales + row * sizeof(float));
        float scaled_dot = (float)dot * row_scale;
        float scaled_activation = scaled_dot * activation_scale;
        output[row] = scaled_activation;
    }
    return true;
}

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
    uint32_t position, const float *input, float *output)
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

    model_runtime_workspace_t *mutable_work = (model_runtime_workspace_t *)&runtime->workspace;
    uint32_t slot = attention_slot[layer];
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
        float sum = 0.0f;
        for (uint32_t t = 0; t < length; ++t) {
            scores[t] = expf(scores[t] - maximum);
            sum += scores[t];
        }
        for (uint32_t t = 0; t < length; ++t)
            scores[t] /= sum;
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

    snprintf(name, sizeof(name), "layers.%" PRIu32 ".mixer.out_proj.weight", layer);
    return linear(runtime, name, work->attention_output, output);
}

static bool decoder_step(model_runtime_t *runtime, uint16_t token_id,
    uint32_t position, float *logits)
{
    model_runtime_workspace_t *work = &runtime->workspace;
    if (position >= MODEL_CONTEXT || !embedding(runtime, token_id, work->hidden_a))
        return false;

    for (uint32_t layer = 0; layer < MODEL_LAYERS; ++layer) {
        char name[64];
        snprintf(name, sizeof(name), "layers.%" PRIu32 ".operator_norm.weight", layer);
        if (!rms_norm(runtime, name, work->hidden_a, work->hidden_b))
            return false;
        bool mixer_ok = conv_slot[layer] != UINT32_MAX ?
            conv_mixer(runtime, layer, work->hidden_b, work->hidden_b) :
            attention_mixer(runtime, layer, position, work->hidden_b, work->hidden_b);
        if (!mixer_ok)
            return false;
        for (uint32_t i = 0; i < MODEL_DIM; ++i)
            work->hidden_a[i] += work->hidden_b[i];

        snprintf(name, sizeof(name), "layers.%" PRIu32 ".ffn_norm.weight", layer);
        if (!rms_norm(runtime, name, work->hidden_a, work->hidden_b))
            return false;
        snprintf(name, sizeof(name), "layers.%" PRIu32 ".feed_forward.gate.weight", layer);
        if (!linear(runtime, name, work->hidden_b, work->ffn_gate))
            return false;
        snprintf(name, sizeof(name), "layers.%" PRIu32 ".feed_forward.up.weight", layer);
        if (!linear(runtime, name, work->hidden_b, work->ffn_up))
            return false;
        for (uint32_t i = 0; i < MODEL_FFN_DIM; ++i) {
            float sigmoid = 1.0f / (1.0f + expf(-work->ffn_gate[i]));
            float silu = work->ffn_gate[i] * sigmoid;
            work->ffn_product[i] = silu * work->ffn_up[i];
        }
        snprintf(name, sizeof(name), "layers.%" PRIu32 ".feed_forward.down.weight", layer);
        if (!linear(runtime, name, work->ffn_product, work->hidden_b))
            return false;
        for (uint32_t i = 0; i < MODEL_DIM; ++i)
            work->hidden_a[i] += work->hidden_b[i];
    }

    if (!rms_norm(runtime, "final_norm.weight", work->hidden_a, work->hidden_b) ||
        !linear(runtime, "embedding.weight", work->hidden_b, logits))
        return false;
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

#if T64_CAPTURE_FULL_LOGITS
static bool should_capture_full_logits(uint32_t ordinal)
{
    return ordinal == 0u || ordinal == 49u || ordinal == 99u;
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

void benchmark_model_decode(model_runtime_t *runtime)
{
    if (!runtime || !runtime->pack || !runtime->tensors)
        return;
    const uint32_t prompt_count = sizeof(device_prompt_ids) / sizeof(device_prompt_ids[0]);
    if (prompt_count + MODEL_DECODE_TOKENS > MODEL_CONTEXT) {
        debugf("T64BENCH,MODEL_DECODE_ERROR,context_overflow,prompt_tokens=%" PRIu32
            ",new_tokens=%" PRIu32 ",context=%" PRIu32 "\n",
            prompt_count, (uint32_t)MODEL_DECODE_TOKENS, (uint32_t)MODEL_CONTEXT);
        return;
    }
    for (uint32_t pair = 0; pair < MODEL_HEAD_DIM / 2; ++pair) {
        float exponent = ((float)(2u * pair) / (float)MODEL_HEAD_DIM) * logf(10000.0f);
        rope_inverse_frequency[pair] = expf(-exponent);
    }
    memset(runtime->workspace.kv_state, 0,
        MODEL_ATTENTION_LAYERS * 2u * MODEL_KV_HEADS * MODEL_CONTEXT *
        MODEL_HEAD_DIM * sizeof(float));
    memset(runtime->workspace.conv_state, 0,
        4u * 2u * MODEL_DIM * sizeof(float));
    memcpy(runtime->workspace.prompt_ids, device_prompt_ids, sizeof(device_prompt_ids));
    struct mallinfo decode_heap_before = mallinfo();
    heap_stats_t system_heap_before = {0};
    heap_stats_t system_heap_after = {0};
    sys_get_heap_stats(&system_heap_before);
    size_t sampled_peak_uordblks = decode_heap_before.uordblks;
    uint32_t heap_sample_count = 0;

    debugf("T64BENCH,MODEL_DECODE_START,variant=shortconv_periodic_gqa,prompt=%s,"
        "prompt_tokens=%" PRIu32 ",new_tokens=%" PRIu32
        ",context=%" PRIu32 ",mode=scalar_cpu_int8_greedy\n",
        prompt_text, (uint32_t)(sizeof(device_prompt_ids) / sizeof(device_prompt_ids[0])),
        (uint32_t)MODEL_DECODE_TOKENS,
        (uint32_t)MODEL_CONTEXT);
    float *logits = runtime->workspace.logits;
    uint32_t next_id = 0, second_id = 0;
    float next_value = 0.0f, second_value = 0.0f;
    uint32_t last_prefill_ticks = 0;
    for (uint32_t i = 0; i < prompt_count; ++i) {
        uint32_t start = TICKS_READ();
        bool ok = decoder_step(runtime, device_prompt_ids[i], i, logits);
        uint32_t ticks = TICKS_READ() - start;
        struct mallinfo sampled_heap = mallinfo();
        if (sampled_heap.uordblks > sampled_peak_uordblks)
            sampled_peak_uordblks = sampled_heap.uordblks;
        ++heap_sample_count;
        if (!ok) {
            debugf("T64BENCH,MODEL_DECODE_ERROR,step_failed,position=%" PRIu32
                ",token=%" PRIu32 "\n", i, (uint32_t)device_prompt_ids[i]);
            return;
        }
        uint32_t first_id, runner_up_id;
        float first_value, runner_up_value;
        top_two(logits, &first_id, &first_value,
            &runner_up_id, &runner_up_value);
        debugf("T64BENCH,MODEL_DECODE_STEP,position=%" PRIu32
            ",phase=prefill,input_id=%" PRIu32 ",next_id=%" PRIu32
            ",top0_id=%" PRIu32 ",top0_micro=%" PRId32 ",top1_id=%" PRIu32
            ",top1_micro=%" PRId32 ",ticks=%" PRIu32 "\n",
            i, (uint32_t)device_prompt_ids[i], first_id, first_id,
            (int32_t)lrintf(first_value * 1000000.0f), runner_up_id,
            (int32_t)lrintf(runner_up_value * 1000000.0f), ticks);
        next_id = first_id;
        next_value = first_value;
        second_id = runner_up_id;
        second_value = runner_up_value;
        if (i + 1u == prompt_count)
            last_prefill_ticks = ticks;
    }
#if T64_CAPTURE_FULL_LOGITS
    if (should_capture_full_logits(0u))
        emit_full_logits(0u, prompt_count - 1u, logits);
#endif
    uint16_t *sequence = runtime->workspace.prompt_ids;
    uint32_t sequence_length = prompt_count;
    uint32_t generated_hash = 2166136261u;
    for (uint32_t ordinal = 0; ordinal < MODEL_DECODE_TOKENS; ++ordinal) {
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
                return;
            }
#if T64_CAPTURE_FULL_LOGITS
            if (should_capture_full_logits(ordinal))
                emit_full_logits(ordinal, position, logits);
#endif
            uint32_t first_id, runner_up_id;
            float first_value, runner_up_value;
            top_two(logits, &first_id, &first_value,
                &runner_up_id, &runner_up_value);
            next_id = first_id;
            next_value = first_value;
            second_id = runner_up_id;
            second_value = runner_up_value;
            debugf("T64BENCH,MODEL_DECODE_STEP,position=%" PRIu32
                ",phase=decode,input_id=%" PRIu32 ",next_id=%" PRIu32
                ",top0_id=%" PRIu32 ",top0_micro=%" PRId32 ",top1_id=%" PRIu32
                ",top1_micro=%" PRId32 ",ticks=%" PRIu32 "\n",
                position, input_id, next_id, next_id,
                (int32_t)lrintf(first_value * 1000000.0f), runner_up_id,
                (int32_t)lrintf(runner_up_value * 1000000.0f), ticks);
            last_prefill_ticks = ticks;
        }
        sequence[sequence_length++] = (uint16_t)next_id;
        generated_hash = (generated_hash ^ (uint8_t)next_id) * 16777619u;
        generated_hash = (generated_hash ^ (uint8_t)(next_id >> 8)) * 16777619u;
        debugf("T64BENCH,MODEL_DECODE_TOKEN,ordinal=%" PRIu32
            ",position=%" PRIu32 ",token_id=%" PRIu32 ",ticks=%" PRIu32 "\n",
            ordinal, prompt_count + ordinal, next_id, last_prefill_ticks);
    }
    debugf("T64BENCH,MODEL_DECODE_OUTPUT,generated_tokens=%" PRIu32
        ",first_id=%" PRIu32 ",last_id=%" PRIu32
        ",id_fnv1a=%08" PRIx32 ",top0_micro=%" PRId32
        ",top1_id=%" PRIu32 ",top1_micro=%" PRId32 "\n",
        (uint32_t)MODEL_DECODE_TOKENS, (uint32_t)sequence[prompt_count],
        (uint32_t)sequence[prompt_count + MODEL_DECODE_TOKENS - 1u], generated_hash,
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
        prompt_text, (uint32_t)MODEL_DECODE_TOKENS);
}
