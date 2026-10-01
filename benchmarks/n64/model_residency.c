#include <libdragon.h>

#include <inttypes.h>
#include <limits.h>
#ifndef T64_MODEL_NATIVE_HOST
#include <malloc.h>
#endif
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "model_residency.h"
#include "model_trace.h"

#define MODEL_PACK_FILE "model_weights.bin"
#define MODEL_PACK_MAGIC "T64MNP2\0"
#define MODEL_PACK_VERSION 2u
#define MODEL_PACK_HEADER_BYTES 160u
#define MODEL_TENSOR_HEADER_BYTES 64u
#define MODEL_MAX_TENSOR_COUNT 56u
#define MODEL_PACK_ALIGNMENT 16u
#define MODEL_PACK_BITS 8u
#define MODEL_PACK_QMAX 127u
#define MODEL_PACK_QUANTIZER_ROW_MAXABS_RNE 1u
#define MODEL_VOCAB 8192u
#define MODEL_DIM 128u
#define MODEL_LAYERS 6u
#define MODEL_CONTEXT 128u
#define MODEL_FFN_DIM 256u
#define MODEL_QUERY_HEADS 4u
#define MODEL_KV_HEADS 2u
#define MODEL_HEAD_DIM 32u
#define MODEL_CONV_KERNEL 3u
#define MODEL_CONV_LAYERS 4u
#define MODEL_ATTENTION_LAYERS 2u
#define MODEL_RSP_WEIGHT_TILE_BYTES 2048u

#ifndef T64_MODEL_RSP_DIRECT_READOUT
#define T64_MODEL_RSP_DIRECT_READOUT 0
#endif

enum {
    TENSOR_DTYPE_INT8_ROW_SCALED = 1,
    TENSOR_DTYPE_FP32 = 3,
};

static uint32_t read_be_u32(const uint8_t *bytes)
{
    return ((uint32_t)bytes[0] << 24) |
        ((uint32_t)bytes[1] << 16) |
        ((uint32_t)bytes[2] << 8) | bytes[3];
}

static uint64_t read_be_u64(const uint8_t *bytes)
{
    return ((uint64_t)read_be_u32(bytes) << 32) | read_be_u32(bytes + 4);
}

static uint16_t read_be_u16(const uint8_t *bytes)
{
    return (uint16_t)(((uint16_t)bytes[0] << 8) | bytes[1]);
}

static uint32_t align_up_16(uint32_t value)
{
    return (value + (MODEL_PACK_ALIGNMENT - 1u)) & ~(MODEL_PACK_ALIGNMENT - 1u);
}

static bool read_exact(uint32_t handle, void *buffer, uint32_t bytes)
{
    if (bytes > INT_MAX)
        return false;
    return dfs_read(buffer, 1, (int)bytes, handle) == (int)bytes;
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

static bool all_zero(const uint8_t *bytes, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i)
        if (bytes[i] != 0)
            return false;
    return true;
}

static bool finite_be_f32(const uint8_t *bytes)
{
    return (read_be_u32(bytes) & 0x7f800000u) != 0x7f800000u;
}

static bool positive_finite_be_f32(const uint8_t *bytes)
{
    uint32_t bits = read_be_u32(bytes);
    return !(bits & 0x80000000u) &&
        (bits & 0x7f800000u) != 0x7f800000u &&
        (bits & 0x7fffffffu) != 0;
}

static bool name_is(const char *name, const char *expected)
{
    return strcmp(name, expected) == 0;
}

static void set_expected(uint32_t index, uint32_t row, uint32_t column,
    uint8_t rank, uint8_t dtype, uint32_t *expected_index,
    uint32_t expected_dimensions[4], uint8_t *expected_rank,
    uint8_t *expected_dtype)
{
    *expected_index = index;
    expected_dimensions[0] = row;
    expected_dimensions[1] = rank >= 2 ? column : 0;
    expected_dimensions[2] = 0;
    expected_dimensions[3] = 0;
    *expected_rank = rank;
    *expected_dtype = dtype;
}

static uint32_t tensor_count_for_variant(uint32_t variant)
{
    switch (variant) {
    case MODEL_VARIANT_DENSE_GQA: return 56u;
    case MODEL_VARIANT_SHORTCONV_PERIODIC_GQA: return 52u;
    default: return 0u;
    }
}

static bool layer_is_attention(uint32_t variant, uint32_t layer)
{
    return variant == MODEL_VARIANT_DENSE_GQA || layer == 2u || layer == 4u;
}

/* Map every serialized name to the exact hybrid-seed-42 tensor schema. */
static bool expected_tensor(uint32_t variant, const char *name, uint32_t *expected_index,
    uint32_t expected_dimensions[4], uint8_t *expected_rank,
    uint8_t *expected_dtype)
{
    const uint8_t quant = TENSOR_DTYPE_INT8_ROW_SCALED;
    const uint8_t fp32 = TENSOR_DTYPE_FP32;
    if (name_is(name, "embedding.weight")) {
        set_expected(0, MODEL_VOCAB, MODEL_DIM, 2, quant, expected_index,
            expected_dimensions, expected_rank, expected_dtype);
        return true;
    }
    if (name_is(name, "final_norm.weight")) {
        set_expected(1, MODEL_DIM, 0, 1, fp32, expected_index,
            expected_dimensions, expected_rank, expected_dtype);
        return true;
    }
    if (strncmp(name, "layers.", 7) != 0)
        return false;

    const char *layer_text = name + 7;
    if (layer_text[0] < '0' || layer_text[0] > '9')
        return false;
    uint32_t layer = 0;
    const char *cursor = layer_text;
    while (*cursor >= '0' && *cursor <= '9') {
        layer = layer * 10u + (uint32_t)(*cursor - '0');
        ++cursor;
    }
    if (*cursor++ != '.' || layer >= MODEL_LAYERS)
        return false;
    const char *suffix = cursor;

    bool is_attention = layer_is_attention(variant, layer);
    bool is_convolution = variant == MODEL_VARIANT_SHORTCONV_PERIODIC_GQA &&
        !is_attention;
    uint32_t base = 2u;
    for (uint32_t prior = 0; prior < layer; ++prior)
        base += layer_is_attention(variant, prior) ? 9u : 8u;

    if (name_is(suffix, "feed_forward.down.weight")) {
        set_expected(base + 0u, MODEL_DIM, MODEL_FFN_DIM, 2, quant,
            expected_index, expected_dimensions, expected_rank, expected_dtype);
        return true;
    }
    if (name_is(suffix, "feed_forward.gate.weight") ||
        name_is(suffix, "feed_forward.up.weight")) {
        set_expected(base + 1u + (name_is(suffix, "feed_forward.up.weight") ? 1u : 0u),
            MODEL_FFN_DIM, MODEL_DIM, 2, quant, expected_index,
            expected_dimensions, expected_rank, expected_dtype);
        return true;
    }
    if (name_is(suffix, "ffn_norm.weight")) {
        set_expected(base + 3u, MODEL_DIM, 0, 1, fp32, expected_index,
            expected_dimensions, expected_rank, expected_dtype);
        return true;
    }
    if (is_convolution) {
        if (name_is(suffix, "mixer.in_proj.weight")) {
            set_expected(base + 4u, 3u * MODEL_DIM, MODEL_DIM, 2, quant,
                expected_index, expected_dimensions, expected_rank, expected_dtype);
            return true;
        }
        if (name_is(suffix, "mixer.kernel")) {
            set_expected(base + 5u, MODEL_DIM, MODEL_CONV_KERNEL, 2, quant,
                expected_index, expected_dimensions, expected_rank, expected_dtype);
            return true;
        }
        if (name_is(suffix, "mixer.out_proj.weight")) {
            set_expected(base + 6u, MODEL_DIM, MODEL_DIM, 2, quant,
                expected_index, expected_dimensions, expected_rank, expected_dtype);
            return true;
        }
        if (name_is(suffix, "operator_norm.weight")) {
            set_expected(base + 7u, MODEL_DIM, 0, 1, fp32, expected_index,
                expected_dimensions, expected_rank, expected_dtype);
            return true;
        }
    } else {
        if (name_is(suffix, "mixer.k_proj.weight")) {
            set_expected(base + 4u, MODEL_KV_HEADS * MODEL_HEAD_DIM,
                MODEL_DIM, 2, quant, expected_index, expected_dimensions,
                expected_rank, expected_dtype);
            return true;
        }
        if (name_is(suffix, "mixer.out_proj.weight")) {
            set_expected(base + 5u, MODEL_DIM, MODEL_DIM, 2, quant,
                expected_index, expected_dimensions, expected_rank, expected_dtype);
            return true;
        }
        if (name_is(suffix, "mixer.q_proj.weight")) {
            set_expected(base + 6u, MODEL_DIM, MODEL_DIM, 2, quant,
                expected_index, expected_dimensions, expected_rank, expected_dtype);
            return true;
        }
        if (name_is(suffix, "mixer.v_proj.weight")) {
            set_expected(base + 7u, MODEL_KV_HEADS * MODEL_HEAD_DIM,
                MODEL_DIM, 2, quant, expected_index, expected_dimensions,
                expected_rank, expected_dtype);
            return true;
        }
        if (name_is(suffix, "operator_norm.weight")) {
            set_expected(base + 8u, MODEL_DIM, 0, 1, fp32, expected_index,
                expected_dimensions, expected_rank, expected_dtype);
            return true;
        }
    }
    return false;
}

static bool validate_model_pack(const uint8_t *pack, uint32_t pack_bytes,
    uint32_t variant, uint32_t tensor_count,
    model_tensor_view_t *views, uint8_t checkpoint_hash[32],
    uint8_t manifest_hash[32], uint8_t tokenizer_hash[32])
{
    if (pack_bytes < MODEL_PACK_HEADER_BYTES ||
        memcmp(pack, MODEL_PACK_MAGIC, 8) != 0 ||
        read_be_u32(pack + 8) != MODEL_PACK_VERSION ||
        read_be_u32(pack + 12) != MODEL_PACK_HEADER_BYTES ||
        read_be_u64(pack + 16) != pack_bytes ||
        read_be_u32(pack + 24) != tensor_count ||
        read_be_u32(pack + 28) != MODEL_PACK_BITS ||
        read_be_u32(pack + 32) != MODEL_PACK_QMAX ||
        read_be_u32(pack + 36) != MODEL_VOCAB ||
        read_be_u32(pack + 40) != MODEL_DIM ||
        read_be_u32(pack + 44) != MODEL_LAYERS ||
        read_be_u32(pack + 48) != MODEL_CONTEXT ||
        read_be_u32(pack + 52) != variant ||
        read_be_u32(pack + 56) != MODEL_PACK_QUANTIZER_ROW_MAXABS_RNE ||
        read_be_u32(pack + 60) != 0 ||
        all_zero(pack + 64, 32) || all_zero(pack + 96, 32) ||
        all_zero(pack + 128, 32))
        return false;

    memcpy(checkpoint_hash, pack + 64, 32);
    memcpy(manifest_hash, pack + 96, 32);
    memcpy(tokenizer_hash, pack + 128, 32);

    uint64_t seen = 0;
    uint32_t cursor = MODEL_PACK_HEADER_BYTES;
    uint32_t record_count = 0;
    while (cursor < pack_bytes) {
        if ((cursor & (MODEL_PACK_ALIGNMENT - 1u)) != 0 ||
            pack_bytes - cursor < MODEL_TENSOR_HEADER_BYTES)
            return false;
        const uint8_t *record = pack + cursor;
        uint16_t name_bytes = read_be_u16(record);
        uint8_t dtype = record[2];
        uint8_t rank = record[3];
        uint32_t dimensions[4] = {
            read_be_u32(record + 4), read_be_u32(record + 8),
            read_be_u32(record + 12), read_be_u32(record + 16),
        };
        uint64_t data_offset64 = read_be_u64(record + 20);
        uint64_t data_bytes64 = read_be_u64(record + 28);
        uint64_t scale_offset64 = read_be_u64(record + 36);
        uint64_t scale_bytes64 = read_be_u64(record + 44);
        uint64_t record_end64 = read_be_u64(record + 52);
        if (read_be_u32(record + 60) != 0 || name_bytes == 0 || name_bytes > 63 ||
            rank == 0 || rank > 2 || record_count >= tensor_count ||
            data_offset64 > UINT32_MAX || data_bytes64 > UINT32_MAX ||
            scale_offset64 > UINT32_MAX || scale_bytes64 > UINT32_MAX ||
            record_end64 > pack_bytes || record_end64 > UINT32_MAX)
            return false;

        uint32_t data_offset = (uint32_t)data_offset64;
        uint32_t data_bytes = (uint32_t)data_bytes64;
        uint32_t scale_offset = (uint32_t)scale_offset64;
        uint32_t scale_bytes = (uint32_t)scale_bytes64;
        uint32_t record_end = (uint32_t)record_end64;
        uint32_t name_start = cursor + MODEL_TENSOR_HEADER_BYTES;
        uint32_t name_end = name_start + name_bytes;
        if (name_end < name_start || name_end > record_end ||
            data_offset != align_up_16(name_end) ||
            data_offset < cursor || data_offset > record_end ||
            record_end <= cursor || (record_end & (MODEL_PACK_ALIGNMENT - 1u)) != 0)
            return false;

        char name[64];
        for (uint32_t i = 0; i < name_bytes; ++i) {
            uint8_t c = pack[name_start + i];
            if (c < 0x21u || c > 0x7eu)
                return false;
            name[i] = (char)c;
        }
        name[name_bytes] = '\0';

        uint32_t expected_index = 0;
        uint32_t expected_dimensions[4] = {0, 0, 0, 0};
        uint8_t expected_rank = 0;
        uint8_t expected_dtype = 0;
        if (!expected_tensor(variant, name, &expected_index, expected_dimensions,
                &expected_rank, &expected_dtype) || expected_index >= tensor_count ||
            (seen & ((uint64_t)1u << expected_index)) != 0 ||
            rank != expected_rank || dtype != expected_dtype ||
            memcmp(dimensions, expected_dimensions, sizeof(dimensions)) != 0)
            return false;
        seen |= (uint64_t)1u << expected_index;

        uint64_t element_count = 1;
        for (uint32_t d = 0; d < rank; ++d) {
            if (dimensions[d] == 0 || element_count > UINT32_MAX / dimensions[d])
                return false;
            element_count *= dimensions[d];
        }
        for (uint32_t d = rank; d < 4; ++d)
            if (dimensions[d] != 0)
                return false;
        uint64_t expected_data_bytes = element_count * (dtype == TENSOR_DTYPE_INT8_ROW_SCALED ? 1u : 4u);
        uint32_t data_end = data_offset + data_bytes;
        if (data_end < data_offset || data_bytes64 != expected_data_bytes || data_end > record_end)
            return false;

        uint32_t payload_end = data_end;
        if (dtype == TENSOR_DTYPE_INT8_ROW_SCALED) {
            uint64_t expected_scale_bytes = (uint64_t)dimensions[0] * sizeof(float);
            uint32_t expected_scale_offset = align_up_16(data_end);
            if (scale_bytes64 != expected_scale_bytes || scale_offset != expected_scale_offset ||
                (scale_offset & (MODEL_PACK_ALIGNMENT - 1u)) != 0 ||
                scale_offset + scale_bytes < scale_offset ||
                scale_offset + scale_bytes > record_end)
                return false;
            payload_end = scale_offset + scale_bytes;
            for (uint32_t i = 0; i < data_bytes; ++i)
                if (pack[data_offset + i] == 0x80u)
                    return false;
            for (uint32_t i = 0; i < scale_bytes; i += sizeof(float))
                if (!positive_finite_be_f32(pack + scale_offset + i))
                    return false;
        } else if (dtype == TENSOR_DTYPE_FP32) {
            if (scale_offset64 != 0 || scale_bytes64 != 0)
                return false;
            for (uint32_t i = 0; i < data_bytes; i += sizeof(float))
                if (!finite_be_f32(pack + data_offset + i))
                    return false;
        } else {
            return false;
        }

        uint32_t expected_record_end = align_up_16(payload_end);
        if (record_end != expected_record_end || data_offset + data_bytes > record_end ||
            !all_zero(pack + name_end, data_offset - name_end))
            return false;
        if (dtype == TENSOR_DTYPE_INT8_ROW_SCALED &&
            !all_zero(pack + data_end, scale_offset - data_end))
            return false;
        if (!all_zero(pack + payload_end, record_end - payload_end))
            return false;

        model_tensor_view_t *view = &views[expected_index];
        view->name = pack + name_start;
        view->name_bytes = name_bytes;
        view->dtype = dtype;
        view->rank = rank;
        memcpy(view->dimensions, dimensions, sizeof(dimensions));
        view->data = pack + data_offset;
        view->scales = scale_bytes ? pack + scale_offset : NULL;
        view->data_bytes = data_bytes;
        view->scale_bytes = scale_bytes;
        cursor = record_end;
        ++record_count;
    }

    uint64_t expected_seen = (((uint64_t)1u << tensor_count) - 1u);
    return cursor == pack_bytes && record_count == tensor_count && seen == expected_seen;
}

static void workspace_free(model_runtime_workspace_t *work)
{
    if (work->kv_state) free(work->kv_state);
    if (work->conv_state) free(work->conv_state);
    if (work->prompt_ids) free(work->prompt_ids);
    if (work->hidden_a) free(work->hidden_a);
    if (work->hidden_b) free(work->hidden_b);
    if (work->mixer_projection) free(work->mixer_projection);
    if (work->attention_scores) free(work->attention_scores);
    if (work->attention_output) free(work->attention_output);
    if (work->ffn_gate) free(work->ffn_gate);
    if (work->ffn_up) free(work->ffn_up);
    if (work->ffn_product) free(work->ffn_product);
    if (work->logits) free(work->logits);
    if (work->activation_i16) free_uncached(work->activation_i16);
    if (work->hidden_i16) free_uncached(work->hidden_i16);
    if (work->dot_i32) free_uncached(work->dot_i32);
    if (work->readout_dot_i32) free_uncached(work->readout_dot_i32);
    if (work->activation_i8) free_uncached(work->activation_i8);
    if (work->hidden_i8) free_uncached(work->hidden_i8);
    if (work->weight_tile) free_uncached(work->weight_tile);
    memset(work, 0, sizeof(*work));
}

#define ALLOC_CACHED(member, type, count, category) do { \
    size_t allocation_bytes = (size_t)(count) * sizeof(type); \
    work->member = malloc(allocation_bytes); \
    if (!work->member) goto allocation_failed; \
    memset(work->member, 0, allocation_bytes); \
    work->category += allocation_bytes; \
} while (0)

#define ALLOC_UNCACHED(member, type, count) do { \
    size_t allocation_bytes = (size_t)(count) * sizeof(type); \
    work->member = malloc_uncached(allocation_bytes); \
    if (!work->member) goto allocation_failed; \
    memset(work->member, 0, allocation_bytes); \
    work->workspace_bytes += allocation_bytes; \
} while (0)

static bool workspace_allocate(model_runtime_workspace_t *work, uint32_t variant)
{
    memset(work, 0, sizeof(*work));
    uint32_t attention_layers = variant == MODEL_VARIANT_DENSE_GQA ?
        MODEL_LAYERS : MODEL_ATTENTION_LAYERS;
    uint32_t convolution_layers = variant == MODEL_VARIANT_SHORTCONV_PERIODIC_GQA ?
        MODEL_CONV_LAYERS : 0u;
    ALLOC_CACHED(kv_state, float,
        attention_layers * 2u * MODEL_KV_HEADS * MODEL_HEAD_DIM * MODEL_CONTEXT,
        state_bytes);
    if (convolution_layers != 0u)
        ALLOC_CACHED(conv_state, float,
            convolution_layers * (MODEL_CONV_KERNEL - 1u) * MODEL_DIM,
            state_bytes);

    ALLOC_CACHED(prompt_ids, uint16_t, MODEL_CONTEXT, workspace_bytes);
    ALLOC_CACHED(hidden_a, float, MODEL_DIM, workspace_bytes);
    ALLOC_CACHED(hidden_b, float, MODEL_DIM, workspace_bytes);
    ALLOC_CACHED(mixer_projection, float, 3u * MODEL_DIM, workspace_bytes);
    ALLOC_CACHED(attention_scores, float, MODEL_QUERY_HEADS * MODEL_CONTEXT, workspace_bytes);
    ALLOC_CACHED(attention_output, float, MODEL_DIM, workspace_bytes);
    ALLOC_CACHED(ffn_gate, float, MODEL_FFN_DIM, workspace_bytes);
    ALLOC_CACHED(ffn_up, float, MODEL_FFN_DIM, workspace_bytes);
    ALLOC_CACHED(ffn_product, float, MODEL_FFN_DIM, workspace_bytes);
    ALLOC_CACHED(logits, float, MODEL_VOCAB, workspace_bytes);
    ALLOC_UNCACHED(activation_i16, int16_t, MODEL_DIM);
    ALLOC_UNCACHED(hidden_i16, int16_t, MODEL_FFN_DIM);
    ALLOC_UNCACHED(dot_i32, int32_t, 3u * MODEL_DIM);
#if T64_MODEL_RSP_DIRECT_READOUT
    ALLOC_UNCACHED(readout_dot_i32, int32_t, MODEL_VOCAB);
#endif
    ALLOC_UNCACHED(activation_i8, int8_t, MODEL_DIM);
    ALLOC_UNCACHED(hidden_i8, int8_t, MODEL_FFN_DIM);
    ALLOC_UNCACHED(weight_tile, int16_t, MODEL_RSP_WEIGHT_TILE_BYTES / sizeof(int16_t));
    return true;

allocation_failed:
    workspace_free(work);
    return false;
}

#undef ALLOC_CACHED
#undef ALLOC_UNCACHED

void model_runtime_release(model_runtime_t *runtime)
{
    if (!runtime)
        return;
    workspace_free(&runtime->workspace);
    if (runtime->tensors)
        free(runtime->tensors);
    if (runtime->pack)
        free(runtime->pack);
    memset(runtime, 0, sizeof(*runtime));
}

bool benchmark_model_residency(model_runtime_t *runtime)
{
    if (!runtime)
        return false;
    memset(runtime, 0, sizeof(*runtime));
    int fs_status = benchmark_dfs_init();
    int rom_bytes = dfs_rom_size(MODEL_PACK_FILE);
    debugf("T64BENCH,MODEL_RESIDENCY_ASSET,%d,%d\n", fs_status, rom_bytes);
    if (fs_status != DFS_ESUCCESS || rom_bytes < MODEL_PACK_HEADER_BYTES) {
        debugf("T64BENCH,MODEL_RESIDENCY_SKIP,no_pack_or_dfs_error\n");
        return false;
    }

    int opened = dfs_open(MODEL_PACK_FILE);
    if (opened < 0) {
        debugf("T64BENCH,MODEL_RESIDENCY_ERROR,open_error=%d\n", opened);
        return false;
    }
    uint32_t handle = (uint32_t)opened;
    int file_bytes = dfs_size(handle);
    uint8_t header[MODEL_PACK_HEADER_BYTES];
    if (file_bytes != rom_bytes || !read_exact(handle, header, sizeof(header))) {
        debugf("T64BENCH,MODEL_RESIDENCY_ERROR,short_or_inconsistent_header,%d,%d\n",
            file_bytes, rom_bytes);
        dfs_close(handle);
        return false;
    }

    uint64_t total_bytes64 = read_be_u64(header + 16);
    if (memcmp(header, MODEL_PACK_MAGIC, 8) != 0 ||
        read_be_u32(header + 8) != MODEL_PACK_VERSION ||
        read_be_u32(header + 12) != MODEL_PACK_HEADER_BYTES ||
        total_bytes64 != (uint64_t)file_bytes || total_bytes64 > INT_MAX ||
        read_be_u32(header + 24) > MODEL_MAX_TENSOR_COUNT) {
        debugf("T64BENCH,MODEL_RESIDENCY_ERROR,bad_outer_header\n");
        dfs_close(handle);
        return false;
    }
    runtime->variant = read_be_u32(header + 52);
    runtime->tensor_count = read_be_u32(header + 24);
    if (runtime->tensor_count != tensor_count_for_variant(runtime->variant)) {
        debugf("T64BENCH,MODEL_RESIDENCY_ERROR,unsupported_variant=%" PRIu32
            ",tensor_count=%" PRIu32 "\n", runtime->variant, runtime->tensor_count);
        dfs_close(handle);
        return false;
    }
    runtime->pack_bytes = (uint32_t)total_bytes64;
    if (dfs_seek(handle, 0, SEEK_SET) != DFS_ESUCCESS) {
        debugf("T64BENCH,MODEL_RESIDENCY_ERROR,seek_failed\n");
        dfs_close(handle);
        return false;
    }

    struct mallinfo heap_before = mallinfo();
    heap_stats_t system_heap_before = {0};
    sys_get_heap_stats(&system_heap_before);
    uint32_t load_start = TICKS_READ();
    runtime->pack = memalign(MODEL_PACK_ALIGNMENT, runtime->pack_bytes);
    if (!runtime->pack) {
        debugf("T64BENCH,MODEL_RESIDENCY_ERROR,pack_allocation_failed,%" PRIu32 "\n",
            runtime->pack_bytes);
        dfs_close(handle);
        return false;
    }
    if (((uintptr_t)runtime->pack & (MODEL_PACK_ALIGNMENT - 1u)) != 0 ||
        !read_exact(handle, runtime->pack, runtime->pack_bytes)) {
        debugf("T64BENCH,MODEL_RESIDENCY_ERROR,pack_read_or_alignment_failed\n");
        dfs_close(handle);
        model_runtime_release(runtime);
        return false;
    }
    uint32_t load_ticks = TICKS_READ() - load_start;
    dfs_close(handle);

    runtime->tensors = calloc(runtime->tensor_count, sizeof(*runtime->tensors));
    if (!runtime->tensors) {
        debugf("T64BENCH,MODEL_RESIDENCY_ERROR,descriptor_allocation_failed\n");
        model_runtime_release(runtime);
        return false;
    }
    uint32_t validate_start = TICKS_READ();
    bool valid = validate_model_pack(runtime->pack, runtime->pack_bytes,
        runtime->variant, runtime->tensor_count,
        runtime->tensors, runtime->checkpoint_hash, runtime->manifest_hash,
        runtime->tokenizer_hash);
    uint32_t validate_ticks = TICKS_READ() - validate_start;
    if (!valid) {
        debugf("T64BENCH,MODEL_RESIDENCY_ERROR,pack_validation_failed\n");
        model_runtime_release(runtime);
        return false;
    }

    if (!workspace_allocate(&runtime->workspace, runtime->variant)) {
        struct mallinfo failed = mallinfo();
        debugf("T64BENCH,MODEL_RESIDENCY_ERROR,workspace_allocation_failed,%" PRIu32
            ",%" PRIu32 ",%" PRIu32 "\n",
            (uint32_t)failed.uordblks, (uint32_t)failed.fordblks,
            (uint32_t)get_memory_size());
        model_runtime_release(runtime);
        return false;
    }

    struct mallinfo heap_after = mallinfo();
    heap_stats_t system_heap_after = {0};
    sys_get_heap_stats(&system_heap_after);
    size_t descriptor_bytes = runtime->tensor_count * sizeof(*runtime->tensors);
    size_t requested_live_bytes = runtime->pack_bytes + descriptor_bytes +
        runtime->workspace.state_bytes + runtime->workspace.workspace_bytes;
    size_t heap_growth = heap_after.uordblks >= heap_before.uordblks ?
        heap_after.uordblks - heap_before.uordblks : 0;
    uint32_t system_heap_free = system_heap_after.total >= system_heap_after.used ?
        (uint32_t)(system_heap_after.total - system_heap_after.used) : 0;
    char checkpoint_hex[65], manifest_hex[65], tokenizer_hex[65];
    bytes_to_hex(runtime->checkpoint_hash, 32, checkpoint_hex);
    bytes_to_hex(runtime->manifest_hash, 32, manifest_hex);
    bytes_to_hex(runtime->tokenizer_hash, 32, tokenizer_hex);

    uint32_t quantized_count = 0, fp32_count = 0;
    uint64_t int8_bytes = 0, scale_bytes = 0, fp32_bytes = 0;
    for (uint32_t i = 0; i < runtime->tensor_count; ++i) {
        model_tensor_view_t *view = &runtime->tensors[i];
        if (view->dtype == TENSOR_DTYPE_INT8_ROW_SCALED) {
            ++quantized_count;
            int8_bytes += view->data_bytes;
            scale_bytes += view->scale_bytes;
        } else {
            ++fp32_count;
            fp32_bytes += view->data_bytes;
        }
    }
    debugf("T64BENCH,MODEL_RESIDENCY_START,version=%" PRIu32
        ",pack_bytes=%" PRIu32 ",tensor_count=%" PRIu32 ",rdram_bytes=%" PRIu32
        ",load_ticks=%" PRIu32 ",validate_ticks=%" PRIu32 "\n",
        (uint32_t)MODEL_PACK_VERSION, runtime->pack_bytes,
        runtime->tensor_count, (uint32_t)get_memory_size(), load_ticks,
        validate_ticks);
    debugf("T64BENCH,MODEL_RESIDENCY_FORMAT,quantized_tensors=%" PRIu32
        ",fp32_tensors=%" PRIu32 ",int8_bytes=%" PRIu64
        ",row_scale_bytes=%" PRIu64 ",fp32_bytes=%" PRIu64
        ",descriptor_bytes=%" PRIu32 "\n",
        quantized_count, fp32_count, int8_bytes, scale_bytes, fp32_bytes,
        (uint32_t)descriptor_bytes);
    debugf("T64BENCH,MODEL_RESIDENCY_PROVENANCE,checkpoint=%s,manifest=%s,tokenizer=%s\n",
        checkpoint_hex, manifest_hex, tokenizer_hex);
    debugf("T64BENCH,MODEL_RESIDENCY_STATE,kv_fp32_bytes=%" PRIu32
        ",conv_history_fp32_bytes=%" PRIu32 ",planned_auxiliary_bytes=%" PRIu32
        ",rsp_int16_tile_bytes=%" PRIu32 ",requested_live_bytes=%" PRIu32 "\n",
        (uint32_t)((runtime->variant == MODEL_VARIANT_DENSE_GQA ? MODEL_LAYERS :
            MODEL_ATTENTION_LAYERS) * 2u * MODEL_KV_HEADS * MODEL_HEAD_DIM *
            MODEL_CONTEXT * sizeof(float)),
        (uint32_t)((runtime->variant == MODEL_VARIANT_SHORTCONV_PERIODIC_GQA ?
            MODEL_CONV_LAYERS : 0u) * (MODEL_CONV_KERNEL - 1u) * MODEL_DIM * sizeof(float)),
        (uint32_t)runtime->workspace.workspace_bytes,
        (uint32_t)MODEL_RSP_WEIGHT_TILE_BYTES, (uint32_t)requested_live_bytes);
    debugf("T64BENCH,MODEL_RESIDENCY_HEAP,baseline_uordblks=%" PRIu32
        ",live_uordblks=%" PRIu32 ",live_fordblks=%" PRIu32
        ",arena_bytes=%" PRIu32 ",growth_bytes=%" PRIu32 "\n",
        (uint32_t)heap_before.uordblks, (uint32_t)heap_after.uordblks,
        (uint32_t)heap_after.fordblks, (uint32_t)heap_after.arena,
        (uint32_t)heap_growth);
    debugf("T64BENCH,MODEL_RESIDENCY_SYSTEM_HEAP,baseline_total=%" PRIu32
        ",baseline_used=%" PRIu32 ",live_total=%" PRIu32 ",live_used=%" PRIu32
        ",live_free=%" PRIu32 "\n",
        (uint32_t)system_heap_before.total, (uint32_t)system_heap_before.used,
        (uint32_t)system_heap_after.total, (uint32_t)system_heap_after.used,
        system_heap_free);
    debugf("T64BENCH,MODEL_RESIDENCY_VALIDATION,records=%" PRIu32 ",shapes=pass,bounds=pass,"
        "alignment=pass,fp32=finite,scales=positive_finite,codes=bounded,"
        "single_payload_copy=pass\n", runtime->tensor_count);
    debugf("T64BENCH,MODEL_RESIDENCY_DONE\n");
    return true;
}
