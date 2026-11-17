/* Host-only bit-exact regression for the trained T64MON1 dense-Llama asset.
 * Build with E_D=256, E_NH=4, E_NKV=4, E_LAYERS=64, E_F=768,
 * E_LOOPS=1, E_CTX=256, and E_EXACT_KV_F32_CFG=1. */
#include "e2e_core.c"
#include <stdlib.h>
#include <string.h>

#if !E_ENABLE_ASSET_STREAMING_CFG || !E_EXACT_KV_F32_CFG || \
    E_D_CFG != 256 || E_NH_CFG != 4 || E_NKV_CFG != 4 || \
    E_LAYERS_CFG != 64 || E_F_CFG != 768 || E_LOOPS_CFG != 1 || E_CTX_CFG != 256
#error "test_monad_oracle requires the exact Monad host geometry"
#endif
#if E_KV_SPILL_CFG
_Static_assert(sizeof(e_state) < 1024 * 1024, "spilled FP32 KV state must fit below 1 MiB");
#endif

static void fail(const char *message, unsigned row) {
    fprintf(stderr, "Monad oracle mismatch at row %u: %s\n", row, message);
    exit(1);
}

typedef struct {
    FILE *file;
    uint32_t pending_offset;
    size_t pending_bytes;
    void *pending_dst;
    unsigned prefetches;
    bool pending;
} file_asset;

#if E_KV_SPILL_CFG
typedef struct { float *keys, *values; } host_kv_store;

static bool host_kv_read(void *ctx, unsigned layer, unsigned positions, float *keys, float *values) {
    host_kv_store *store = ctx;
    if (layer >= E_LAYERS || positions > E_CTX) return false;
    size_t n = (size_t)positions * E_HD;
    for (unsigned h = 0; h < E_NKV; ++h) {
        size_t base = ((size_t)layer * E_NKV + h) * E_CTX * E_HD;
        memcpy(keys + (size_t)h * E_CTX * E_HD, store->keys + base, n * sizeof(float));
        memcpy(values + (size_t)h * E_CTX * E_HD, store->values + base, n * sizeof(float));
    }
    return true;
}

static bool host_kv_write(void *ctx, unsigned layer, unsigned position,
                          const float *key, const float *value) {
    host_kv_store *store = ctx;
    if (layer >= E_LAYERS || position >= E_CTX) return false;
    for (unsigned h = 0; h < E_NKV; ++h) {
        size_t base = ((size_t)layer * E_NKV + h) * E_CTX * E_HD + (size_t)position * E_HD;
        memcpy(store->keys + base, key + (size_t)h * E_HD, E_HD * sizeof(float));
        memcpy(store->values + base, value + (size_t)h * E_HD, E_HD * sizeof(float));
    }
    return true;
}
#endif

static bool read_file(void *ctx, uint32_t offset, void *dst, size_t bytes) {
    file_asset *asset = ctx;
    if (asset->pending && asset->pending_offset == offset && asset->pending_bytes == bytes &&
        asset->pending_dst == dst) {
        asset->pending = false;
        return true;
    }
    return fseek(asset->file, (long)offset, SEEK_SET) == 0 &&
           fread(dst, 1, bytes, asset->file) == bytes;
}

static bool prefetch_file(void *ctx, uint32_t offset, void *dst, size_t bytes) {
    file_asset *asset = ctx;
    if (asset->pending || fseek(asset->file, (long)offset, SEEK_SET) != 0 ||
        fread(dst, 1, bytes, asset->file) != bytes) return false;
    asset->pending_offset = offset;
    asset->pending_bytes = bytes;
    asset->pending_dst = dst;
    asset->pending = true;
    ++asset->prefetches;
    return true;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s monad57m-int4.bin prompt_tokens.txt expected.jsonl\n", argv[0]);
        return 2;
    }

    FILE *asset = fopen(argv[1], "rb");
    if (!asset || fseek(asset, 0, SEEK_END) != 0) fail("open/seek asset", 0);
    long asset_len = ftell(asset);
    uint8_t header[64];
    if (asset_len < 64 || fseek(asset, 0, SEEK_SET) != 0 || fread(header, 1, sizeof(header), asset) != sizeof(header))
        fail("asset header", 0);
    file_asset source = {.file = asset};
    size_t embedding_bytes = (size_t)E_VOCAB * E_D / 2 + (size_t)(E_VOCAB / 8) * (E_D / 64) * 2;
    uint8_t *embedding = malloc(embedding_bytes);
    e_model *model = calloc(1, sizeof(*model));
    e_state *state = calloc(1, sizeof(*state));
    if (!embedding || !model || !state) fail("asset allocation", 0);
#if E_KV_SPILL_CFG
    size_t layer_floats = (size_t)E_LAYERS * E_NKV * E_CTX * E_HD;
    float *kv_backing = calloc(2 * layer_floats, sizeof(float));
    host_kv_store kv_store = {kv_backing, kv_backing ? kv_backing + layer_floats : NULL};
    if (!kv_backing) fail("KV backing allocation", 0);
    state->kv_read_layer = host_kv_read;
    state->kv_write_token = host_kv_write;
    state->kv_ctx = &kv_store;
#endif
    if (!e_model_load_monad_stream(model, header, (size_t)asset_len, read_file, prefetch_file, &source,
                                   embedding, embedding_bytes)) fail("streamed asset parse", 0);

    FILE *prompt_file = fopen(argv[2], "r");
    if (!prompt_file) fail("open prompt", 0);
    unsigned prompt[E_CTX], prompt_len = 0, prompt_token;
    while (prompt_len < E_CTX && fscanf(prompt_file, "%u", &prompt[prompt_len]) == 1) ++prompt_len;
    if (prompt_len == 0 || prompt_len == E_CTX || fscanf(prompt_file, "%u", &prompt_token) == 1)
        fail("prompt length", 0);
    if (fclose(prompt_file) != 0) fail("close prompt", 0);

    int predicted = -1;
    for (unsigned i = 0; i < prompt_len; ++i) {
        predicted = e_step(model, state, &e_cpu_backend, prompt[i], i + 1 == prompt_len);
        if (predicted < 0) fail("prompt decode", i);
    }

    FILE *expected = fopen(argv[3], "r");
    if (!expected) fail("open expected rows", 0);
    char line[160];
    for (unsigned row = 0; row < 128; ++row) {
        unsigned expected_row = 0, expected_token = 0, expected_crc = 0;
        if (!fgets(line, sizeof(line), expected) ||
            sscanf(line, "{\"step\":%u,\"token_id\":%u,\"logit_crc32\":\"%8x\"}",
                   &expected_row, &expected_token, &expected_crc) != 3)
            fail("malformed or missing expected row", row);
        if (expected_row != row) fail("unexpected row index", row);
        uint32_t actual_crc = e_crc32(0, state->logits, sizeof(state->logits));
        if ((unsigned)predicted != expected_token) fail("token id", row);
        if (actual_crc != expected_crc) fail("logit CRC32", row);
        if (row + 1 < 128) {
            predicted = e_step(model, state, &e_cpu_backend, (unsigned)predicted, true);
            if (predicted < 0) fail("generated decode", row + 1);
        }
    }
    if (source.prefetches == 0 || source.pending) fail("stream read-ahead", 128);
    if (fgets(line, sizeof(line), expected)) fail("extra expected rows", 128);
    if (fclose(expected) != 0) fail("close expected rows", 128);
    if (fclose(asset) != 0) fail("close asset", 128);
    printf("Monad 128-token host oracle exact: %ld B pack, prompt=%u, rows=128\n",
           asset_len, prompt_len);
    free(state);
    free(model);
    free(embedding);
#if E_KV_SPILL_CFG
    free(kv_backing);
#endif
    return 0;
}
