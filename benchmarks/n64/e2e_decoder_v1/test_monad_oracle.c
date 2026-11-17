/* Host-only bit-exact regression for the trained T64MON1 dense-Llama asset.
 * Build with E_D=256, E_NH=4, E_NKV=4, E_LAYERS=64, E_F=768,
 * E_LOOPS=1, E_CTX=256, and E_EXACT_KV_F32_CFG=1. */
#include "e2e_core.c"
#include <stdlib.h>
#include <string.h>

#if !E_EXACT_KV_F32_CFG || E_D_CFG != 256 || E_NH_CFG != 4 || E_NKV_CFG != 4 || \
    E_LAYERS_CFG != 64 || E_F_CFG != 768 || E_LOOPS_CFG != 1 || E_CTX_CFG != 256
#error "test_monad_oracle requires the exact Monad host geometry"
#endif

static void fail(const char *message, unsigned row) {
    fprintf(stderr, "Monad oracle mismatch at row %u: %s\n", row, message);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s monad57m-int4.bin prompt_tokens.txt expected.jsonl\n", argv[0]);
        return 2;
    }

    FILE *asset = fopen(argv[1], "rb");
    if (!asset || fseek(asset, 0, SEEK_END) != 0) fail("open/seek asset", 0);
    long asset_len = ftell(asset);
    if (asset_len < 64 || fseek(asset, 0, SEEK_SET) != 0) fail("asset length", 0);
    uint8_t *blob = malloc((size_t)asset_len);
    e_model *model = calloc(1, sizeof(*model));
    e_state *state = calloc(1, sizeof(*state));
    if (!blob || !model || !state || fread(blob, 1, (size_t)asset_len, asset) != (size_t)asset_len)
        fail("asset allocation/read", 0);
    if (fclose(asset) != 0 || !e_model_load(model, blob, (size_t)asset_len)) fail("asset parse", 0);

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
    if (fgets(line, sizeof(line), expected)) fail("extra expected rows", 128);
    if (fclose(expected) != 0) fail("close expected rows", 128);
    printf("Monad 128-token host oracle exact: %ld B pack, prompt=%u, rows=128\n",
           asset_len, prompt_len);
    free(state);
    free(model);
    free(blob);
    return 0;
}
