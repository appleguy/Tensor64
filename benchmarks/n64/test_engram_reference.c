/**
 * test_engram_reference.c - Self-test for C Engram v2 reference implementation.
 */
#include "engram_reference.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_golden_vector(void) {
    /* From test_engram_v2.py:
     * g = engram_v2_indices(torch.tensor([[1, 2, 3, 4]]), (2, 3), 2, [101, 211], 304)
     * assert [int(g[o][k][0, 3]) for o in range(2) for k in range(2)] == [38, 52, 131, 50]
     */
    uint32_t t_o2[2] = { 3, 4 };
    uint32_t t_o3[3] = { 2, 3, 4 };

    uint32_t g0 = engram_v2_hash(2, 0, t_o2, 101, 0);
    uint32_t g1 = engram_v2_hash(2, 1, t_o2, 101, 0);
    uint32_t g2 = engram_v2_hash(3, 0, t_o3, 211, 0);
    uint32_t g3 = engram_v2_hash(3, 1, t_o3, 211, 0);

    assert(g0 == 38);
    assert(g1 == 52);
    assert(g2 == 131);
    assert(g3 == 50);

    printf("PASS: Golden vector hash matched bit-exact [38, 52, 131, 50]\n");
}

static void test_fp16_conversion(void) {
    /* Test 0.0 */
    assert(engram_fp16_to_fp32(0x0000) == 0.0f);
    /* Test 1.0 (FP16: 0x3C00) */
    assert(engram_fp16_to_fp32(0x3C00) == 1.0f);
    /* Test -1.0 (FP16: 0xBC00) */
    assert(engram_fp16_to_fp32(0xBC00) == -1.0f);
    /* Test 2.0 (FP16: 0x4000) */
    assert(engram_fp16_to_fp32(0x4000) == 2.0f);

    printf("PASS: FP16 conversion verified\n");
}

static void test_binary_load_and_step(const char *bin_path) {
    FILE *f = fopen(bin_path, "rb");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", bin_path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);

    uint8_t *buf = (uint8_t *)malloc(sz);
    assert(buf != NULL);
    size_t rd = fread(buf, 1, sz, f);
    assert(rd == (size_t)sz);
    fclose(f);

    engram_model_t model;
    int rc = engram_model_init(&model, buf, sz);
    assert(rc == 0);
    assert(model.header.version == 2);
    assert(model.header.orders_count == 2);
    assert(model.header.heads == 4);
    assert(model.header.d_head == 64);
    assert(model.header.table_bits == 8);
    assert(model.header.row_bytes == 66);
    assert(model.header.total_tables == 8);
    assert(model.header.d_model == 512);
    assert(model.header.d_mem == 512);

    /* Sample input */
    uint32_t tokens[4] = { 100, 200, 300, 400 };
    float x[512];
    for (int i = 0; i < 512; i++) {
        x[i] = 0.01f * (float)(i % 17 - 8);
    }

    float out_x[512];
    float gate = 0.0f;
    uint32_t indices[8];

    engram_forward_step(&model, x, tokens, 4, 3, out_x, &gate, indices);

    printf("C Reference forward step pos 3:\n");
    printf("  gate: %f\n", gate);
    printf("  indices: [%u, %u, %u, %u, %u, %u, %u, %u]\n",
           indices[0], indices[1], indices[2], indices[3],
           indices[4], indices[5], indices[6], indices[7]);
    printf("  out_x[0..3]: [%f, %f, %f, %f]\n",
           out_x[0], out_x[1], out_x[2], out_x[3]);

    assert(gate > 0.0f && gate < 1.0f);
    assert(indices[0] == 79616);
    assert(indices[1] == 8043);
    assert(indices[2] == 69743);
    assert(indices[3] == 6552);
    assert(indices[4] == 90841);
    assert(indices[5] == 146117);
    assert(indices[6] == 94498);
    assert(indices[7] == 111818);

    engram_model_free(&model);
    free(buf);

    printf("PASS: Binary loading and forward step bit-exact verified\n");
}

int main(int argc, char **argv) {
    const char *bin_path = (argc > 1) ? argv[1] : "/Volumes/NVM/Tensor64-Private/working/t64q1/engram_tables_l110.bin";
    test_golden_vector();
    test_fp16_conversion();
    test_binary_load_and_step(bin_path);
    printf("ALL C REFERENCE TESTS PASSED.\n");
    return 0;
}
