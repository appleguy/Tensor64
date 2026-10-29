/* HOST: first bit-exact primitive parity gate for the Student v1 interpreter. */
#include "student_v1_oracle.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t fbits(float x) {
    union { float f; uint32_t u; } value = {x};
    return value.u;
}

static void set_code(uint8_t *codes, unsigned rows, unsigned row,
                     unsigned col, int signed_code) {
    size_t tile = (size_t)(col / 64u) * (rows / 8u) + row / 8u;
    size_t pos = tile * 256u + ((col % 64u) / 4u) * 16u + (row % 8u) * 2u;
    unsigned word = ((unsigned)codes[pos] << 8) | codes[pos + 1u];
    unsigned shift = 4u * (col % 4u);
    unsigned encoded = (unsigned)(signed_code + 8);
    word = (word & ~(15u << shift)) | (encoded << shift);
    codes[pos] = (uint8_t)(word >> 8);
    codes[pos + 1u] = (uint8_t)word;
}

static void set_scale(uint8_t *scales, unsigned rows, unsigned group,
                      unsigned row, unsigned value) {
    size_t index = (size_t)group * (rows / 8u) + row / 8u;
    scales[2u * index] = (uint8_t)(value >> 8);
    scales[2u * index + 1u] = (uint8_t)value;
}

static void test_rne_boundaries(void) {
    assert(t64_rne_f32_to_i32(2.5f) == 2);
    assert(t64_rne_f32_to_i32(3.5f) == 4);
    assert(t64_rne_f32_to_i32(-2.5f) == -2);
    assert(t64_rne_f32_to_i32(-3.5f) == -4);
}

static void test_activation_quantizer(void) {
    static const unsigned widths[] = {64, 128, 512, 640, 704, 80};
    for (unsigned wi = 0; wi < sizeof(widths) / sizeof(widths[0]); ++wi) {
        unsigned cols = widths[wi];
        unsigned padded = ((cols + 63u) / 64u) * 64u;
        float *x = (float *)calloc(cols, sizeof(*x));
        int16_t *got_act = (int16_t *)calloc(padded, sizeof(*got_act));
        int16_t *ref_act = (int16_t *)calloc(padded, sizeof(*ref_act));
        unsigned groups = padded / 64u;
        int32_t *got_sums = (int32_t *)calloc(groups, sizeof(*got_sums));
        int32_t *ref_sums = (int32_t *)calloc(groups, sizeof(*ref_sums));
        assert(x && got_act && ref_act && got_sums && ref_sums);
        x[0] = 0x1.c1f1c6p-11f;  /* binary32 reciprocal fixture peak */
        x[1] = 0x1.0fd430p-11f;  /* multiply gives 4948; division gives 4949 */
        x[2] = -0x1.c1f1c6p-12f;
        x[3] = 0x1.c1f1c6p-13f;
        x[4] = -0x1.c1f1c6p-13f;
        t64_quant quant = {got_act, got_sums, 0.0f, cols};
        assert(t64_quantize_act(x, cols, &quant));
        float ref_scale = 0.0f;
        assert(oracle_quantize_act(x, cols, ref_act, ref_sums, &ref_scale));
        assert(fbits(quant.scale) == fbits(ref_scale));
        assert(fbits(quant.scale) == 0x33e0ffebu);
        assert(got_act[0] == 8191 && got_act[1] == 4948);
        assert(got_act[2] == -4095 && got_act[3] == 2048 && got_act[4] == -2048);
        for (unsigned i = 0; i < padded; ++i) assert(got_act[i] == ref_act[i]);
        for (unsigned g = 0; g < groups; ++g) assert(got_sums[g] == ref_sums[g]);
        assert(got_sums[0] == 9044);
        for (unsigned g = 1; g < groups; ++g) assert(got_sums[g] == 0);
        free(x); free(got_act); free(ref_act); free(got_sums); free(ref_sums);
    }
    float bad = NAN;
    int16_t act[64]; int32_t sums[1];
    t64_quant q = {act, sums, 0.0f, 1};
    assert(!t64_quantize_act(&bad, 1, &q));
}

static void test_q6_and_epilogue(void) {
    enum { ROWS = 8, COLS = 64 };
    uint8_t codes[ROWS * COLS / 2];
    uint8_t scales[ROWS * 2];
    int16_t act[COLS];
    int32_t sums[1] = {8191};
    int32_t got[ROWS], expected[ROWS];
    float got_f[ROWS];
    float ref_f[ROWS];
    memset(codes, 0x88, sizeof(codes));
    memset(scales, 0, sizeof(scales));
    memset(act, 0, sizeof(act));
    set_code(codes, ROWS, 0, 0, 1);
    set_scale(scales, ROWS, 0, 0, 3277);
    act[0] = 8191;
    t64_mat mat = {ROWS, COLS, codes, scales};
    t64_quant quant = {act, sums, 1.0f, COLS};
    assert(t64_gemv_i4_q6_checked(&mat, &quant, got) == T64_STATUS_OK);
    assert(oracle_gemv_q6(&mat, act, expected));
    for (unsigned r = 0; r < ROWS; ++r) assert(got[r] == expected[r]);
    assert(got[0] == 52425); /* direct Q0.15 witness: 3277, never FP16 bridge 3276 */
    assert(t64_gemv_i4_f32(&mat, &quant, got_f));
    for (unsigned r = 0; r < ROWS; ++r) {
        assert(oracle_q6_epilogue(expected[r], quant.scale, &ref_f[r]));
        assert(fbits(got_f[r]) == fbits(ref_f[r]));
    }
    assert(fbits(got_f[0]) == 0x444cc900u);

    /* Negative product tests mathematical floor, not C truncation toward zero. */
    set_code(codes, ROWS, 0, 0, -1);
    set_scale(scales, ROWS, 0, 0, 32767);
    act[0] = 1;
    assert(t64_gemv_i4_q6_checked(&mat, &quant, got) == T64_STATUS_OK);
    assert(oracle_gemv_q6(&mat, act, expected));
    assert(got[0] == -64 && got[0] == expected[0]);
}

static void test_head_stages_and_errors(void) {
    enum { ROWS = 8, COLS = 64 };
    uint8_t codes[ROWS * COLS / 2];
    uint8_t scales[ROWS * 2];
    int16_t act[COLS];
    int32_t sums[1] = {8191};
    float stage_a[ROWS];
    float logits[ROWS];
    uint32_t token = UINT32_MAX;
    memset(codes, 0x88, sizeof(codes));
    memset(scales, 0, sizeof(scales));
    memset(act, 0, sizeof(act));
    for (unsigned r = 0; r < 2; ++r) {
        set_code(codes, ROWS, r, 0, 1);
        set_scale(scales, ROWS, 0, r, 32767);
    }
    act[0] = 8191;
    t64_mat mat = {ROWS, COLS, codes, scales};
    t64_quant quant = {act, sums, 1.0f, COLS};
    assert(t64_head_stage_a(&mat, &quant, stage_a, ROWS) == T64_STATUS_OK);
    assert(t64_head_stage_b(&mat, &quant, logits, ROWS, &token) == T64_STATUS_OK);
    assert(token == 0); /* integer tie, including materialized logits */
    assert(fbits(logits[0]) == fbits(logits[1]));
    int32_t ref_scores[ROWS];
    assert(oracle_gemv_q6(&mat, act, ref_scores));
    for (unsigned r = 0; r < ROWS; ++r) {
        float ref_logit;
        assert(oracle_q6_epilogue(ref_scores[r], quant.scale, &ref_logit));
        if (fbits(stage_a[r]) != fbits(ref_logit) || fbits(logits[r]) != fbits(ref_logit))
            fprintf(stderr, "head row %u: stageA=%08x logits=%08x oracle=%08x score=%d\n",
                    r, fbits(stage_a[r]), fbits(logits[r]), fbits(ref_logit), ref_scores[r]);
        assert(fbits(stage_a[r]) == fbits(ref_logit));
        assert(fbits(logits[r]) == fbits(ref_logit));
    }
    assert(t64_head_argmax(&mat, &quant, logits, ROWS) == 0);

    /* The adjacent Q6 values collapse to one FP32 value; the deployed head
     * stage still selects ID 1 from the integer score. */
    enum { COLLISION_COLS = 128 };
    uint8_t collision_codes[ROWS * COLLISION_COLS / 2];
    uint8_t collision_scales[2 * 2];
    int16_t collision_act[COLLISION_COLS];
    int32_t collision_sum[2] = {0, 0};
    float collision_logits[ROWS];
    int32_t collision_scores[ROWS];
    memset(collision_codes, 0x88, sizeof(collision_codes));
    memset(collision_scales, 0, sizeof(collision_scales));
    memset(collision_act, 0, sizeof(collision_act));
    for (unsigned c = 0; c < 64; ++c) {
        set_code(collision_codes, ROWS, 0, c, 7);
        set_code(collision_codes, ROWS, 1, c, 7);
        collision_act[c] = 8191;
    }
    collision_act[64] = 512;
    set_code(collision_codes, ROWS, 1, 64, 1);
    set_scale(collision_scales, ROWS, 0, 0, 32767);
    set_scale(collision_scales, ROWS, 1, 0, 1);
    t64_mat collision_mat = {ROWS, COLLISION_COLS, collision_codes, collision_scales};
    t64_quant collision_q = {collision_act, collision_sum, 1.0f, COLLISION_COLS};
    assert(oracle_gemv_q6(&collision_mat, collision_act, collision_scores));
    assert(collision_scores[0] == 234845184 && collision_scores[1] == 234845185);
    token = UINT32_MAX;
    assert(t64_head_stage_b(&collision_mat, &collision_q, collision_logits,
                            ROWS, &token) == T64_STATUS_OK);
    assert(token == 1);
    assert(fbits(collision_logits[0]) == 0x4a5ff740u);
    assert(fbits(collision_logits[1]) == fbits(collision_logits[0]));
    int32_t collision[2] = {234845184, 234845185};
    float left, right;
    assert(t64_q6_epilogue(collision[0], 1.0f, &left));
    assert(t64_q6_epilogue(collision[1], 1.0f, &right));
    assert(fbits(left) == 0x4a5ff740u && fbits(right) == fbits(left));
    assert(t64_argmax_q6(collision, 2) == 1);

    /* Ten maximal groups exceed int32; no token escapes on the error path. */
    enum { BIG_COLS = 640, GROUPS = 10 };
    uint8_t *big_codes = (uint8_t *)malloc(ROWS * BIG_COLS / 2);
    uint8_t *big_scales = (uint8_t *)calloc(GROUPS * (ROWS / 8), 2);
    int16_t *big_act = (int16_t *)malloc(BIG_COLS * sizeof(*big_act));
    assert(big_codes && big_scales && big_act);
    memset(big_codes, 0x88, ROWS * BIG_COLS / 2);
    for (unsigned c = 0; c < BIG_COLS; ++c) {
        set_code(big_codes, ROWS, 0, c, 7);
        big_act[c] = 8191;
    }
    for (unsigned g = 0; g < GROUPS; ++g) set_scale(big_scales, ROWS, g, 0, 32767);
    t64_mat big = {ROWS, BIG_COLS, big_codes, big_scales};
    t64_quant big_q = {big_act, NULL, 1.0f, BIG_COLS};
    token = UINT32_MAX;
    assert(t64_head_stage_b(&big, &big_q, NULL, ROWS, &token) == T64_STATUS_OVERFLOW);
    assert(token == UINT32_MAX);
    assert(t64_head_argmax(&big, &big_q, NULL, ROWS) == -1);
    free(big_codes); free(big_scales); free(big_act);
}

static void test_router(void) {
    const float input[2] = {1.0f, -2.0f};
    const float weights[6] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    float got_logits[3], ref_logits[3];
    float got_prob[3], ref_prob[3];
    uint32_t got_best = UINT32_MAX, ref_best = UINT32_MAX;
    float got_gate = 0.0f, ref_gate = 0.0f;
    assert(t64_router_logits(input, weights, 3, 2, got_logits) == T64_STATUS_OK);
    assert(oracle_router_logits(input, weights, 3, 2, ref_logits));
    for (unsigned i = 0; i < 3; ++i) assert(fbits(got_logits[i]) == fbits(ref_logits[i]));
    assert(fbits(got_logits[0]) == 0x00000000u);
    assert(fbits(got_logits[1]) == 0x3f800000u);
    assert(fbits(got_logits[2]) == 0xc0000000u);
    assert(t64_router_softmax(got_logits, 3, got_prob, &got_best, &got_gate) == T64_STATUS_OK);
    assert(oracle_router_softmax(ref_logits, 3, ref_prob, &ref_best, &ref_gate));
    for (unsigned i = 0; i < 3; ++i) assert(fbits(got_prob[i]) == fbits(ref_prob[i]));
    assert(got_best == ref_best && got_best == 1);
    assert(fbits(got_gate) == fbits(ref_gate));
    assert(fbits(got_prob[0]) == 0x3e84dcb9u);
    assert(fbits(got_prob[1]) == 0x3f349415u);
    assert(fbits(got_prob[2]) == 0x3d0fd8f8u);
    assert(strcmp(t64_math_version(), "student-v1-host-libm-expf-1") == 0);

    const float tied[3] = {0.0f, 0.0f, 0.0f};
    assert(t64_router_softmax(tied, 3, got_prob, &got_best, &got_gate) == T64_STATUS_OK);
    assert(got_best == 0);
    const float bad[3] = {0.0f, INFINITY, 1.0f};
    assert(t64_router_softmax(bad, 3, got_prob, &got_best, &got_gate) == T64_STATUS_NONFINITE);
    assert(got_best == UINT32_MAX);
}

int main(void) {
    test_rne_boundaries();
    test_activation_quantizer();
    test_q6_and_epilogue();
    test_head_stages_and_errors();
    test_router();
    puts("Student v1 numeric primitive tests passed.");
    return 0;
}
