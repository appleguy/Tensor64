#include "t64_kernels.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t lcg_state = 0x12345678;
static uint32_t lcg_next(void) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state >> 8;
}

static float lcg_float(float min_val, float max_val) {
    float u = (float)(lcg_next() % 65536u) / 65536.0f;
    return min_val + u * (max_val - min_val);
}

/* Test 1: Norm + Quant */
static void test_norm_quant(void) {
    printf("Testing Kernel 2: Fused RMSNorm + Quant... ");
    enum { D = 512 };
    float x[D], gamma[D], y_ref[D], y_fused[D];
    int16_t act_ref[D], act_fused[D];
    int32_t sums_ref[D / 64], sums_fused[D / 64];

    for (int i = 0; i < D; i++) {
        x[i] = lcg_float(-3.0f, 3.0f);
        gamma[i] = lcg_float(0.5f, 1.5f);
    }

    /* Reference: two separate calls */
    t64_rmsnorm(x, gamma, D, y_ref);
    t64_quant q_ref = {act_ref, sums_ref, 0.0f, D};
    assert(t64_quantize_act(y_ref, D, &q_ref));

    /* Fused */
    t64_quant q_fused = {act_fused, sums_fused, 0.0f, D};
    assert(t64_norm_quant(x, gamma, D, &q_fused, y_fused));

    assert(fabsf(q_ref.scale - q_fused.scale) < 1e-7f);
    for (int i = 0; i < D; i++) {
        assert(act_ref[i] == act_fused[i]);
        assert(fabsf(y_ref[i] - y_fused[i]) < 1e-6f);
    }
    for (int g = 0; g < D / 64; g++) {
        assert(sums_ref[g] == sums_fused[g]);
    }

    float y_eps[D], rms_eps[D], rms_ref[D];
    int16_t act_eps[D];
    int32_t sums_eps[D / 64];
    t64_quant q_eps = {act_eps, sums_eps, 0.0f, D};
    float sum = 0.0f;
    for (unsigned i = 0; i < D; i++) sum = sum + x[i] * x[i];
    float inverse = 1.0f / sqrtf(sum / (float)D + 1e-5f);
    for (unsigned i = 0; i < D; i++) rms_ref[i] = (x[i] * inverse) * gamma[i];
    t64_rmsnorm_eps(x, gamma, D, 1e-5f, rms_eps);
    assert(memcmp(rms_eps, rms_ref, sizeof(rms_ref)) == 0);
    assert(t64_norm_quant_eps(x, gamma, D, 1e-5f, &q_eps, y_eps));
    assert(memcmp(y_eps, rms_ref, sizeof(rms_ref)) == 0);
    assert(!t64_norm_quant_eps(x, gamma, D, 0.0f, &q_eps, y_eps));
    printf("PASSED\n");
}

/* Test 2: SwiGLU & Vec Add */
static void test_swiglu(void) {
    printf("Testing Kernel 3: SwiGLU & Vec Add... ");
    enum { F = 1024 };
    float gate[F], up[F], ff[F], x[F], down[F], x_orig[F];

    for (int i = 0; i < F; i++) {
        gate[i] = lcg_float(-5.0f, 5.0f);
        up[i] = lcg_float(-2.0f, 2.0f);
        x[i] = lcg_float(-1.0f, 1.0f);
        down[i] = lcg_float(-1.0f, 1.0f);
        x_orig[i] = x[i];
    }

    t64_swiglu(gate, up, F, ff);
    for (int i = 0; i < F; i++) {
        float g = gate[i];
        float na = -g;
        if (na > 87.0f) na = 87.0f;
        float e = t64_expf(na);
        float expected = (g / (1.0f + e)) * up[i];
        assert(fabsf(ff[i] - expected) < 1e-6f);
    }

    t64_vec_add(x, down, F);
    for (int i = 0; i < F; i++) {
        assert(fabsf(x[i] - (x_orig[i] + down[i])) < 1e-6f);
    }
    printf("PASSED\n");
}

/* Test 3: RoPE */
static void test_rope(void) {
    printf("Testing Kernel 4: RoPE... ");
    enum { HEADS = 8, HD = 64 };
    float x[HEADS * HD], x_copy[HEADS * HD];
    float cos_table[128][32], sin_table[128][32];

    for (int p = 0; p < 128; p++) {
        for (int j = 0; j < 32; j++) {
            cos_table[p][j] = cosf((float)(p * (j + 1)) * 0.01f);
            sin_table[p][j] = sinf((float)(p * (j + 1)) * 0.01f);
        }
    }
    for (int i = 0; i < HEADS * HD; i++) {
        x[i] = lcg_float(-2.0f, 2.0f);
        x_copy[i] = x[i];
    }

    unsigned test_pos = 17;
    t64_rope(x, HEADS, test_pos, (const float (*)[32])cos_table, (const float (*)[32])sin_table);

    for (unsigned h = 0; h < HEADS; h++) {
        for (unsigned j = 0; j < 32; j++) {
            float a = x_copy[h * 64 + j];
            float b = x_copy[h * 64 + j + 32];
            float c = cos_table[test_pos][j];
            float sn = sin_table[test_pos][j];
            float exp_a = a * c - b * sn;
            float exp_b = b * c + a * sn;
            assert(fabsf(x[h * 64 + j] - exp_a) < 1e-6f);
            assert(fabsf(x[h * 64 + j + 32] - exp_b) < 1e-6f);
        }
    }

    enum { LONG_CTX = 2048 };
    float *long_cos = malloc((size_t)LONG_CTX * 32 * sizeof(float));
    float *long_sin = malloc((size_t)LONG_CTX * 32 * sizeof(float));
    assert(long_cos != NULL && long_sin != NULL);
    assert(t64_rope_build_table(long_cos, long_sin, LONG_CTX, 10000.0f));
    const unsigned positions[] = {0, 127, 128, LONG_CTX - 1};
    for (unsigned p = 0; p < sizeof(positions) / sizeof(positions[0]); p++) {
        unsigned pos = positions[p];
        for (unsigned j = 0; j < 32; j++) {
            float inv = 1.0f / powf(10000.0f, (float)(2 * j) / (float)64);
            float angle = (float)pos * inv;
            float expected_cos = cosf(angle), expected_sin = sinf(angle);
            if (long_cos[(size_t)pos * 32 + j] != expected_cos ||
                long_sin[(size_t)pos * 32 + j] != expected_sin)
                fprintf(stderr, "RoPE table mismatch p=%u j=%u got=%a,%a expected=%a,%a\n",
                        pos, j, long_cos[(size_t)pos * 32 + j],
                        long_sin[(size_t)pos * 32 + j], expected_cos, expected_sin);
            assert(long_cos[(size_t)pos * 32 + j] == expected_cos);
            assert(long_sin[(size_t)pos * 32 + j] == expected_sin);
        }
    }
    assert(!t64_rope_build_table(long_cos, long_sin, LONG_CTX, 0.0f));
    free(long_cos);
    free(long_sin);
    printf("PASSED\n");
}

/* Test 4: KV Store */
static void test_kv_store(void) {
    printf("Testing Kernel 7: INT8 KV Store... ");
    enum { KV_HEADS = 2, HD = 64, CTX = 128 };
    float k[KV_HEADS * HD], v[KV_HEADS * HD];
    int8_t kc[KV_HEADS * CTX * HD];
    int8_t vc[KV_HEADS * CTX * HD];
    float ks[KV_HEADS * CTX];
    float vs[KV_HEADS * CTX];

    memset(kc, 0, sizeof(kc));
    memset(vc, 0, sizeof(vc));

    for (int i = 0; i < KV_HEADS * HD; i++) {
        k[i] = lcg_float(-4.0f, 4.0f);
        v[i] = lcg_float(-4.0f, 4.0f);
    }

    unsigned test_pos = 42;
    t64_kv_store(k, v, KV_HEADS, HD, test_pos, kc, ks, vc, vs);

    for (unsigned h = 0; h < KV_HEADS; h++) {
        float km = 1e-8f, vm = 1e-8f;
        for (unsigned d = 0; d < HD; d++) {
            if (fabsf(k[h * HD + d]) > km) km = fabsf(k[h * HD + d]);
            if (fabsf(v[h * HD + d]) > vm) vm = fabsf(v[h * HD + d]);
        }
        float exp_ks = km / 127.0f;
        float exp_vs = vm / 127.0f;
        assert(fabsf(ks[h * CTX + test_pos] - exp_ks) < 1e-7f);
        assert(fabsf(vs[h * CTX + test_pos] - exp_vs) < 1e-7f);

        int8_t *kc_h = kc + h * (CTX * HD);
        int8_t *vc_h = vc + h * (CTX * HD);
        size_t p_maj = (test_pos >> 3) * HD;
        unsigned p_min = test_pos & 7;

        for (unsigned d = 0; d < HD; d++) {
            long ek = lrintf(k[h * HD + d] / exp_ks);
            long ev = lrintf(v[h * HD + d] / exp_vs);
            if (ek > 127) ek = 127; if (ek < -127) ek = -127;
            if (ev > 127) ev = 127; if (ev < -127) ev = -127;
            assert(kc_h[(p_maj + d) * 8 + p_min] == (int8_t)ek);
            assert(vc_h[test_pos * HD + d] == (int8_t)ev);
        }
    }
    printf("PASSED\n");
}

/* Exercise the head boundary and both sides of the old 128-position limit. */
static void test_kv_store_context(void) {
    enum { H = 2, D = 64, C = 256 };
    float k[H * D], v[H * D], ks[H * C], vs[H * C];
    int8_t kc[H * C * D], vc[H * C * D];
    memset(kc, 0, sizeof(kc)); memset(vc, 0, sizeof(vc));
    memset(ks, 0, sizeof(ks)); memset(vs, 0, sizeof(vs));
    for (unsigned d = 0; d < D; d++) {
        k[d] = 1; k[D + d] = -2; v[d] = -3; v[D + d] = 4;
    }
    const unsigned positions[] = {0, 127, 128, 255};
    for (unsigned i = 0; i < sizeof(positions) / sizeof(positions[0]); i++) {
        unsigned p = positions[i];
        assert(t64_kv_store_ctx(k, v, H, D, C, p, kc, ks, vc, vs));
        for (unsigned h = 0; h < H; h++) {
            assert(ks[h * C + p] == (h ? 2.0f : 1.0f) / 127.0f);
            assert(vs[h * C + p] == (h ? 4.0f : 3.0f) / 127.0f);
            for (unsigned d = 0; d < D; d++) {
                assert(kc[h * C * D + ((p / 8) * D + d) * 8 + p % 8] == (h ? -127 : 127));
                assert(vc[h * C * D + p * D + d] == (h ? 127 : -127));
            }
        }
    }
    assert(!t64_kv_store_ctx(k, v, H, D, C, C, kc, ks, vc, vs));
    assert(!t64_kv_store_ctx(k, v, H, D, 129, 0, kc, ks, vc, vs));
    assert(!t64_kv_store_ctx(k, v, H, D, 0, 0, kc, ks, vc, vs));
}

/* Test 5: GEMV and Head Argmax */
static void test_gemv_and_head(void) {
    printf("Testing Kernels 1 & 6: GEMV i4 and Head Argmax... ");
    enum { ROWS = 128, COLS = 512 };
    /* Allocate synthetic tiled codes and scales */
    size_t code_bytes = (size_t)ROWS * COLS / 2;
    size_t scale_bytes = (size_t)(ROWS / 8) * (COLS / 64) * 2;
    uint8_t *codes = malloc(code_bytes);
    uint8_t *scales = malloc(scale_bytes);

    for (size_t i = 0; i < code_bytes; i++) codes[i] = (uint8_t)lcg_next();
    for (size_t i = 0; i < scale_bytes; i += 2) {
        uint16_t s = (uint16_t)(1000 + (lcg_next() % 30000));
        scales[i] = (uint8_t)(s >> 8);
        scales[i + 1] = (uint8_t)s;
    }

    t64_mat mat = {ROWS, COLS, codes, scales};

    int16_t act[COLS];
    int32_t sums[COLS / 64];
    memset(sums, 0, sizeof(sums));
    for (int i = 0; i < COLS; i++) {
        act[i] = (int16_t)((int)(lcg_next() % 16383u) - 8191);
        sums[i / 64] += act[i];
    }
    t64_quant q = {act, sums, 0.05f, COLS};

    int32_t out_q6[ROWS];
    float out_f32[ROWS];
    assert(t64_gemv_i4_q6(&mat, &q, out_q6));
    assert(t64_gemv_i4_f32(&mat, &q, out_f32));

    float f = q.scale / 64.0f;
    for (int r = 0; r < ROWS; r++) {
        float expected = (float)out_q6[r] * f;
        assert(fabsf(out_f32[r] - expected) < 1e-5f);
    }

    /* Monad's matrix exponent must apply before each tile's Q6 floor. */
    int16_t exp_act[COLS];
    int32_t exp_sums[COLS / 64] = {0};
    for (unsigned i = 0; i < COLS; i++) {
        exp_act[i] = (int16_t)(act[i] / 2048);
        exp_sums[i / 64] += exp_act[i];
    }
    t64_quant exp_q = {exp_act, exp_sums, q.scale, COLS};
    for (unsigned exponent = 0; exponent <= 10; exponent++) {
        assert(t64_gemv_i4_q6_exp(&mat, &exp_q, exponent, out_q6));
        for (unsigned r = 0; r < ROWS; r++) {
            int64_t expected_q6 = 0;
            for (unsigned g = 0; g < COLS / 64; g++) {
                int32_t dot = 0;
                for (unsigned j = 0; j < 64; j++)
                    dot += t64_mat_get_code(&mat, r, g * 64 + j) * exp_act[g * 64 + j];
                unsigned scale = t64_mat_get_scale_q15(&mat, r, g);
                int64_t product = (int64_t)dot * scale;
                if (exponent <= 9) {
                    int64_t divisor = INT64_C(1) << (9 - exponent);
                    int64_t quotient = product / divisor;
                    if (product % divisor < 0) quotient--;
                    expected_q6 += quotient;
                } else {
                    expected_q6 += product * (INT64_C(1) << (exponent - 9));
                }
            }
            assert(expected_q6 == out_q6[r]);
        }
    }
    assert(t64_gemv_i4_q6_exp_checked(&mat, &q, 31, out_q6) == T64_STATUS_RANGE);
    assert(t64_gemv_i4_q6_exp(&mat, &q, 0, out_q6));

    /* Head argmax: verify integer argmax matches float argmax */
    float logits[ROWS];
    int best_float = t64_head_argmax(&mat, &q, logits, ROWS);
    int best_int = t64_head_argmax(&mat, &q, NULL, ROWS);
    assert(best_float == best_int);
    assert(best_float >= 0 && best_float < ROWS);

    free(codes);
    free(scales);
    printf("PASSED\n");
}

/* Test 6: GQA Attention */
static void test_attention(void) {
    printf("Testing Kernel 5: GQA Attention... ");
    enum { QH = 8, KVH = 2, HD = 64, CTX = 128 };
    t64_attn_config cfg = {QH, KVH, HD, CTX};
    float q[QH * HD];
    int8_t kc[KVH * CTX * HD];
    int8_t vc[KVH * CTX * HD];
    float ks[KVH * CTX];
    float vs[KVH * CTX];
    float out_a[QH * HD];

    for (int i = 0; i < QH * HD; i++) q[i] = lcg_float(-3.0f, 3.0f);
    for (int i = 0; i < KVH * CTX * HD; i++) {
        kc[i] = (int8_t)((int)(lcg_next() % 255u) - 127);
        vc[i] = (int8_t)((int)(lcg_next() % 255u) - 127);
    }
    for (int i = 0; i < KVH * CTX; i++) {
        ks[i] = lcg_float(0.01f, 0.05f);
        vs[i] = lcg_float(0.01f, 0.05f);
    }

    unsigned test_pos = 10;
    assert(t64_attention_gqa(q, kc, ks, vc, vs, test_pos, &cfg, out_a));
    for (int i = 0; i < QH * HD; i++) {
        assert(isfinite(out_a[i]));
    }
    assert(t64_attention_gqa(q, kc, ks, vc, vs, CTX - 1, &cfg, out_a));
    assert(!t64_attention_gqa(q, kc, ks, vc, vs, CTX, &cfg, out_a));
    assert(!t64_attention_gqa(q, kc, ks, vc, vs, UINT32_MAX, &cfg, out_a));
    cfg.max_ctx = 256;
    assert(!t64_attention_gqa(q, kc, ks, vc, vs, 0, &cfg, out_a));
    assert(!t64_attention_gqa(q, kc, ks, vc, vs, 128, &cfg, out_a));
    printf("PASSED\n");
}

int main(void) {
    printf("=== Tensor64 Durable Kernel Library: Host Unit Tests ===\n");
    test_norm_quant();
    test_swiglu();
    test_rope();
    test_kv_store();
    test_kv_store_context();
    test_gemv_and_head();
    test_attention();
    printf("All host unit tests PASSED successfully!\n");
    return 0;
}
