#include "attention_ref.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static size_t k_index(int token, int dim) {
    return (((size_t)(token >> 3) * RA_HEAD_DIM + (size_t)dim) * 8u) +
           (size_t)(token & 7);
}

static int test_alignment_and_query_quantization(void) {
    ra_workspace workspace;
    float q[RA_QUERY_HEADS * RA_HEAD_DIM];
    memset(&workspace, 0, sizeof(workspace));
    memset(q, 0, sizeof(q));
    q[0] = 1.0f;
    q[1] = -1.0f;
    q[2] = 0.5f;

    CHECK(((uintptr_t)&workspace % 16u) == 0u);
    CHECK(((uintptr_t)workspace.q_codes % 16u) == 0u);
    CHECK(((uintptr_t)workspace.q_scales % 16u) == 0u);
    CHECK(((uintptr_t)workspace.score_dots % 16u) == 0u);
    CHECK(((uintptr_t)workspace.weight_codes % 16u) == 0u);
    CHECK(((uintptr_t)workspace.weight_scales % 16u) == 0u);
    CHECK(((uintptr_t)workspace.value_dots % 16u) == 0u);
    CHECK(ra_prepare_queries(q, &workspace));
    CHECK(workspace.q_codes[0] == 8191);
    CHECK(workspace.q_codes[1] == -8191);
    CHECK(workspace.q_codes[2] == 4096);
    CHECK(workspace.q_scales[0] == 1.0f / 8191.0f);
    CHECK(workspace.q_scales[1] == 1.0e-8f / 8191.0f);

    q[17] = NAN;
    CHECK(!ra_prepare_queries(q, &workspace));
    return 0;
}

static int test_packed_key_dot(void) {
    int8_t packed_k[RA_K_BANK_BYTES];
    int16_t q_codes[RA_HEAD_DIM];
    int32_t dots[RA_CONTEXT];
    memset(packed_k, -128, sizeof(packed_k));
    for (int d = 0; d < RA_HEAD_DIM; ++d) {
        q_codes[d] = 8191;
    }
    CHECK(ra_key_cpu(packed_k, q_codes, dots));
    const int32_t negative_extreme = (int32_t)(-128LL * 8191LL * RA_HEAD_DIM);
    for (int token = 0; token < RA_CONTEXT; ++token) {
        CHECK(dots[token] == negative_extreme);
    }

    for (int d = 0; d < RA_HEAD_DIM; ++d) {
        q_codes[d] = -8191;
    }
    CHECK(ra_key_cpu(packed_k, q_codes, dots));
    for (int token = 0; token < RA_CONTEXT; ++token) {
        CHECK(dots[token] == -negative_extreme);
    }

    memset(packed_k, 0, sizeof(packed_k));
    memset(q_codes, 0, sizeof(q_codes));
    q_codes[3] = 7;
    packed_k[k_index(10, 3)] = 2;
    CHECK(ra_key_cpu(packed_k, q_codes, dots));
    for (int token = 0; token < RA_CONTEXT; ++token) {
        CHECK(dots[token] == (token == 10 ? 14 : 0));
    }
    return 0;
}

static int test_query_quantization_bound(void) {
    ra_workspace workspace;
    float q[RA_QUERY_HEADS * RA_HEAD_DIM];
    int8_t packed_k[RA_K_BANK_BYTES];
    int32_t dots[RA_CONTEXT];
    double ideal = 0.0;
    double sum_abs_k = 0.0;
    memset(q, 0, sizeof(q));
    memset(packed_k, 0, sizeof(packed_k));
    for (int d = 0; d < RA_HEAD_DIM; ++d) {
        q[d] = (float)((d % 17) - 8) * 0.137f;
        packed_k[k_index(0, d)] = (int8_t)((d % 3) == 0 ? -128 :
                                               (d % 3) == 1 ? 127 : -7);
        ideal += (double)q[d] * packed_k[k_index(0, d)];
        sum_abs_k += fabs((double)packed_k[k_index(0, d)]);
    }
    CHECK(ra_prepare_queries(q, &workspace));
    CHECK(ra_key_cpu(packed_k, workspace.q_codes, dots));
    const double reconstructed = (double)dots[0] * workspace.q_scales[0];
    const double error = fabs(reconstructed - ideal);
    const double bound = (double)workspace.q_scales[0] * 0.5005 * sum_abs_k + 1.0e-5;
    CHECK(error <= bound);
    return 0;
}

static int test_softmax_gqa_and_value_bound(void) {
    ra_workspace workspace;
    float ks[RA_KV_HEADS * RA_CONTEXT];
    float vs[RA_KV_HEADS * RA_CONTEXT];
    int8_t packed_v[RA_V_BANK_BYTES];
    int32_t value_dots[RA_HEAD_DIM];
    memset(&workspace, 0, sizeof(workspace));
    for (int h = 0; h < RA_QUERY_HEADS; ++h) {
        workspace.q_scales[h] = 1.0f;
        for (int p = 0; p < RA_CONTEXT; ++p) {
            workspace.score_dots[h * RA_CONTEXT + p] = 0;
        }
    }
    for (int kvh = 0; kvh < RA_KV_HEADS; ++kvh) {
        for (int p = 0; p < RA_CONTEXT; ++p) {
            const int index = kvh * RA_CONTEXT + p;
            ks[index] = 1.0f;
            vs[index] = (float)(p + 1) * (kvh == 0 ? 1.0f : 2.0f);
        }
    }
    CHECK(ra_softmax_weights(ks, vs, &workspace));
    for (int h = 0; h < 4; ++h) {
        CHECK(workspace.weight_scales[h] == workspace.weight_scales[0]);
        for (int p = 0; p < RA_CONTEXT; ++p) {
            CHECK(workspace.weight_codes[h * RA_CONTEXT + p] ==
                  workspace.weight_codes[p]);
        }
    }
    for (int h = 4; h < 8; ++h) {
        CHECK(workspace.weight_scales[h] == workspace.weight_scales[4]);
        for (int p = 0; p < RA_CONTEXT; ++p) {
            CHECK(workspace.weight_codes[h * RA_CONTEXT + p] ==
                  workspace.weight_codes[4 * RA_CONTEXT + p]);
        }
    }
    CHECK(fabsf(workspace.weight_scales[4] - 2.0f * workspace.weight_scales[0]) <
          1.0e-12f);
    CHECK(workspace.weight_codes[0] < workspace.weight_codes[RA_CONTEXT - 1]);
    CHECK(workspace.weight_codes[RA_CONTEXT - 1] == 32767);

    for (int p = 0; p < RA_CONTEXT; ++p) {
        for (int d = 0; d < RA_HEAD_DIM; ++d) {
            packed_v[p * RA_HEAD_DIM + d] = (int8_t)(((p + d) % 5) - 2);
        }
    }
    CHECK(ra_value_cpu(packed_v, workspace.weight_codes, value_dots));
    for (int d = 0; d < RA_HEAD_DIM; ++d) {
        double ideal = 0.0;
        double sum_abs_v = 0.0;
        for (int p = 0; p < RA_CONTEXT; ++p) {
            const double weight = (double)(p + 1) / 128.0;
            const int value = packed_v[p * RA_HEAD_DIM + d];
            ideal += weight * value;
            sum_abs_v += fabs((double)value);
        }
        const double reconstructed = (double)value_dots[d] * workspace.weight_scales[0];
        const double bound = (double)workspace.weight_scales[0] * 0.5005 * sum_abs_v + 1.0e-8;
        CHECK(fabs(reconstructed - ideal) <= bound);
    }

    for (int h = 0; h < RA_QUERY_HEADS; ++h) {
        for (int p = 0; p < RA_CONTEXT; ++p) {
            workspace.score_dots[h * RA_CONTEXT + p] = 0;
        }
    }
    for (int p = 0; p < RA_CONTEXT; ++p) {
        vs[p] = 1.0f;
        vs[RA_CONTEXT + p] = 1.0f;
    }
    CHECK(ra_softmax_weights(ks, vs, &workspace));
    for (int p = 0; p < RA_CONTEXT; ++p) {
        CHECK(workspace.weight_codes[p] == 32767);
    }

    workspace.score_dots[0] = 1200;
    CHECK(ra_softmax_weights(ks, vs, &workspace));
    CHECK(workspace.weight_codes[0] == 32767);
    for (int p = 1; p < RA_CONTEXT; ++p) {
        CHECK(workspace.weight_codes[p] == 0);
    }
    return 0;
}

static int test_invalid_scales_and_full_path(void) {
    ra_workspace workspace;
    float q[RA_QUERY_HEADS * RA_HEAD_DIM];
    int8_t packed_k[RA_KV_HEADS * RA_K_BANK_BYTES];
    int8_t packed_v[RA_KV_HEADS * RA_V_BANK_BYTES];
    float ks[RA_KV_HEADS * RA_CONTEXT];
    float vs[RA_KV_HEADS * RA_CONTEXT];
    float out[RA_QUERY_HEADS * RA_HEAD_DIM];
    memset(&workspace, 0, sizeof(workspace));
    memset(q, 0, sizeof(q));
    memset(packed_k, 0, sizeof(packed_k));
    memset(packed_v, 0, sizeof(packed_v));
    for (int i = 0; i < RA_KV_HEADS * RA_CONTEXT; ++i) {
        ks[i] = 1.0f;
        vs[i] = 1.0f;
    }
    ks[RA_CONTEXT + 3] = -1.0f;
    CHECK(ra_prepare_queries(q, &workspace));
    CHECK(!ra_softmax_weights(ks, vs, &workspace));

    ks[RA_CONTEXT + 3] = INFINITY;
    CHECK(!ra_softmax_weights(ks, vs, &workspace));
    ks[RA_CONTEXT + 3] = 1.0f;
    CHECK(ra_attention_cpu(q, packed_k, packed_v, ks, vs, out, &workspace));
    for (int i = 0; i < RA_QUERY_HEADS * RA_HEAD_DIM; ++i) {
        CHECK(isfinite(out[i]));
        CHECK(out[i] == 0.0f);
    }
    workspace.weight_scales[0] = NAN;
    CHECK(!ra_finish(&workspace, out));
    CHECK(!ra_attention_cpu(NULL, packed_k, packed_v, ks, vs, out, &workspace));
    return 0;
}

int main(void) {
    CHECK(test_alignment_and_query_quantization() == 0);
    CHECK(test_packed_key_dot() == 0);
    CHECK(test_query_quantization_bound() == 0);
    CHECK(test_softmax_gqa_and_value_bound() == 0);
    CHECK(test_invalid_scales_and_full_path() == 0);
    puts("attention_ref: all checks passed");
    return 0;
}
