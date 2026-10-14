#include "attention_ref.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>

static bool ra_positive_finite(float value) {
    return isfinite(value) && value > 0.0f;
}

/* Force each stated FP32 step to round before the next step. */
static float ra_add32(float a, float b) {
    volatile float result = a + b;
    return result;
}

static float ra_sub32(float a, float b) {
    volatile float result = a - b;
    return result;
}

static float ra_mul32(float a, float b) {
    volatile float result = a * b;
    return result;
}

static float ra_div32(float a, float b) {
    volatile float result = a / b;
    return result;
}

bool ra_prepare_queries(const float q[RA_QUERY_HEADS * RA_HEAD_DIM],
                        ra_workspace *workspace) {
    if (q == NULL || workspace == NULL) {
        return false;
    }

    for (int h = 0; h < RA_QUERY_HEADS; ++h) {
        float max_abs = 0.0f;
        const int base = h * RA_HEAD_DIM;
        for (int d = 0; d < RA_HEAD_DIM; ++d) {
            const float value = q[base + d];
            if (!isfinite(value)) {
                return false;
            }
            const float abs_value = fabsf(value);
            if (abs_value > max_abs) {
                max_abs = abs_value;
            }
        }

        if (max_abs < 1.0e-8f) {
            max_abs = 1.0e-8f;
        }
        const float scale = max_abs / 8191.0f;
        if (!ra_positive_finite(scale)) {
            return false;
        }
        workspace->q_scales[h] = scale;

        for (int d = 0; d < RA_HEAD_DIM; ++d) {
            const float scaled = ra_div32(q[base + d], scale);
            long code = lrintf(scaled);
            if (code > 8191) {
                code = 8191;
            } else if (code < -8191) {
                code = -8191;
            }
            workspace->q_codes[base + d] = (int16_t)code;
        }
    }
    return true;
}

bool ra_key_cpu(const int8_t *packed_k, const int16_t q_codes[RA_HEAD_DIM],
                int32_t out[RA_CONTEXT]) {
    if (packed_k == NULL || q_codes == NULL || out == NULL) {
        return false;
    }

    for (int token = 0; token < RA_CONTEXT; ++token) {
        int64_t sum = 0;
        const size_t position = (size_t)(token >> 3);
        const size_t lane = (size_t)(token & 7);
        for (int d = 0; d < RA_HEAD_DIM; ++d) {
            const size_t index = ((position * RA_HEAD_DIM) + (size_t)d) * 8u + lane;
            sum += (int64_t)packed_k[index] * (int64_t)q_codes[d];
        }
        if (sum < INT32_MIN || sum > INT32_MAX) {
            return false;
        }
        out[token] = (int32_t)sum;
    }
    return true;
}

bool ra_softmax_weights(const float *ks, const float *vs,
                        ra_workspace *workspace) {
    if (ks == NULL || vs == NULL || workspace == NULL) {
        return false;
    }

    for (int kvh = 0; kvh < RA_KV_HEADS; ++kvh) {
        for (int token = 0; token < RA_CONTEXT; ++token) {
            const size_t index = (size_t)kvh * RA_CONTEXT + (size_t)token;
            if (!ra_positive_finite(ks[index]) || !ra_positive_finite(vs[index])) {
                return false;
            }
        }
    }
    for (int h = 0; h < RA_QUERY_HEADS; ++h) {
        if (!ra_positive_finite(workspace->q_scales[h])) {
            return false;
        }
    }

    for (int h = 0; h < RA_QUERY_HEADS; ++h) {
        const int kvh = h / RA_HEADS_PER_KV;
        const int score_base = h * RA_CONTEXT;
        const int scale_base = kvh * RA_CONTEXT;
        float scores[RA_CONTEXT];
        float exps[RA_CONTEXT];
        float maximum = -FLT_MAX;

        for (int token = 0; token < RA_CONTEXT; ++token) {
            float score = ra_mul32((float)workspace->score_dots[score_base + token],
                                   workspace->q_scales[h]);
            score = ra_mul32(score, ks[scale_base + token]);
            score = ra_mul32(score, 0.125f);
            if (!isfinite(score)) {
                return false;
            }
            scores[token] = score;
            if (score > maximum) {
                maximum = score;
            }
        }

        float sum = 0.0f;
        for (int token = 0; token < RA_CONTEXT; ++token) {
            exps[token] = expf(ra_sub32(scores[token], maximum));
            if (!isfinite(exps[token]) || exps[token] < 0.0f) {
                return false;
            }
            sum = ra_add32(sum, exps[token]);
        }
        if (!ra_positive_finite(sum)) {
            return false;
        }

        float max_weight = 0.0f;
        for (int token = 0; token < RA_CONTEXT; ++token) {
            const float probability = ra_div32(exps[token], sum);
            const float weight = ra_mul32(probability, vs[scale_base + token]);
            if (!isfinite(weight) || weight < 0.0f) {
                return false;
            }
            if (weight > max_weight) {
                max_weight = weight;
            }
            exps[token] = weight;
        }

        float weight_scale = ra_div32(max_weight, 32767.0f);
        if (weight_scale < 1.0e-12f) {
            weight_scale = 1.0e-12f;
        }
        if (!ra_positive_finite(weight_scale)) {
            return false;
        }
        workspace->weight_scales[h] = weight_scale;

        for (int token = 0; token < RA_CONTEXT; ++token) {
            const float scaled = ra_div32(exps[token], weight_scale);
            if (!isfinite(scaled)) {
                return false;
            }
            long code = lrintf(scaled);
            if (code < 0) {
                code = 0;
            } else if (code > 32767) {
                code = 32767;
            }
            workspace->weight_codes[score_base + token] = (int16_t)code;
        }
    }
    return true;
}

bool ra_value_cpu(const int8_t *packed_v,
                  const int16_t weight_codes[RA_CONTEXT],
                  int32_t out[RA_HEAD_DIM]) {
    if (packed_v == NULL || weight_codes == NULL || out == NULL) {
        return false;
    }

    for (int d = 0; d < RA_HEAD_DIM; ++d) {
        int64_t sum = 0;
        for (int token = 0; token < RA_CONTEXT; ++token) {
            const size_t index = (size_t)token * RA_HEAD_DIM + (size_t)d;
            sum += (int64_t)packed_v[index] * (int64_t)weight_codes[token];
        }
        if (sum < INT32_MIN || sum > INT32_MAX) {
            return false;
        }
        out[d] = (int32_t)sum;
    }
    return true;
}

bool ra_finish(const ra_workspace *workspace,
               float out[RA_QUERY_HEADS * RA_HEAD_DIM]) {
    if (workspace == NULL || out == NULL) {
        return false;
    }
    for (int h = 0; h < RA_QUERY_HEADS; ++h) {
        if (!ra_positive_finite(workspace->weight_scales[h])) {
            return false;
        }
    }
    for (int h = 0; h < RA_QUERY_HEADS; ++h) {
        const int base = h * RA_HEAD_DIM;
        for (int d = 0; d < RA_HEAD_DIM; ++d) {
            const float value = ra_mul32((float)workspace->value_dots[base + d],
                                         workspace->weight_scales[h]);
            if (!isfinite(value)) {
                return false;
            }
            out[base + d] = value;
        }
    }
    return true;
}

bool ra_attention_cpu(const float q[RA_QUERY_HEADS * RA_HEAD_DIM],
                      const int8_t *packed_k_banks,
                      const int8_t *packed_v_banks,
                      const float *ks, const float *vs,
                      float out[RA_QUERY_HEADS * RA_HEAD_DIM],
                      ra_workspace *workspace) {
    if (q == NULL || packed_k_banks == NULL || packed_v_banks == NULL ||
        ks == NULL || vs == NULL || out == NULL || workspace == NULL) {
        return false;
    }
    if (!ra_prepare_queries(q, workspace)) {
        return false;
    }

    for (int h = 0; h < RA_QUERY_HEADS; ++h) {
        const int kvh = h / RA_HEADS_PER_KV;
        const int q_base = h * RA_HEAD_DIM;
        const int score_base = h * RA_CONTEXT;
        const size_t bank_base = (size_t)kvh * RA_K_BANK_BYTES;
        if (!ra_key_cpu(packed_k_banks + bank_base,
                        workspace->q_codes + q_base,
                        workspace->score_dots + score_base)) {
            return false;
        }
    }
    if (!ra_softmax_weights(ks, vs, workspace)) {
        return false;
    }
    for (int h = 0; h < RA_QUERY_HEADS; ++h) {
        const int kvh = h / RA_HEADS_PER_KV;
        const int score_base = h * RA_CONTEXT;
        const int value_base = h * RA_HEAD_DIM;
        const size_t bank_base = (size_t)kvh * RA_V_BANK_BYTES;
        if (!ra_value_cpu(packed_v_banks + bank_base,
                          workspace->weight_codes + score_base,
                          workspace->value_dots + value_base)) {
            return false;
        }
    }
    return ra_finish(workspace, out);
}
