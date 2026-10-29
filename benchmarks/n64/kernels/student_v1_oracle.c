/* HOST: separately written scalar oracle for Student v1 primitive fixtures. */
#include "student_v1_oracle.h"
#include <math.h>

static int32_t oracle_round_even(float x) {
    double d = (double)x;
    double lo = floor(d);
    double fraction = d - lo;
    int32_t base = (int32_t)lo;
    if (fraction > 0.5 || (fraction == 0.5 && (base % 2) != 0)) base++;
    return base;
}

bool oracle_quantize_act(const float *x, unsigned cols, int16_t *act,
                         int32_t *sums, float *scale_out) {
    if (x == NULL || act == NULL || sums == NULL || scale_out == NULL || cols == 0)
        return false;
    float peak = 1.0e-8f;
    for (unsigned i = 0; i < cols; ++i) {
        if (!isfinite(x[i])) return false;
        float magnitude = fabsf(x[i]);
        if (magnitude > peak) peak = magnitude;
    }
    volatile float scale = peak / 8191.0f;
    volatile float reciprocal = 1.0f / scale;
    *scale_out = scale;
    unsigned groups = (cols + 63u) / 64u;
    for (unsigned g = 0; g < groups; ++g) {
        unsigned start = g * 64u;
        unsigned width = cols - start < 64u ? cols - start : 64u;
        int32_t sum = 0;
        for (unsigned j = 0; j < width; ++j) {
            volatile float scaled = x[start + j] * reciprocal;
            int32_t code = oracle_round_even(scaled);
            if (code > 8191) code = 8191;
            if (code < -8191) code = -8191;
            act[start + j] = (int16_t)code;
            sum += code;
        }
        for (unsigned j = width; j < 64u; ++j) act[start + j] = 0;
        sums[g] = sum;
    }
    return true;
}

static int oracle_code(const t64_mat *m, unsigned row, unsigned col) {
    unsigned groups = (m->cols + 63u) / 64u;
    size_t tile = (size_t)(col / 64u) * (m->rows / 8u) + row / 8u;
    size_t byte = tile * 256u + ((col % 64u) / 4u) * 16u + (row % 8u) * 2u;
    if (groups == 0) return 0;
    unsigned short word = (unsigned short)(((unsigned)m->codes[byte] << 8) |
                                           (unsigned)m->codes[byte + 1u]);
    unsigned encoded = (word >> (4u * (col % 4u))) & 15u;
    return (int)encoded - 8;
}

bool oracle_gemv_q6(const t64_mat *mat, const int16_t *act, int32_t *scores) {
    if (mat == NULL || act == NULL || scores == NULL || mat->codes == NULL
            || mat->scales == NULL || mat->rows == 0 || mat->rows % 8u != 0
            || mat->cols == 0) return false;
    unsigned groups = (mat->cols + 63u) / 64u;
    for (unsigned r = 0; r < mat->rows; ++r) {
        int64_t total = 0;
        for (unsigned g = 0; g < groups; ++g) {
            unsigned start = g * 64u;
            unsigned count = mat->cols - start < 64u ? mat->cols - start : 64u;
            int32_t dot = 0;
            for (unsigned j = 0; j < count; ++j)
                dot += oracle_code(mat, r, start + j) * (int32_t)act[start + j];
            size_t scale_index = (size_t)g * (mat->rows / 8u) + r / 8u;
            size_t scale_byte = scale_index * 2u;
            unsigned scale = ((unsigned)mat->scales[scale_byte] << 8)
                           | (unsigned)mat->scales[scale_byte + 1u];
            if (scale > 32767u) return false;
            int64_t product = (int64_t)dot * scale;
            int64_t quotient = product / 512;
            int64_t remainder = product % 512;
            if (remainder < 0) quotient--;
            total += quotient;
        }
        if (total < INT32_MIN || total > INT32_MAX) return false;
        scores[r] = (int32_t)total;
    }
    return true;
}

bool oracle_q6_epilogue(int32_t q6, float activation_scale, float *out) {
    if (out == NULL || !isfinite(activation_scale) || activation_scale <= 0.0f)
        return false;
    volatile float multiplier = activation_scale / 64.0f;
    volatile float answer = (float)q6 * multiplier;
    if (!isfinite(answer)) return false;
    *out = answer == 0.0f ? 0.0f : answer;
    return true;
}

bool oracle_router_logits(const float *input, const float *weights,
                          unsigned experts, unsigned width, float *logits) {
    if (input == NULL || weights == NULL || logits == NULL || experts == 0 || width == 0)
        return false;
    for (unsigned i = 0; i < width; ++i)
        if (!isfinite(input[i])) return false;
    for (unsigned e = 0; e < experts; ++e) {
        float dot = 0.0f;
        for (unsigned j = 0; j < width; ++j) {
            float weight = weights[(size_t)e * width + j];
            if (!isfinite(weight)) return false;
            volatile float term = input[j] * weight;
            volatile float next = dot + term;
            dot = next;
        }
        if (!isfinite(dot)) return false;
        logits[e] = dot == 0.0f ? 0.0f : dot;
    }
    return true;
}

bool oracle_router_softmax(const float *logits, unsigned experts,
                           float *probabilities, uint32_t *best,
                           float *raw_gate) {
    if (logits == NULL || probabilities == NULL || best == NULL || raw_gate == NULL
            || experts == 0 || !isfinite(logits[0])) return false;
    float high = logits[0];
    uint32_t selected = 0;
    for (unsigned i = 1; i < experts; ++i) {
        if (!isfinite(logits[i])) return false;
        if (logits[i] > high) {
            high = logits[i];
            selected = i;
        }
    }
    float denom = 0.0f;
    for (unsigned i = 0; i < experts; ++i) {
        volatile float delta = logits[i] - high;
        volatile double wide_term = exp((double)delta);
        volatile float rounded_term = (float)wide_term;
        probabilities[i] = rounded_term == 0.0f ? 0.0f : rounded_term;
        volatile float next = denom + probabilities[i];
        denom = next;
    }
    if (!isfinite(denom) || denom <= 0.0f) return false;
    for (unsigned i = 0; i < experts; ++i) {
        volatile float normalized = probabilities[i] / denom;
        probabilities[i] = normalized == 0.0f ? 0.0f : normalized;
    }
    *best = selected;
    *raw_gate = probabilities[selected];
    return true;
}
