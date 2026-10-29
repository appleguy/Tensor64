/* HOST: deterministic binary32 router primitives for the Student v1 oracle. */
#include "t64_kernels.h"
#include <math.h>

const char *t64_math_version(void) {
    return "student-v1-host-libm-expf-1";
}

t64_status t64_router_logits(const float *input, const float *weights,
                             unsigned experts, unsigned width, float *logits) {
    if (input == NULL || weights == NULL || logits == NULL || experts == 0 || width == 0)
        return T64_STATUS_ARGUMENT;
    for (unsigned i = 0; i < width; i++)
        if (!isfinite(input[i])) return T64_STATUS_NONFINITE;
    for (size_t i = 0; i < (size_t)experts * width; i++)
        if (!isfinite(weights[i])) return T64_STATUS_NONFINITE;
    for (unsigned e = 0; e < experts; e++) {
        float acc = 0.0f;
        for (unsigned i = 0; i < width; i++) {
            volatile float product = input[i] * weights[(size_t)e * width + i];
            volatile float next = acc + product;
            acc = next;
        }
        if (!isfinite(acc)) return T64_STATUS_NONFINITE;
        logits[e] = acc == 0.0f ? 0.0f : acc;
    }
    return T64_STATUS_OK;
}

t64_status t64_router_softmax(const float *logits, unsigned experts,
                              float *probabilities, uint32_t *out_expert,
                              float *out_raw_gate) {
    if (out_expert != NULL) *out_expert = UINT32_MAX;
    if (out_raw_gate != NULL) *out_raw_gate = 0.0f;
    if (logits == NULL || probabilities == NULL || out_expert == NULL
            || out_raw_gate == NULL || experts == 0)
        return T64_STATUS_ARGUMENT;
    float maximum = logits[0];
    if (!isfinite(maximum)) return T64_STATUS_NONFINITE;
    uint32_t best = 0;
    for (unsigned e = 1; e < experts; e++) {
        if (!isfinite(logits[e])) return T64_STATUS_NONFINITE;
        if (logits[e] > maximum) {
            maximum = logits[e];
            best = e;
        }
    }
    float sum = 0.0f;
    for (unsigned e = 0; e < experts; e++) {
        volatile float shifted = logits[e] - maximum;
        volatile float ex = expf(shifted);
        if (!isfinite(ex)) return T64_STATUS_NONFINITE;
        probabilities[e] = ex == 0.0f ? 0.0f : ex;
        volatile float next = sum + probabilities[e];
        sum = next;
    }
    if (!isfinite(sum) || sum <= 0.0f) return T64_STATUS_NONFINITE;
    for (unsigned e = 0; e < experts; e++) {
        volatile float probability = probabilities[e] / sum;
        if (!isfinite(probability)) return T64_STATUS_NONFINITE;
        probabilities[e] = probability == 0.0f ? 0.0f : probability;
    }
    *out_expert = best;
    *out_raw_gate = probabilities[best];
    return T64_STATUS_OK;
}
