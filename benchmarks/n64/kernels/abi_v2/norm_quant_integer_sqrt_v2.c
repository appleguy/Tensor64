#include "t64_kernels.h"
#include <math.h>
#include <fenv.h>
#include <limits.h>
#include <string.h>

int sco340_sqrt_f32_bits(uint32_t bits, uint32_t *out);
static float candidate_sqrt(float value) {
    uint32_t bits, result;
    memcpy(&bits, &value, sizeof bits);
    if (sco340_sqrt_f32_bits(bits, &result)) return NAN;
    memcpy(&value, &result, sizeof value);
    return value;
}

/* Candidate contract: FE_TONEAREST and FP32 operations without contraction.
 * On false, output buffers and q metadata are unchanged. Inputs and outputs
 * must not overlap. Caller owns buffer sizing and the floating-point flags. */

int32_t t64_rne_f32_to_i32(float value) {
    float lower = floorf(value);
    float fraction = value - lower;
    int32_t base = (int32_t)lower;
    if (fraction < 0.5f) return base;
    if (fraction > 0.5f) return base + 1;
    return base % 2 == 0 ? base : base + 1;
}

void t64_rmsnorm(const float *x, const float *gamma, unsigned d, float *out) {
    float s = 0.0f;
    for (unsigned i = 0; i < d; i++) {
        s += x[i] * x[i];
    }
    float inv = 1.0f / sqrtf(s / (float)d + 1e-6f);
    unsigned i = 0;
    for (; i + 4 <= d; i += 4) {
        out[i + 0] = (x[i + 0] * inv) * gamma[i + 0];
        out[i + 1] = (x[i + 1] * inv) * gamma[i + 1];
        out[i + 2] = (x[i + 2] * inv) * gamma[i + 2];
        out[i + 3] = (x[i + 3] * inv) * gamma[i + 3];
    }
    for (; i < d; i++) {
        out[i] = (x[i] * inv) * gamma[i];
    }
}

bool t64_quantize_act(const float *x, unsigned cols, t64_quant *q) {
    if (x == NULL || q == NULL || q->act == NULL || q->sums == NULL || cols == 0 ||
        cols > UINT_MAX - 63 || fegetround() != FE_TONEAREST)
        return false;
    float amax = 1e-8f;
    for (unsigned c = 0; c < cols; c++) {
        if (!isfinite(x[c])) return false;
        float a = fabsf(x[c]);
        if (a > amax) amax = a;
    }
    volatile float scale = amax / 8191.0f;
    q->scale = scale;
    q->cols = cols;
    volatile float inverse = 1.0f / q->scale;
    float inv = inverse;
    unsigned num_groups = (cols + 63) / 64;
    for (unsigned g = 0; g < num_groups; g++) {
        int32_t sum = 0;
        int16_t *ag = q->act + g * 64;
        unsigned width = cols - g * 64 < 64 ? cols - g * 64 : 64;
        for (unsigned j = 0; j < width; j++) {
            volatile float product = x[g * 64 + j] * inv;
            int32_t quantized = t64_rne_f32_to_i32(product);
            if (quantized > 8191) quantized = 8191;
            else if (quantized < -8191) quantized = -8191;
            ag[j] = (int16_t)quantized;
            sum += quantized;
        }
        for (unsigned j = width; j < 64; j++) ag[j] = 0;
        q->sums[g] = sum;
    }
    return true;
}

bool t64_norm_quant(const float *x, const float *gamma, unsigned d, t64_quant *q, float *y_out) {
    if (x == NULL || gamma == NULL || q == NULL || q->act == NULL || q->sums == NULL || d == 0 ||
        d > UINT_MAX - 63 || fegetround() != FE_TONEAREST) return false;
    float s = 0.0f;
    for (unsigned i = 0; i < d; i++) {
        if (!isfinite(x[i]) || !isfinite(gamma[i])) return false;
        s += x[i] * x[i];
        if (!isfinite(s)) return false;
    }
    float inv = 1.0f / candidate_sqrt(s / (float)d + 1e-6f);
    if (!isfinite(inv)) return false;

    /* Compute normalized vector and find max abs in one pass */
    float amax = 1e-8f;
    for (unsigned i = 0; i < d; i++) {
        float yi = (x[i] * inv) * gamma[i];
        if (!isfinite(yi)) return false;
        float a = fabsf(yi);
        if (a > amax) amax = a;
    }

    q->scale = amax / 8191.0f;
    q->cols = d;
    float inv_scale = 1.0f / q->scale;
    if (y_out) {
        for (unsigned i = 0; i < d; i++) y_out[i] = (x[i] * inv) * gamma[i];
    }
    unsigned num_groups = (d + 63) / 64;

    for (unsigned g = 0; g < num_groups; g++) {
        int32_t sum = 0;
        int16_t *ag = q->act + g * 64;
        unsigned width = d - g * 64 < 64 ? d - g * 64 : 64;
        for (unsigned j = 0; j < width; j++) {
            unsigned idx = g * 64 + j;
            float y = y_out ? y_out[idx] : ((x[idx] * inv) * gamma[idx]);
            volatile float product = y * inv_scale;
            int32_t a = t64_rne_f32_to_i32(product);
            if (a > 8191) a = 8191; else if (a < -8191) a = -8191;
            ag[j] = (int16_t)a;
            sum += a;
        }
        for (unsigned j = width; j < 64; j++) ag[j] = 0;
        q->sums[g] = sum;
    }
    return true;
}
