#include "t64_kernels.h"
#include <math.h>
#include <string.h>

int32_t t64_rne_f32_to_i32(float value) {
    float lower = floorf(value);
    float fraction = value - lower;
    int32_t base = (int32_t)lower;
    if (fraction < 0.5f) return base;
    if (fraction > 0.5f) return base + 1;
    return base % 2 == 0 ? base : base + 1;
}

void t64_rmsnorm_eps(const float *x, const float *gamma, unsigned d, float eps,
                     float *out) {
    float s = 0.0f;
    for (unsigned i = 0; i < d; i++) {
        s += x[i] * x[i];
    }
    float inv = 1.0f / sqrtf(s / (float)d + eps);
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

void t64_rmsnorm(const float *x, const float *gamma, unsigned d, float *out) {
    t64_rmsnorm_eps(x, gamma, d, 1e-6f, out);
}

bool t64_quantize_act(const float *x, unsigned cols, t64_quant *q) {
    if (x == NULL || q == NULL || q->act == NULL || q->sums == NULL || cols == 0)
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

bool t64_norm_quant_eps(const float *x, const float *gamma, unsigned d, float eps,
                        t64_quant *q, float *y_out) {
    if (x == NULL || gamma == NULL || q == NULL || q->act == NULL ||
        q->sums == NULL || d == 0 || !isfinite(eps) || eps <= 0.0f)
        return false;
    float s = 0.0f;
    for (unsigned i = 0; i < d; i++) {
        s += x[i] * x[i];
    }
    float inv = 1.0f / sqrtf(s / (float)d + eps);

    /* Compute normalized vector and find max abs in one pass */
    float amax = 1e-8f;
    for (unsigned i = 0; i < d; i++) {
        float yi = (x[i] * inv) * gamma[i];
        if (y_out) y_out[i] = yi;
        if (!isfinite(yi)) return false;
        float a = fabsf(yi);
        if (a > amax) amax = a;
    }

    q->scale = amax / 8191.0f;
    q->cols = d;
    float inv_scale = 1.0f / q->scale;
    unsigned num_groups = (d + 63) / 64;

    for (unsigned g = 0; g < num_groups; g++) {
        int32_t sum = 0;
        int16_t *ag = q->act + g * 64;
        for (unsigned j = 0; j < (g * 64 + 64 <= d ? 64u : d - g * 64); j += 4) {
            unsigned idx = g * 64 + j;
            float y0 = y_out ? y_out[idx + 0] : ((x[idx + 0] * inv) * gamma[idx + 0]);
            float y1 = y_out ? y_out[idx + 1] : ((x[idx + 1] * inv) * gamma[idx + 1]);
            float y2 = y_out ? y_out[idx + 2] : ((x[idx + 2] * inv) * gamma[idx + 2]);
            float y3 = y_out ? y_out[idx + 3] : ((x[idx + 3] * inv) * gamma[idx + 3]);
            long a0 = t64_fast_lrintf(y0 * inv_scale);
            long a1 = t64_fast_lrintf(y1 * inv_scale);
            long a2 = t64_fast_lrintf(y2 * inv_scale);
            long a3 = t64_fast_lrintf(y3 * inv_scale);
            if (a0 > 8191) a0 = 8191; else if (a0 < -8191) a0 = -8191;
            if (a1 > 8191) a1 = 8191; else if (a1 < -8191) a1 = -8191;
            if (a2 > 8191) a2 = 8191; else if (a2 < -8191) a2 = -8191;
            if (a3 > 8191) a3 = 8191; else if (a3 < -8191) a3 = -8191;
            ag[j + 0] = (int16_t)a0;
            ag[j + 1] = (int16_t)a1;
            ag[j + 2] = (int16_t)a2;
            ag[j + 3] = (int16_t)a3;
            sum += (int32_t)(a0 + a1 + a2 + a3);
        }
        q->sums[g] = sum;
    }
    return true;
}

bool t64_norm_quant(const float *x, const float *gamma, unsigned d,
                    t64_quant *q, float *y_out) {
    return t64_norm_quant_eps(x, gamma, d, 1e-6f, q, y_out);
}
