#include "t64_kernels.h"
#include <math.h>
#include <string.h>

void t64_rmsnorm(const float *x, const float *gamma, unsigned d, float *out) {
    float s = 0.0f;
    for (unsigned i = 0; i < d; i++) {
        s += x[i] * x[i];
    }
    float inv = 1.0f / sqrtf(s / (float)d + 1e-6f);
    for (unsigned i = 0; i < d; i++) {
        out[i] = (x[i] * inv) * gamma[i];
    }
}

bool t64_quantize_act(const float *x, unsigned cols, t64_quant *q) {
    float amax = 1e-8f;
    for (unsigned c = 0; c < cols; c++) {
        if (!isfinite(x[c])) return false;
        float a = fabsf(x[c]);
        if (a > amax) amax = a;
    }
    q->scale = amax / 8191.0f;
    q->cols = cols;
    float inv = 1.0f / q->scale;
    unsigned num_groups = cols / 64;
    for (unsigned g = 0; g < num_groups; g++) {
        int32_t sum = 0;
        const float *xg = x + g * 64;
        int16_t *ag = q->act + g * 64;
        for (unsigned j = 0; j < 64; j++) {
            long a = lrintf(xg[j] * inv);
            if (a > 8191) a = 8191;
            if (a < -8191) a = -8191;
            ag[j] = (int16_t)a;
            sum += (int32_t)a;
        }
        q->sums[g] = sum;
    }
    return true;
}

bool t64_norm_quant(const float *x, const float *gamma, unsigned d, t64_quant *q, float *y_out) {
    float s = 0.0f;
    for (unsigned i = 0; i < d; i++) {
        s += x[i] * x[i];
    }
    float inv = 1.0f / sqrtf(s / (float)d + 1e-6f);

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
    unsigned num_groups = d / 64;

    for (unsigned g = 0; g < num_groups; g++) {
        int32_t sum = 0;
        int16_t *ag = q->act + g * 64;
        for (unsigned j = 0; j < 64; j++) {
            unsigned idx = g * 64 + j;
            float yi = y_out ? y_out[idx] : ((x[idx] * inv) * gamma[idx]);
            long a = lrintf(yi * inv_scale);
            if (a > 8191) a = 8191;
            if (a < -8191) a = -8191;
            ag[j] = (int16_t)a;
            sum += (int32_t)a;
        }
        q->sums[g] = sum;
    }
    return true;
}
