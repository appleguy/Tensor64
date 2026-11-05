#include <fenv.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
int sigmoid_q30_bits(uint32_t, uint32_t *);

/* Host experiment: ascending FP32 reductions, no fused operations.
 * All buffers must be disjoint; scratch has n floats.  expf and sqrtf
 * remain host library operations, so this is not a portable bit-exact ABI. */
int sco340_engram_gate_q30(const float *x, const float *k, const float *v,
                       const float *hg, const float *kg, size_t n,
                       float eps, float scale, float *scratch,
                       float *out, float *gate_out) {
    if (!x || !k || !v || !hg || !kg || !scratch || !out || !gate_out ||
        !n || fegetround() != FE_TONEAREST || !isfinite(eps) || eps <= 0 ||
        !isfinite(scale)) return -1;
    float xs = 0.0f, ks = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(x[i]) || !isfinite(k[i]) || !isfinite(v[i]) ||
            !isfinite(hg[i]) || !isfinite(kg[i])) return -1;
        xs = xs + x[i] * x[i];
        ks = ks + k[i] * k[i];
        if (!isfinite(xs) || !isfinite(ks)) return -1;
    }
    float xd = xs / (float)n + eps, kd = ks / (float)n + eps;
    if (!isfinite(xd) || !isfinite(kd) || xd <= 0 || kd <= 0) return -1;
    float xi = 1.0f / sqrtf(xd), ki = 1.0f / sqrtf(kd), dot = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float a = (x[i] * xi) * hg[i], b = (k[i] * ki) * kg[i];
        dot = dot + a * b;
        if (!isfinite(a) || !isfinite(b) || !isfinite(dot)) return -1;
    }
    float z = dot * scale;
    if (!isfinite(z)) return -1;
    uint32_t zb, gb; float gate;
    memcpy(&zb, &z, sizeof zb);
    if (sigmoid_q30_bits(zb, &gb)) return -1;
    memcpy(&gate, &gb, sizeof gate);
    for (size_t i = 0; i < n; ++i) {
        scratch[i] = x[i] + gate * v[i];
        if (!isfinite(scratch[i])) return -1;
    }
    for (size_t i = 0; i < n; ++i) out[i] = scratch[i];
    *gate_out = gate;
    return 0;
}
