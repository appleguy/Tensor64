/* Experimental host binary32 feed-forward residual. Buffers must not overlap. */
#include <fenv.h>
#include <math.h>
#include <stddef.h>

int residual_v2(const float *x, const float *shared, const float *routed,
                float *scratch, float *out, size_t n) {
    if (!x || !shared || !routed || !scratch || !out || fegetround() != FE_TONEAREST)
        return -1;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(x[i]) || !isfinite(shared[i]) || !isfinite(routed[i])) return -1;
        float ffn = shared[i] + routed[i];
        float result = x[i] + ffn;
        if (!isfinite(ffn) || !isfinite(result)) return -1;
        scratch[i] = result;
    }
    for (size_t i = 0; i < n; ++i) out[i] = scratch[i];
    return 0;
}
