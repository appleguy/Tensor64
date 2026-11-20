/* Prev-token-early top-1 router, shared by staged guest and host decoder.
 * Asset is native-endian FP32: default_h[D], early_norm.weight[D], followed
 * by layer-major [layers][experts][D] Linear weights. No input quantization. */
#ifndef G3_TRAINED_ROUTER_H
#define G3_TRAINED_ROUTER_H
#include <stddef.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

float e_expf(float x); /* deterministic decoder exp, same on host and guest */
static bool g3_trained_route(const float *asset, unsigned d, unsigned layers,
                             unsigned experts, const float *source, bool initial,
                             float eps, float *scratch, uint8_t *ids, float *gates) {
    if (!asset || !source || !scratch || !ids || !gates || !d || !layers ||
        !experts || experts > 255 || !isfinite(eps) || eps <= 0) return false;
    if (initial) {
        for (unsigned i=0; i<d; ++i) scratch[i]=asset[i];
    } else {
        float variance=0.0f;
        for (unsigned i=0; i<d; ++i) {
            if (!isfinite(source[i])) return false;
            variance += source[i]*source[i];
        }
        float inv=1.0f/sqrtf(variance/(float)d+eps);
        if (!isfinite(inv)) return false;
        for (unsigned i=0; i<d; ++i) scratch[i]=(source[i]*inv)*asset[d+i];
    }
    const float *weights=asset+2*d;
    for (unsigned l=0; l<layers; ++l) {
        float logits[255], best=-INFINITY;
        unsigned arg=0, ties=0;
        for (unsigned e=0; e<experts; ++e) {
            float sum=0.0f;
            const float *w=weights+((size_t)l*experts+e)*d;
            for (unsigned i=0; i<d; ++i) sum += w[i]*scratch[i];
            if (!isfinite(sum)) return false;
            logits[e]=sum;
            if (sum>best) { best=sum; arg=e; ties=1; }
            else if (sum==best) ++ties;
        }
        /* torch.topk does not specify stable tie ordering; refuse to guess. */
        if (ties!=1) return false;
        float denom=0.0f;
        for (unsigned e=0; e<experts; ++e) denom += e_expf(logits[e]-best);
        if (!isfinite(denom) || denom<1.0f) return false;
        ids[l]=(uint8_t)arg; gates[l]=1.0f/denom;
    }
    return true;
}
#endif
