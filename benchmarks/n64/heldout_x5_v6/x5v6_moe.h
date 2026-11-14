/* X5 v6 MoE synthetic prev_token_early route ABI shared by ROM and host oracle.
 * Route at position t is selected from position t-1's hidden state immediately
 * after group 0, loop 0, layer 0 SHARED FFN (before routed expert). Position 0
 * uses expert 0. Per physical layer, one selection is reused by both loops.
 * This is deterministic synthetic traffic, not a trained router or quality claim.
 */
#ifndef X5V6_MOE_H
#define X5V6_MOE_H
#ifndef E_D_CFG
#define E_D_CFG 512 /* residual width (router/qx dim) */
#endif
#include <stdint.h>
#include <stdbool.h>
#include <math.h>

#ifndef X5V6_MOE_E
#define X5V6_MOE_E 0
#endif

#if X5V6_MOE_E != 0 && X5V6_MOE_E != 8 && X5V6_MOE_E != 10 && X5V6_MOE_E != 12 && X5V6_MOE_E != 14
#error "X5V6_MOE_E must be 0, 8, 10, or 14"
#endif

#ifndef X5V6_A2
#define X5V6_A2 0
#endif
#ifndef X5V6_MOE_EXPERT
#define X5V6_MOE_EXPERT E_F
#endif
#ifndef X5V6_MOE_ROUTER_GEMV
#define X5V6_MOE_ROUTER_GEMV 0
#endif
#ifndef X5V6_G
#define X5V6_G 3
#endif
#if X5V6_MOE_ROUTER_GEMV && X5V6_MOE_E
/* Real FP32 512xE GEMV, synthetic deterministic weights. No quality claim.
 * Resident .bss = 2G x E x 512 x sizeof(float), NOT INT8 router storage. */
extern float x5v6_router_weight[2 * X5V6_G][X5V6_MOE_E][E_D_CFG];
extern int x5v6_router_initialized;
extern int32_t x5v6_router_margin_units[2 * X5V6_G];
/* Bin = 1/16 of a hidden-state unit. Bound |q| <= 63 guarantees every
 * FP32 multiply/add is exact: |sum numerator| <= 512*512*63 < 2^24.
 * Weights are exact integer / 16384. No FMA, no host/guest accumulation drift. */
#define X5V6_ROUTER_Q_SCALE 16.0f
#define X5V6_ROUTER_Q_BOUND 63
static void x5v6_router_init(void) {
    if (x5v6_router_initialized) return;
    for (unsigned l=0; l<2*X5V6_G; ++l)
        for (unsigned e=0; e<X5V6_MOE_E; ++e)
            for (unsigned d=0; d<E_D_CFG; ++d) {
                uint32_t z=(l+1u)*0x9e3779b9u^(e+1u)*0x7feb352du^(d+1u)*0x846ca68bu;
                z^=z>>16; z*=0x7feb352du; z^=z>>15;
                x5v6_router_weight[l][e][d]=(float)((int)(z&1023u)-512) / 16384.0f;
            }
    x5v6_router_initialized=1;
}
#else
static inline void x5v6_router_init(void) {}
#endif
#if X5V6_A2
static inline bool x5v6_moe_routes(const float *x, unsigned layers, unsigned experts, uint8_t *routes) {
#if X5V6_MOE_ROUTER_GEMV && X5V6_MOE_E
    if (!x5v6_router_initialized || layers > 2*X5V6_G || experts != X5V6_MOE_E || !routes || !x) return false;
    float qx[E_D_CFG];
    for (unsigned d=0; d<E_D_CFG; ++d) {
        if (!isfinite(x[d])) return false;
        float scaled=x[d] * X5V6_ROUTER_Q_SCALE;
        long q=scaled >= X5V6_ROUTER_Q_BOUND ? X5V6_ROUTER_Q_BOUND
               : scaled <= -X5V6_ROUTER_Q_BOUND ? -X5V6_ROUTER_Q_BOUND
               : lrintf(scaled); /* clamp BEFORE conversion: long is 32-bit on N64 */
        qx[d]=(float)q;
    }
    for (unsigned l=0; l<layers; ++l) {
        float best=-3.402823466e38f, second=-3.402823466e38f;
        unsigned arg=0;
        for (unsigned e=0; e<experts; ++e) {
            float sum=0.0f;
            for (unsigned d=0; d<E_D_CFG; ++d) sum+=x5v6_router_weight[l][e][d]*qx[d];
            if (sum > best) { second=best; best=sum; arg=e; }
            else if (sum > second) second=sum;
        }
        routes[l]=(uint8_t)arg;
        x5v6_router_margin_units[l]=experts>=2 ? (int32_t)lrintf((best-second)*16384.0f) : 0;
    }
    return true;
#endif
    if (!routes || !x || !experts || layers > 2*X5V6_G || (X5V6_MOE_E && experts != X5V6_MOE_E)) return false;
    /* Integer quantization of a sparse source-state projection deliberately
     * avoids hashing raw FP32 mantissas, which would amplify sub-ULP drift. */
    uint32_t h = 0x811c9dc5u;
    for (unsigned i = 0; i < 32; ++i) {
        int32_t q = (int32_t)lrintf(x[(i * 31u) & 511u] * 64.0f);
        h = (h ^ (uint32_t)q) * 0x01000193u;
    }
    for (unsigned layer = 0; layer < layers; ++layer) {
        uint32_t z = h ^ (0x9e3779b9u * (layer + 1u));
        z ^= z >> 16; z *= 0x7feb352du;
        z ^= z >> 15; z *= 0x846ca68bu;
        z ^= z >> 16;
        routes[layer] = (uint8_t)(z % experts);
    }
    return true;
}
#else
static inline void x5v6_moe_routes(const float *x, unsigned layers, unsigned experts, uint8_t *routes) {
    /* Integer quantization of a sparse source-state projection deliberately
     * avoids hashing raw FP32 mantissas, which would amplify sub-ULP drift. */
    uint32_t h = 0x811c9dc5u;
    for (unsigned i = 0; i < 32; ++i) {
        int32_t q = (int32_t)lrintf(x[(i * 31u) & 511u] * 64.0f);
        h = (h ^ (uint32_t)q) * 0x01000193u;
    }
    for (unsigned layer = 0; layer < layers; ++layer) {
        uint32_t z = h ^ (0x9e3779b9u * (layer + 1u));
        z ^= z >> 16; z *= 0x7feb352du;
        z ^= z >> 15; z *= 0x846ca68bu;
        z ^= z >> 16;
        routes[layer] = (uint8_t)(z % experts);
    }
}
#endif /* X5V6_A2 */
#endif
