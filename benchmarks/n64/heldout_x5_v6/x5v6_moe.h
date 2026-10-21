/* X5 v6 MoE synthetic prev_token_early route ABI shared by ROM and host oracle.
 * Route at position t is selected from position t-1's hidden state immediately
 * after group 0, loop 0, layer 0 SHARED FFN (before routed expert). Position 0
 * uses expert 0. Per physical layer, one selection is reused by both loops.
 * This is deterministic synthetic traffic, not a trained router or quality claim.
 */
#ifndef X5V6_MOE_H
#define X5V6_MOE_H
#include <stdint.h>
#include <math.h>

#ifndef X5V6_MOE_E
#define X5V6_MOE_E 0
#endif

#if X5V6_MOE_E != 0 && X5V6_MOE_E != 8 && X5V6_MOE_E != 14
#error "X5V6_MOE_E must be 0, 8, or 14"
#endif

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
#endif
