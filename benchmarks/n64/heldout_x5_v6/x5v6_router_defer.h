/* A2 P3 (opt-in X5V6_A2_ROUTER_DEFER): the x5v6_moe_routes() router split into
 * X5V6_ROUTER_CHUNK-element chunks (default 128; --a2-router-chunk) so the ROM can run it inside its PI fence waits instead of
 * one ~11.9 ms block at group 0, loop 0, layer 0. Same weights, same quantized
 * input snapshot, same d order. Every product and partial sum is an exact FP32
 * integer / 16384 (x5v6_moe.h), so chunking cannot change a route or margin.
 * test_x5v6_a2_router.py checks routes and margins against x5v6_moe_routes(). */
#ifndef X5V6_ROUTER_DEFER_H
#define X5V6_ROUTER_DEFER_H
#ifndef E_D_CFG
#define E_D_CFG 512 /* residual width (router/qx dim) */
#endif
#include "x5v6_moe.h"
#if !(X5V6_A2 && X5V6_MOE_ROUTER_GEMV && (X5V6_MOE_E == 10 || X5V6_MOE_E == 12))
#error "X5V6_A2_ROUTER_DEFER needs the A2 FP32 router (X5V6_A2, X5V6_MOE_ROUTER_GEMV, X5V6_MOE_E=10)"
#endif
#ifndef X5V6_ROUTER_CHUNK
#define X5V6_ROUTER_CHUNK 128u
#endif
_Static_assert(X5V6_ROUTER_CHUNK >= 32u && E_D_CFG %  X5V6_ROUTER_CHUNK == 0u, "router chunk must divide E_D_CFG");
#define X5V6_ROUTER_CHUNKS_PER_TOKEN (2u * X5V6_G * X5V6_MOE_E * (512u / X5V6_ROUTER_CHUNK))

typedef struct {
    float qx[E_D_CFG];
    float sum, best, second;
    unsigned layers, l, e, d, arg;
    uint8_t routes[2 * X5V6_G];
    int32_t margin_units[2 * X5V6_G];
    unsigned done;   /* layers whose route and margin are final */
    bool active;
} x5v6_router_job;

static inline bool x5v6_router_begin(x5v6_router_job *j, const float *x, unsigned layers) {
    j->active = false;
    if (!x5v6_router_initialized || !x || layers > 2 * X5V6_G) return false;
    for (unsigned d = 0; d < E_D_CFG; ++d) {
        if (!isfinite(x[d])) return false;
        float scaled = x[d] * X5V6_ROUTER_Q_SCALE;
        long q = scaled >= X5V6_ROUTER_Q_BOUND ? X5V6_ROUTER_Q_BOUND
               : scaled <= -X5V6_ROUTER_Q_BOUND ? -X5V6_ROUTER_Q_BOUND
               : lrintf(scaled);
        j->qx[d] = (float)q;
    }
    j->layers = layers; j->l = 0; j->e = 0; j->d = 0; j->arg = 0; j->done = 0;
    j->sum = 0.0f; j->best = j->second = -3.402823466e38f;
    j->active = layers > 0;
    return true;
}

/* One chunk. Returns true when it finished a layer (routes[done-1] is final). */
static inline bool x5v6_router_step(x5v6_router_job *j) {
    if (!j->active) return false;
    const float *w = &x5v6_router_weight[j->l][j->e][j->d], *q = &j->qx[j->d];
    float sum = j->sum;
    for (unsigned i = 0; i < X5V6_ROUTER_CHUNK; ++i) sum += w[i] * q[i];
    j->d += X5V6_ROUTER_CHUNK;
    if (j->d < E_D_CFG) { j->sum = sum; return false; }
    if (sum > j->best) { j->second = j->best; j->best = sum; j->arg = j->e; }
    else if (sum > j->second) j->second = sum;
    j->d = 0; j->sum = 0.0f;
    if (++j->e < X5V6_MOE_E) return false;
    j->routes[j->l] = (uint8_t)j->arg;
    j->margin_units[j->l] = (int32_t)lrintf((j->best - j->second) * 16384.0f);
    j->e = 0; j->arg = 0; j->best = j->second = -3.402823466e38f;
    j->done = ++j->l;
    if (j->l >= j->layers) j->active = false;
    return true;
}
#endif
