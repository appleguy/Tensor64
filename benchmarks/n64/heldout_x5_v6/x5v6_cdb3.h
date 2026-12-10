/* CDB3 learned bindings: routers, lookahead early state and raw top-1 gate.
 *
 * The stock x5v6 MoE path routes with a synthetic hash/GEMV and adds the
 * expert output with gain 1. CDB3 (T64CDB31 aux pack) routes from the
 * previous token's early state and multiplies the selected expert by the raw
 * top-1 softmax probability. Layout mirrors scripts/export_cdb3_x5v6_v1.py:
 *
 *   offset 64:  router.0 .. router.9   f32be [10, 512] each 20,480 B
 *   then:       lookahead.default_h    f32be [512]
 *   then:       lookahead.early_norm   f32be [512]
 *   then:                             engram h_norm/k_norm, k_proj/v_proj
 *
 * Router weights are decoded once at bind time into .bss (204,800 B) so the
 * per-token cart stream does not carry them; the gate is quantized to Q15 so
 * host and guest cannot disagree on an expf LSB.
 */
#ifndef X5V6_CDB3_H
#define X5V6_CDB3_H
#ifndef X5V6_CDB3
#define X5V6_CDB3 0
#endif
#ifndef X5V6_G
#define X5V6_G 3
#endif
#ifndef E_D_CFG
#define E_D_CFG 512
#endif

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include "x5v6_cdb3_layout.h"

float e_expf(float x); /* deterministic exp, e2e_core.c */

#define X5V6_CDB3_LAYERS (2 * X5V6_G)
#define X5V6_CDB3_EXPERTS 10
#define X5V6_CDB3_EPS 1e-6f
#define X5V6_CDB3_GATE_Q 32768

/* One owner TU defines X5V6_CDB3_IMPL before including this header; every other
 * TU sees the same storage. (Per-TU static copies silently split bind state
 * between main.c and e2e_core.c.) */
#ifdef X5V6_CDB3_IMPL
#define X5V6_CDB3_STORAGE
#else
#define X5V6_CDB3_STORAGE extern
#endif
X5V6_CDB3_STORAGE float x5v6_cdb3_router[X5V6_CDB3_LAYERS][X5V6_CDB3_EXPERTS][E_D_CFG];
X5V6_CDB3_STORAGE float x5v6_cdb3_default_h[E_D_CFG];
X5V6_CDB3_STORAGE float x5v6_cdb3_early_norm[E_D_CFG];
X5V6_CDB3_STORAGE float x5v6_cdb3_eng_norm[2][E_D_CFG];
X5V6_CDB3_STORAGE const uint8_t *x5v6_cdb3_eng_proj[2];
X5V6_CDB3_STORAGE bool x5v6_cdb3_bound;

static inline uint32_t x5v6_cdb3_rd32be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static inline float x5v6_cdb3_rdf32be(const uint8_t *p) {
    uint32_t u = x5v6_cdb3_rd32be(p);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline bool x5v6_cdb3_bind(const uint8_t *aux, size_t n) {
    x5v6_cdb3_bound = false;
    if (!aux || n != CDB3_AUX_BYTES) return false;
    if (memcmp(aux, "T64CDB31", 8) != 0) return false;
    size_t off = 64;
    for (unsigned l = 0; l < X5V6_CDB3_LAYERS; ++l)
        for (unsigned e = 0; e < X5V6_CDB3_EXPERTS; ++e)
            for (unsigned d = 0; d < E_D_CFG; ++d, off += 4)
                x5v6_cdb3_router[l][e][d] = x5v6_cdb3_rdf32be(aux + off);
    for (unsigned d = 0; d < E_D_CFG; ++d, off += 4)
        x5v6_cdb3_default_h[d] = x5v6_cdb3_rdf32be(aux + off);
    for (unsigned d = 0; d < E_D_CFG; ++d, off += 4)
        x5v6_cdb3_early_norm[d] = x5v6_cdb3_rdf32be(aux + off);
    for (unsigned k = 0; k < 2; ++k)
        for (unsigned d = 0; d < E_D_CFG; ++d, off += 4)
            x5v6_cdb3_eng_norm[k][d] = x5v6_cdb3_rdf32be(aux + off);
    x5v6_cdb3_eng_proj[0] = aux + CDB3_K_CODES;
    x5v6_cdb3_eng_proj[1] = aux + CDB3_V_CODES;
    x5v6_cdb3_bound = true;
    return true;
}

typedef struct { unsigned older, newer; } x5v6_cdb3_history;
typedef bool (*x5v6_cdb3_sector_read)(void *, uint32_t, uint8_t *);

static inline bool x5v6_cdb3_read_rows(x5v6_cdb3_history *hist, unsigned token, float *mem,
                                     x5v6_cdb3_sector_read read_sector, void *ctx) {
    uint8_t sector[512] __attribute__((aligned(64)));
    /* Token zero is the document delimiter. It belongs to the NEW document. */
    unsigned ids[3] = {token == 0 || hist->newer == 0 ? X5V6_VOCAB : hist->older,
                       token == 0 ? X5V6_VOCAB : hist->newer, token};
    for (unsigned j = 0; j < 8; ++j) {
        const uint32_t *t = cdb3_table_layout[j];
        unsigned order = j < 4 ? 2 : 3;
        uint32_t h = 0;
        for (unsigned i = 0; i < order; ++i) h ^= ids[3 - order + i] * t[2 + i];
        h ^= h >> 15;
        h *= t[2 + order];
        h ^= h >> 13;
        uint32_t row = h % t[1];
        if (!read_sector(ctx, t[0] + row / 7u, sector)) return false;
        const uint8_t *p = sector + (row % 7u) * 66u;
        unsigned h16 = (unsigned)p[64] << 8 | p[65];
        if ((h16 & 0x8000u) || h16 >= 0x7c00u || !h16) return false;
        unsigned exp = h16 >> 10, frac = h16 & 1023u;
        float scale = exp ? ldexpf((float)(1024u + frac), (int)exp - 25)
                          : (float)frac * 0x1p-24f;
        for (unsigned d = 0; d < 64; ++d) {
            int code = p[d] < 128 ? p[d] : (int)p[d] - 256;
            mem[j * 64 + d] = (float)code * scale;
        }
    }
    hist->older = ids[1];
    hist->newer = token;
    return true;
}

static bool x5v6_cdb3_route_vec(const float *h, uint8_t *routes, float *gates) {
    if (!x5v6_cdb3_bound || !h || !routes || !gates) return false;
    for (unsigned l = 0; l < X5V6_CDB3_LAYERS; ++l) {
        float logits[X5V6_CDB3_EXPERTS];
        unsigned best = 0;
        for (unsigned e = 0; e < X5V6_CDB3_EXPERTS; ++e) {
            float sum = 0.0f;
            for (unsigned d = 0; d < E_D_CFG; ++d)
                sum += x5v6_cdb3_router[l][e][d] * h[d];
            logits[e] = sum;
            if (e == 0 || sum > logits[best]) best = e;
        }
        float denom = 0.0f;
        for (unsigned e = 0; e < X5V6_CDB3_EXPERTS; ++e)
            denom += e_expf(logits[e] - logits[best]);
        float p = denom > 0.0f ? 1.0f / denom : 1.0f;
        int q = (int)(p * (float)X5V6_CDB3_GATE_Q + 0.5f);
        if (q < 0) q = 0;
        if (q > X5V6_CDB3_GATE_Q) q = X5V6_CDB3_GATE_Q;
        routes[l] = (uint8_t)best;
        gates[l] = (float)q * (1.0f / (float)X5V6_CDB3_GATE_Q);
    }
    return true;
}

/* Early route for the next token: RMSNorm(x_after_shared) with early_norm. */
static bool x5v6_cdb3_routes(const float *x, unsigned layers, uint8_t *routes, float *gates) {
    if (!x || layers != X5V6_CDB3_LAYERS) return false;
    float ss = 0.0f;
    for (unsigned d = 0; d < E_D_CFG; ++d) ss += x[d] * x[d];
    float inv = 1.0f / sqrtf(ss * (1.0f / (float)E_D_CFG) + X5V6_CDB3_EPS);
    float h[E_D_CFG];
    for (unsigned d = 0; d < E_D_CFG; ++d)
        h[d] = x[d] * inv * x5v6_cdb3_early_norm[d];
    return x5v6_cdb3_route_vec(h, routes, gates);
}

/* Position 0: the reference seeds early with default_h (no norm). */
static bool x5v6_cdb3_default_routes(uint8_t *routes, float *gates) {
    return x5v6_cdb3_route_vec(x5v6_cdb3_default_h, routes, gates);
}

static inline void x5v6_cdb3_add_gated(float *x, const float *down, float gate, unsigned n) {
    for (unsigned d = 0; d < n; ++d) x[d] += gate * down[d];
}

#endif
