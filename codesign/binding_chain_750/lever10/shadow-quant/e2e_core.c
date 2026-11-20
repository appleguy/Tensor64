#include "e2e_core.h"
#if X5V6_MOE_E == 10 && X5V6_MOE_ROUTER_GEMV
float x5v6_router_weight[2 * X5V6_G][X5V6_MOE_E][512];
int x5v6_router_initialized;
int32_t x5v6_router_margin_units[2 * X5V6_G];
#endif
#include "../kernels/t64_kernels.h"
#include "g3_rank_head.h"
#include "g3_trained_router.h"
#include "../kernels/gemv_i4.c"
#include "/Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/lever10/shadow-quant/norm_quant.c"
#include "../kernels/swiglu.c"
#include "../kernels/rope.c"
#include "../kernels/attn_gqa.c"
#include "../kernels/head_argmax.c"
#include "../kernels/kv_store.c"
#include "../kernels/utils.c"
#include "offload_probe.h"
#include <math.h>
#include <string.h>

const char *const e_stage_names[S_NSTAGE] = {"embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore",
    "aquant", "akey", "asoft", "aval", "afin", "act", "head", "argmax"};

static uint32_t rd32(const uint8_t *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static float rdf(const uint8_t *p) { uint32_t u = rd32(p); float f; memcpy(&f, &u, 4); return f; }

enum { MAX_N_ENTRIES = 2 * X5V6_G * E_NMAT * 2 + 8 };
static const unsigned MROWS[E_NMAT] = {512, 128, 128, 512, E_F, E_F, 512};
static const unsigned MCOLS[E_NMAT] = {512, 512, 512, 512, 512, 512, E_F};

bool e_model_load(e_model *m, const uint8_t *b, size_t len) {
    unsigned n_ent = rd32(b + 8);
    bool magic = memcmp(b, "T64E2E01", 8) == 0;
    if (len < 1024 || !magic || (n_ent != 3 * E_NMAT * 2 + 8 && n_ent != 2 * X5V6_G * E_NMAT * 2 + 8)) return false;
    unsigned layers = n_ent == 3 * E_NMAT * 2 + 8 ? 3 : 2 * X5V6_G;
    m->n_layers = layers; m->n_groups = layers == 3 ? 1 : X5V6_G;
    for (unsigned g_ = 0; g_ < X5V6_G; g_++) m->loops_per_group[g_] = layers == 3 ? (g_ == 0 ? 4 : 2) : X5V6_R;
    m->is_streamed = false;
    uint32_t off[MAX_N_ENTRIES], sz[MAX_N_ENTRIES];
    for (unsigned i = 0; i < n_ent; i++) {
        off[i] = rd32(b + 16 + 8 * i); sz[i] = rd32(b + 20 + 8 * i);
        if ((size_t)off[i] + sz[i] > len || (off[i] & 15)) return false;
    }
    unsigned e = 0;
    for (unsigned l = 0; l < m->n_layers; l++)
        for (unsigned k = 0; k < E_NMAT; k++) {
            e_mat *w = &m->w[l][k];
            w->rows = MROWS[k]; w->cols = MCOLS[k];
            if (sz[e] != w->rows * w->cols / 2 || sz[e + 1] != (w->rows / 8) * ((w->cols + 63) / 64) * 2) return false;
            w->codes = b + off[e]; w->scales = b + off[e + 1]; e += 2;
        }
    m->emb.rows = E_VOCAB; m->emb.cols = E_D;
    if (sz[e] != E_VOCAB * E_D / 2 || sz[e + 1] != E_VOCAB * E_D / 256) return false;
    m->emb.codes = b + off[e]; m->emb.scales = b + off[e + 1]; e += 2;
    const struct { void *dst; unsigned n; } f[6] = {{m->attn_norm, m->n_layers * E_D}, {m->ffn_norm, m->n_layers * E_D},
        {m->final_norm, E_D}, {m->step_embed, E_STEPS * E_D}, {m->rope_cos, E_CTX * 32}, {m->rope_sin, E_CTX * 32}};
    for (unsigned i = 0; i < 6; i++, e++) {
        if (sz[e] != f[i].n * 4) return false;
        float *d = f[i].dst;
        for (unsigned j = 0; j < f[i].n; j++) d[j] = rdf(b + off[e] + 4 * j);
    }
    return true;
}

int e_code(const e_mat *m, unsigned r, unsigned c) {
    return t64_mat_get_code((const t64_mat *)m, r, c);
}
unsigned e_scale_q15(const e_mat *m, unsigned r, unsigned g) {
    return t64_mat_get_scale_q15((const t64_mat *)m, r, g);
}

void e_state_reset(e_state *s) {
    uint32_t (*clk)(void) = s->clock;
    memset(s, 0, sizeof(*s));
    s->clock = clk;
}

static bool cpu_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    t64_quant tq = {(int16_t *)q->act, (int32_t *)q->sums, q->scale, m->cols};
    return t64_gemv_i4_q6((const t64_mat *)m, &tq, out);
}
/* CPU backend: ctx NULL means the e_state (it owns the KV banks). */
static bool cpu_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    const e_state *s = ctx;
    for (unsigned h = 0; h < E_NH; h++) {
        const int8_t *k = s->kc[l][h / 4];
        for (unsigned t = 0; t < E_CTX; t++) {
            int64_t sum = 0;
            for (unsigned d = 0; d < E_HD; d++) sum += (int64_t)k[((t >> 3) * E_HD + d) * 8 + (t & 7)] * qc[h * E_HD + d];
            if (sum < INT32_MIN || sum > INT32_MAX) return false;
            dots[h * E_CTX + t] = (int32_t)sum;
        }
    }
    return true;
}
static bool cpu_val(void *ctx, unsigned l, const int16_t *wc, int32_t *dots) {
    const e_state *s = ctx;
    for (unsigned h = 0; h < E_NH; h++) {
        const int8_t *v = s->vc[l][h / 4];
        for (unsigned d = 0; d < E_HD; d++) {
            int64_t sum = 0;
            for (unsigned t = 0; t < E_CTX; t++) sum += (int64_t)v[t * E_HD + d] * wc[h * E_CTX + t];
            if (sum < INT32_MIN || sum > INT32_MAX) return false;
            dots[h * E_HD + d] = (int32_t)sum;
        }
    }
    return true;
}
const e_backend e_cpu_backend = {NULL, cpu_gemv, cpu_key, cpu_val, NULL};
/* ctx for the CPU backend is the e_state; callers use e_backend_cpu_for(). */

/* ---- deterministic exp (mirrors sim exp_f32) ---- */
float e_expf(float x) {
    return t64_expf(x);
}

uint32_t e_crc32(uint32_t crc, const void *p, size_t n) {
    return t64_crc32(crc, p, n);
}
uint32_t e_crc32_be_floats(const float *x, unsigned n) {
    return t64_crc32_be_floats(x, n);
}

/* ---- decoder ---- */
void (*e_stage_hook)(unsigned stage, unsigned begin) = 0;
#define TICK(st, stage, ...) do { uint32_t t0_ = (st)->clock ? (st)->clock() : 0; if (e_stage_hook) e_stage_hook(stage, 1); __VA_ARGS__; if (e_stage_hook) e_stage_hook(stage, 0); if ((st)->clock) (st)->ticks[stage] += (uint32_t)((st)->clock() - t0_); } while (0)

static void rms_norm(const float *x, const float *g, float *y) {
    t64_rmsnorm(x, g, E_D, y);
}

static bool quantize(const float *x, unsigned cols, e_quant *q) {
    t64_quant tq = {q->act, q->sums, 0.0f, cols};
    bool ok = t64_quantize_act(x, cols, &tq);
    q->scale = tq.scale;
    return ok;
}

static bool gemv_with_quant(e_state *s, const e_backend *be, const e_mat *m, const e_quant *q, float *out) {
    if (be->gemv_tile) return be->gemv_tile(be->ctx ? be->ctx : s,m,q,out);
    bool ok = true;
    TICK(s, S_GEMV, ok = be->gemv(be->ctx ? be->ctx : s, m, q, s->q6));
    if (!ok) return false;
    TICK(s, S_EPI, {
        float f = q->scale / 64.0f;
        unsigned r = 0;
        for (; r + 8 <= m->rows; r += 8) {
            float v0 = (float)s->q6[r + 0] * f;
            float v1 = (float)s->q6[r + 1] * f;
            float v2 = (float)s->q6[r + 2] * f;
            float v3 = (float)s->q6[r + 3] * f;
            float v4 = (float)s->q6[r + 4] * f;
            float v5 = (float)s->q6[r + 5] * f;
            float v6 = (float)s->q6[r + 6] * f;
            float v7 = (float)s->q6[r + 7] * f;
            out[r + 0] = v0;
            out[r + 1] = v1;
            out[r + 2] = v2;
            out[r + 3] = v3;
            out[r + 4] = v4;
            out[r + 5] = v5;
            out[r + 6] = v6;
            out[r + 7] = v7;
        }
        for (; r < m->rows; r++) out[r] = (float)s->q6[r] * f;
    });
    return ok;
}

static bool linear(e_state *s, const e_backend *be, const e_mat *m, const float *x, float *out) {
    e_quant *q = &s->quant;
    bool ok = true;
    TICK(s, S_QUANT, ok = quantize(x, m->cols, q));
    if (!ok) return false;
    return gemv_with_quant(s, be, m, q, out);
}

static void rope(const e_model *m, unsigned pos, float *x, unsigned heads) {
    t64_rope(x, heads, pos, (const float (*)[32])m->rope_cos, (const float (*)[32])m->rope_sin);
}

static bool store_kv(e_state *s, const e_backend *be, unsigned l) {
    t64_kv_store(s->k, s->v, 2, 64, s->pos, (int8_t *)s->kc[l], (float *)s->ks[l], (int8_t *)s->vc[l], (float *)s->vs[l]);
    if (be->sync_out) {
        unsigned p = s->pos;
        for (unsigned h = 0; h < 2; h++) {
            be->sync_out(be->ctx, &s->kc[l][h][(p >> 3) * E_HD * 8], E_HD * 8);
            be->sync_out(be->ctx, &s->vc[l][h][p * E_HD], E_HD);
        }
    }
    return true;
}

static bool __attribute__((aligned(1024), noinline)) attention(e_state *s, const e_backend *be, unsigned l) {
    unsigned n = s->pos + 1;
    bool ok = true;
    TICK(s, S_AQUANT, {
        for (unsigned h = 0; h < E_NH && ok; h++) {
            float mx = 1e-8f;
            for (unsigned d = 0; d < E_HD; d++) { float v = s->q[h * 64 + d]; if (!isfinite(v)) ok = false; float a = fabsf(v); if (a > mx) mx = a; }
            float qs = mx / 8191.0f; s->qscale[h] = qs;
            for (unsigned d = 0; d < E_HD; d++) {
                long c = lrintf(s->q[h * 64 + d] / qs);
                if (c > 8191) c = 8191;
                if (c < -8191) c = -8191;
                s->qcodes[h * 64 + d] = (int16_t)c;
            }
        }
        if (be->sync_out) be->sync_out(be->ctx, s->qcodes, sizeof(s->qcodes));
    });
    if (!ok) return false;
    if (be->attention_core) {
        ok = be->attention_core(be->ctx, s, l);
        if (!ok) return false;
    } else {
    TICK(s, S_AKEY, ok = be->key_dots(be->ctx ? be->ctx : s, l, s->qcodes, s->kdots));
    if (!ok) return false;
    TICK(s, S_ASOFT, {
        for (unsigned h = 0; h < E_NH; h++) {
            const float *ks = s->ks[l][h / 4], *vs = s->vs[l][h / 4];
            float sc[E_CTX], mxs = -3.402823466e+38f;
            for (unsigned t = 0; t < n; t++) {
                float v = (float)s->kdots[h * E_CTX + t] * s->qscale[h];
                v = v * ks[t]; v = v * 0.125f;
                sc[t] = v; if (v > mxs) mxs = v;
            }
            float sum = 0.0f;
            for (unsigned t = 0; t < n; t++) { sc[t] = e_expf(sc[t] - mxs); sum = sum + sc[t]; }
            float maxw = 0.0f;
            for (unsigned t = 0; t < n; t++) { float w = (sc[t] / sum) * vs[t]; sc[t] = w; if (w > maxw) maxw = w; }
            float ws = maxw / 32767.0f;
            if (ws < 1e-12f) ws = 1e-12f;
            s->wscale[h] = ws;
            for (unsigned t = 0; t < n; t++) {
                long c = lrintf(sc[t] / ws); if (c < 0) c = 0; if (c > 32767) c = 32767;
                s->wcodes[h * E_CTX + t] = (int16_t)c;
            }
            memset(s->wcodes + h * E_CTX + n, 0, (E_CTX - n) * sizeof(s->wcodes[0]));
        }
        if (be->sync_out) be->sync_out(be->ctx, s->wcodes, sizeof(s->wcodes));
    });
    TICK(s, S_AVAL, ok = be->value_dots(be->ctx ? be->ctx : s, l, s->wcodes, s->vdots));
    if (!ok) return false;
    }
    TICK(s, S_AFIN, {
        for (unsigned h = 0; h < E_NH; h++)
            for (unsigned d = 0; d < E_HD; d++) s->a[h * 64 + d] = (float)s->vdots[h * E_HD + d] * s->wscale[h];
    });
    return true;
}

int e_step(const e_model *m, e_state *s, const e_backend *be, unsigned token, bool want_logits) {
    if (!m || !m->g3_router_asset) return -1; /* no synthetic-router fallback */
    if (token >= E_VOCAB || s->pos >= E_CTX) return -1;
    l10_pos=s->pos;
    if (m->g3_router_asset && s->pos == 0) {
        float tmp[E_D];
        if (!g3_trained_route(m->g3_router_asset,E_D,E_LAYERS,X5V6_MOE_E,
                              m->g3_router_asset,true,1e-6f,tmp,s->moe_next,s->g3_gate_next)) return -1;
        if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,0,s->moe_next,E_LAYERS);
    }
    memcpy(s->moe_current, s->moe_next, E_LAYERS);
    if (m->g3_router_asset) memcpy(s->g3_gate_current,s->g3_gate_next,sizeof s->g3_gate_current);
    TICK(s, S_EMBED, {
        if (m->g3_read_input) {
            if (!m->g3_read_input(m->g3_input_ctx, token, s->x)) return -1;
        } else {
            for (unsigned c = 0; c < E_D; c++) {
                float sc = (float)e_scale_q15(&m->emb, token, c / 64) / 32768.0f;
                s->x[c] = (float)e_code(&m->emb, token, c) * sc;
            }
        }
    });
    unsigned step_base = 0;
    unsigned layers_per_group = m->n_layers / m->n_groups;
    for (unsigned g = 0; g < m->n_groups; ++g) {
        if (m->is_streamed && be->stream_group && !be->stream_group(be->ctx, (e_model *)m, g)) return -1;
        for (unsigned r = 0; r < m->loops_per_group[g]; r++)
        for (unsigned l = 0; l < layers_per_group; l++) {
            unsigned layer = g * layers_per_group + l;
            if (m->is_streamed && be->prepare_layer && !be->prepare_layer(be->ctx, (e_model *)m, g, l)) return -1;
            if (be->moe_select && !be->moe_select(be->ctx, (e_model *)m, s, layer)) return -1;
            const e_mat *W = m->w[layer];
            const float *se = m->step_embed[step_base + r * layers_per_group + l];
            TICK(s, S_EMBED, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + se[d]);
            bool ok = true;
            TICK(s, S_NORM, {
                t64_quant tq_attn = {s->quant.act, s->quant.sums, 0.0f, E_D};
                ok = t64_norm_quant(s->x, m->attn_norm[layer], E_D, &tq_attn, s->n);
                s->quant.scale = tq_attn.scale;
            });
            if (!ok) return -1;
            if (!gemv_with_quant(s, be, &W[M_WQ], &s->quant, s->q)) return -1;
            if (r == 0) {
                if (!gemv_with_quant(s, be, &W[M_WK], &s->quant, s->k) || !gemv_with_quant(s, be, &W[M_WV], &s->quant, s->v)) return -1;
            }
            TICK(s, S_ROPE, { rope(m, s->pos, s->q, E_NH); if (r == 0) rope(m, s->pos, s->k, E_NKV); });
            if (r == 0) TICK(s, S_KVSTORE, store_kv(s, be, layer));
            if (!attention(s, be, layer)) return -1;
            if (!linear(s, be, &W[M_WO], s->a, s->o)) return -1;
            TICK(s, S_ACT, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d]);
            TICK(s, S_NORM, {
                t64_quant tq_ffn = {s->quant.act, s->quant.sums, 0.0f, E_D};
                ok = t64_norm_quant(s->x, m->ffn_norm[layer], E_D, &tq_ffn, s->n);
                s->quant.scale = tq_ffn.scale;
            });
            if (!ok) return -1;
            if (be->ffn_gate_up) {
                if (!be->ffn_gate_up(be->ctx, m, s, layer)) return -1;
            } else {
            if (!gemv_with_quant(s, be, &W[M_WG], &s->quant, s->gate) || !gemv_with_quant(s, be, &W[M_WU], &s->quant, s->up)) return -1;
            TICK(s, S_ACT, {
                t64_swiglu(s->gate, s->up, E_F, s->ff);
            });
            }
            if (!linear(s, be, &W[M_WD], s->ff, s->down)) return -1;
            if (be->shared_retire) be->shared_retire(be->ctx);
            if (m->g3_router_asset) memcpy(s->g3_shared,s->down,sizeof s->g3_shared);
            else TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));
            /* The next token's routes are derived from the first resident
             * (attention+shared FFN) pass, BEFORE its routed expert. */
            if (g == 0 && r == 0 && l == 0) {
                if (m->g3_router_asset) {
                    float src[E_D], tmp[E_D];
                    for (unsigned d=0;d<E_D;++d) src[d]=s->x[d]+s->g3_shared[d];
                    if (!g3_trained_route(m->g3_router_asset,E_D,E_LAYERS,X5V6_MOE_E,
                                          src,false,1e-6f,tmp,s->moe_next,s->g3_gate_next)) return -1;
                    if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,s->pos+1u,s->moe_next,E_LAYERS);
                } else {
                if (!x5v6_moe_routes(s->x, E_LAYERS, X5V6_MOE_E, s->moe_next)) return -1;
                if (be->moe_routes_ready)
                    be->moe_routes_ready(be->ctx, s->pos + 1u, s->moe_next, E_LAYERS);
                }
            }
            /* Both FFNs consume the SAME normalized input. linear() overwrites
             * s->quant for the shared down matrix; reconstruct its integer
             * activation for the expert's gate/up path. */
            if (!quantize(s->n, E_D, &s->quant)) return -1;
            const e_mat *EX = m->moe_w[layer];
            if (be->ffn_expert_cached) {
                if (!be->ffn_expert_cached(be->ctx,m,s,layer)) return -1;
            } else {
                if (!gemv_with_quant(s, be, &EX[0], &s->quant, s->gate) ||
                    !gemv_with_quant(s, be, &EX[1], &s->quant, s->up)) return -1;
                TICK(s, S_ACT, t64_swiglu(s->gate, s->up, X5V6_MOE_EXPERT, s->ff));
            }
            if (!linear(s, be, &EX[2], s->ff, s->down)) return -1;
            if (m->g3_router_asset) {
                TICK(s, S_ACT, for (unsigned d=0;d<E_D;++d) {
                    float routed=s->down[d]*s->g3_gate_current[layer];
                    float ffn=s->g3_shared[d]+routed;
                    s->x[d]=s->x[d]+ffn;
                });
            } else TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));
        }
        step_base += m->loops_per_group[g] * layers_per_group;
    }
    if (m->is_streamed && be->token_end && !be->token_end(be->ctx, (e_model *)m)) return -1;
    s->pos++;
    if (!want_logits) return 0;
    {
        e_quant *q = &s->quant; bool ok = true;
        TICK(s, S_NORM, {
            t64_quant tq_final = {q->act, q->sums, 0.0f, E_D};
            ok = t64_norm_quant(s->x, m->final_norm, E_D, &tq_final, s->n);
            q->scale = tq_final.scale;
        });
        if (!ok) return -1;
        if (m->g3_read_input) {
            int best = -1;
            float rank[G3_HEAD_RANK];
            TICK(s, S_HEAD, best = g3_rank_head(be, s, &m->g3_head_a, &m->g3_head_b,
                                               q, s->q6, rank, s->logits));
            return best;
        }
        TICK(s, S_HEAD, ok = be->gemv(be->ctx ? be->ctx : s, &m->emb, q, s->q6));
        if (!ok) return -1;
        int best = 0;
        TICK(s, S_EPI, {
            float f = q->scale / 64.0f;
            int best_q = s->q6[0];
            for (unsigned r = 0; r < E_VOCAB; r += 4) {
                int q0 = s->q6[r + 0];
                int q1 = s->q6[r + 1];
                int q2 = s->q6[r + 2];
                int q3 = s->q6[r + 3];
                s->logits[r + 0] = (float)q0 * f;
                s->logits[r + 1] = (float)q1 * f;
                s->logits[r + 2] = (float)q2 * f;
                s->logits[r + 3] = (float)q3 * f;
                if (q0 > best_q) { best_q = q0; best = (int)(r + 0); }
                if (q1 > best_q) { best_q = q1; best = (int)(r + 1); }
                if (q2 > best_q) { best_q = q2; best = (int)(r + 2); }
                if (q3 > best_q) { best_q = q3; best = (int)(r + 3); }
            }
        });
        return best;
    }
}
