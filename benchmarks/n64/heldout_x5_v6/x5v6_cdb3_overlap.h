/* Opt-in CPU/RSP overlap for the streamed CDB3 (C2K) MoE decoder. Two independent switches:
 *   X5V6_CDB3_OVL_ATTN  W7 P1 head pipeline: softmax(h) on the CPU while the RSP runs value(h-1) and key(h+1).
 *   X5V6_CDB3_OVL_FFN   gate/up row chunks: unpack + epilogue + SwiGLU of chunk k while the RSP runs chunk k+1,
 *                       for the shared FFN and for the routed expert.
 * Bit-exact by construction: same arithmetic, different order. Every RSP command is complete before a hook returns,
 * so nothing here reads a ring slot after its layer pass, and no GEMV is issued before stream_prepare_layer has fenced
 * the pass (chain.finalized > k needs the shared AND the expert DMA of load k). No PI DMA is issued here.
 * Results land in the existing guarded `raw` scratch (no extra RDRAM). The builder strips the include when both are off. */
#ifndef X5V6_CDB3_OVERLAP_H
#define X5V6_CDB3_OVERLAP_H
#ifndef X5V6_CDB3_OVL_ATTN
#define X5V6_CDB3_OVL_ATTN 0
#endif
#ifndef X5V6_CDB3_OVL_FFN
#define X5V6_CDB3_OVL_FFN 0
#endif

/* Copied verbatim from w7_overlap_v1/w7_pipe.h (P1 pipeline, softmax head, epilogue). That header cannot be included:
 * its unused P3 code needs e_mat.scale_exp, which the pinned staged e2e core does not have. */
/* ---- P1: attention head pipeline ----
 * RSP queue order: K0 K1 | V0 K2 | V1 K3 | ... | V5 K7 | V6 | V7.  CPU: softmax(h) runs while the RSP computes
 * V(h-1) and K(h+1).  V(h) is issued only after softmax(h) wrote head h's weight codes (and wrote them back). */
typedef struct {
    void *ctx;
    bool (*key_issue)(void *ctx, unsigned h);
    bool (*key_wait)(void *ctx, unsigned h);   /* key(h) complete, its dots are in s->kdots */
    bool (*softmax)(void *ctx, unsigned h);    /* needs key(h); leaves head h's wcodes written back */
    bool (*val_issue)(void *ctx, unsigned h);  /* needs softmax(h) */
    bool (*val_wait)(void *ctx, unsigned h);   /* value(h) complete, its dots are in s->vdots */
} w7_attn_ops;

static inline bool w7_attn_pipeline(const w7_attn_ops *o) {
    if (!o->key_issue(o->ctx, 0) || !o->key_issue(o->ctx, 1)) return false;
    for (unsigned h = 0; h < E_NH; ++h) {
        if (!o->key_wait(o->ctx, h) || !o->softmax(o->ctx, h) || !o->val_issue(o->ctx, h)) return false;
        if (h + 2 < E_NH && !o->key_issue(o->ctx, h + 2)) return false;
        if (h >= 1 && !o->val_wait(o->ctx, h - 1)) return false;
    }
    return o->val_wait(o->ctx, E_NH - 1);
}

/* One head of attention softmax + weight quantization: e2e_core.c attention() ASOFT loop body, unchanged. */
static inline void w7_softmax_head(e_state *s, unsigned l, unsigned h) {
    unsigned n = s->pos + 1;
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
    for (unsigned t = 0; t < E_CTX; t++) {
        long c = 0;
        if (t < n) { c = lrintf(sc[t] / ws); if (c < 0) c = 0; if (c > 32767) c = 32767; }
        s->wcodes[h * E_CTX + t] = (int16_t)c;
    }
}

/* gemv_with_quant() epilogue, unchanged arithmetic, applied to a row range. */
static inline void w7_epilogue(const int32_t *q6, float f, float *out, unsigned rows) {
    for (unsigned r = 0; r < rows; r++) out[r] = (float)q6[r] * f;
}


static bool c3o_wait(rspq_syncpoint_t sp, unsigned kind, unsigned part) {
    uint64_t spent = 0;
    bool ok = w7_sp_wait(sp, &spent);
    cdb3_rsp_wait += (uint32_t)spent;
    if (!ok) X5_STEP_FAIL("cdb3_overlap_rsp_timeout", "kind=%u,part=%u", kind, part);
    return ok;
}

#if X5V6_CDB3_OVL_ATTN
/* raw[]: E_NH key-dot blocks, then E_NH value-dot blocks. */
enum { C3O_V_OFF = E_NH * E_CTX * 2 };
_Static_assert((C3O_V_OFF + E_NH * E_HD * 2) * sizeof(uint16_t) <= DOT_BYTES, "attention overlap scratch");
_Static_assert(E_NH == 8 && E_NKV == 2, "head h uses KV head h/4");
static rspq_syncpoint_t c3o_ks[E_NH], c3o_vs[E_NH];
static e_state *c3o_s;
static unsigned c3o_kv;                 /* effective step: the KV bank is per loop pass, not per physical layer */

static bool c3o_key_issue(void *ctx, unsigned h) {
    (void)ctx;
    rspq_write(kv_overlay, 0, w7_phys24(c3o_s->kc[c3o_kv][h / 4]), w7_phys24(c3o_s->qcodes + h * E_HD),
               w7_phys24(raw + h * E_CTX * 2), E_CTX);
    c3o_ks[h] = w7_sp_new();
    return true;
}
static bool c3o_key_wait(void *ctx, unsigned h) {
    (void)ctx;
    if (!c3o_wait(c3o_ks[h], 1, h)) return false;
    kernel_cache_inv(raw + h * E_CTX * 2, E_CTX * 4u);
    unpack_dots(raw + h * E_CTX * 2, E_CTX, c3o_s->kdots + h * E_CTX);
    return true;
}
static bool c3o_softmax(void *ctx, unsigned h) {
    (void)ctx;
    uint32_t t0 = TICKS_READ();
    w7_softmax_head(c3o_s, c3o_kv, h);
    kernel_cache_wb(c3o_s->wcodes + h * E_CTX, E_CTX * sizeof(int16_t));
    c3o_s->ticks[S_ASOFT] += (uint32_t)(TICKS_READ() - t0);
    return true;
}
static bool c3o_val_issue(void *ctx, unsigned h) {
    (void)ctx;
    rspq_write(kv_overlay, 1, w7_phys24(c3o_s->vc[c3o_kv][h / 4]), w7_phys24(c3o_s->wcodes + h * E_CTX),
               w7_phys24(raw + C3O_V_OFF + h * E_HD * 2), E_CTX);
    c3o_vs[h] = w7_sp_new();
    return true;
}
static bool c3o_val_wait(void *ctx, unsigned h) {
    (void)ctx;
    if (!c3o_wait(c3o_vs[h], 2, h)) return false;
    kernel_cache_inv(raw + C3O_V_OFF + h * E_HD * 2, E_HD * 4u);
    unpack_dots(raw + C3O_V_OFF + h * E_HD * 2, E_HD, c3o_s->vdots + h * E_HD);
    return true;
}
static bool c3o_attention(void *ctx, void *s, unsigned kv_step) {
    (void)ctx;
    c3o_s = (e_state *)s; c3o_kv = kv_step;
    const w7_attn_ops ops = {NULL, c3o_key_issue, c3o_key_wait, c3o_softmax, c3o_val_issue, c3o_val_wait};
    return w7_attn_pipeline(&ops);
}
#endif

#if X5V6_CDB3_OVL_FFN
/* Rows per RSP command. C2K weights are column-group-major over ALL rows, so a row window needs the kernel's pitch
 * word (a3 = rows | total_rows << 16; staged rsp_scaled_i4.S patch). 128 halves the syncpoints of 64; 192 is coarser. */
#ifndef X5V6_CDB3_FFN_CHUNK
#define X5V6_CDB3_FFN_CHUNK 128
#endif
enum { C3O_CHUNK = X5V6_CDB3_FFN_CHUNK, C3O_MAXROWS = E_F > X5V6_MOE_EXPERT ? E_F : X5V6_MOE_EXPERT,
       C3O_MAXCHUNKS = (C3O_MAXROWS + C3O_CHUNK - 1) / C3O_CHUNK };
_Static_assert(C3O_CHUNK >= 32 && C3O_CHUNK % 32 == 0, "kernel emits 32 rows at a time");
_Static_assert(2 * C3O_MAXROWS * 4 <= DOT_BYTES && 2 * C3O_MAXROWS <= E_VOCAB, "raw / q6 scratch");

static void c3o_ffn_cmd(const e_mat *m, const e_quant *q, unsigned r, unsigned n, uint16_t *dst) {
    rspq_write(scaled_overlay, 1, w7_phys24(m->codes + r * 32u), w7_phys24(q->act), w7_phys24(dst + r * 2u),
               n | (m->rows << 16), w7_phys24(m->scales + r / 4u), w7_phys24(q->sums), m->cols / 64, 0);
}
static bool c3o_ffn_pair(e_state *s, const e_mat *wg, const e_mat *wu, unsigned rows) {
    rspq_syncpoint_t sp[C3O_MAXCHUNKS];
    uint16_t *g = raw, *u = raw + rows * 2u;
    const float f = s->quant.scale / 64.0f;
    if (wg->rows != rows || wu->rows != rows || wg->cols != E_D || wu->cols != E_D ||
        rows % 32u || rows > C3O_MAXROWS) return false;
    kernel_cache_wb(s->quant.act, E_D * sizeof(int16_t));
    kernel_cache_wb(s->quant.sums, (E_D / 64) * sizeof(int32_t));
    for (unsigned r = 0, c = 0; r < rows; r += C3O_CHUNK, ++c) {
        unsigned n = rows - r < C3O_CHUNK ? rows - r : C3O_CHUNK;
        c3o_ffn_cmd(wg, &s->quant, r, n, g);
        c3o_ffn_cmd(wu, &s->quant, r, n, u);
        sp[c] = w7_sp_new();
    }
    for (unsigned r = 0, c = 0; r < rows; r += C3O_CHUNK, ++c) {
        unsigned n = rows - r < C3O_CHUNK ? rows - r : C3O_CHUNK;
        if (!c3o_wait(sp[c], 3, c)) return false;
        kernel_cache_inv(g + r * 2u, n * 4u);
        kernel_cache_inv(u + r * 2u, n * 4u);
        unpack_dots(g + r * 2u, n, s->q6 + r);
        unpack_dots(u + r * 2u, n, s->q6 + rows + r);
        uint32_t t0 = TICKS_READ();
        w7_epilogue(s->q6 + r, f, s->gate + r, n);
        w7_epilogue(s->q6 + rows + r, f, s->up + r, n);
        uint32_t t1 = TICKS_READ();
        t64_swiglu(s->gate + r, s->up + r, n, s->ff + r);
        s->ticks[S_EPI] += (uint32_t)(t1 - t0);
        s->ticks[S_ACT] += (uint32_t)(TICKS_READ() - t1);
    }
    return true;
}
static bool c3o_shared_gate_up(void *ctx, const void *mp, void *sp, unsigned layer) {
    (void)ctx;
    const e_model *m = (const e_model *)mp;
    return c3o_ffn_pair((e_state *)sp, &m->w[layer][M_WG], &m->w[layer][M_WU], E_F);
}
static bool c3o_expert_gate_up(void *ctx, const void *mp, void *sp, unsigned layer) {
    (void)ctx;
    const e_model *m = (const e_model *)mp;
    return c3o_ffn_pair((e_state *)sp, &m->moe_w[layer][0], &m->moe_w[layer][1], X5V6_MOE_EXPERT);
}
#endif
#endif
