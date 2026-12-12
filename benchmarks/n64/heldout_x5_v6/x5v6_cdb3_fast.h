/* Opt-in fast decode step for the streamed CDB3 (C2K) MoE model: the arithmetic of e2e_core.c e_step(), bit for bit,
 * with the CPU work fused and (from level 4) moved into time the RSP is busy. Staged only by
 * build_cdb3_console.py --cpu-fast LEVEL, which also needs both overlap switches (row-window GEMV command).
 *   2  fused loops (unpack + scale + next use), one FFN-input quantization, norms decoded once per prompt
 *   3  key/value dots and unpacking limited to the positions in use (staged rsp_attention_kv.S patch)
 *   4  Q/K/V and head post-processing while the RSP computes the next part; router runs inside RSP waits
 *   5  the routed expert's gate/up queue behind the shared FFN's, so the RSP never waits for SwiGLU or quantization
 *   6  softmax weights without per-position divides, and the faster exp (x5v6_expf.h)
 * (level 1 is only the lrintf -> round.w.s change in t64_kernels.h.)
 * Why these are exact:
 *  - every float op, its operands and the order of every running sum are those of e_step(); only loops are merged.
 *  - round.w.s is nearest-even, the mode lrintf ran in; inputs are finite and below 2^31.
 *  - clamps after a quantizer whose scale is max|x|/N cannot fire: |x/scale| <= N(1 + 3 ulp), which rounds to <= N.
 *  - the expert's input codes are the shared FFN's input codes (e_step re-quantizes the same 512 floats).
 *  - key dots past pos are never read; value weights past pos are zero.
 * Every RSP command that reads a ring slot is complete before the pass ends. */
#ifndef X5V6_CDB3_FAST_H
#define X5V6_CDB3_FAST_H
#if X5V6_CDB3_FAST >= 2
#define C3F_HOT static __attribute__((noinline, section(".text.c3f")))
#define C3F_PIPE (X5V6_CDB3_FAST >= 4)
#define C3F_CHAIN (X5V6_CDB3_FAST >= 5)
_Static_assert(E_D == 512 && E_NH == 8 && E_HD == 64 && E_NKV == 2, "C2K shape");

/* RSP result areas inside the guarded raw[] scratch, in bytes; all 64-byte aligned. */
enum { C3F_KD = 0, C3F_VD = E_NH * E_CTX * 4, C3F_Q = C3F_VD + 2048, C3F_K = C3F_Q + 2048, C3F_V = C3F_K + 512,
       C3F_O = C3F_V + 512, C3F_G = C3F_O + 2048, C3F_U = C3F_G + C3O_MAXROWS * 4, C3F_EG = C3F_U + C3O_MAXROWS * 4,
       C3F_EU = C3F_EG + C3O_MAXROWS * 4, C3F_D = C3F_EU + C3O_MAXROWS * 4, C3F_ED = C3F_D + 2048, C3F_END = C3F_ED + 2048 };
_Static_assert((int)C3F_END <= (int)DOT_BYTES && (int)E_VOCAB * 4 <= (int)DOT_BYTES, "raw scratch");
#define C3F_RAW(off) (raw + (off) / 2)

static e_quant c3f_qd __attribute__((aligned(16))), c3f_qe __attribute__((aligned(16)));

static inline int32_t c3f_dot(const uint16_t *d, unsigned j) { return (int32_t)(((uint32_t)d[8 + j] << 16) | d[j]); }
/* GCC moves the sign bit through an integer register for fabsf()/negation; these are one FPU cycle. Finite inputs only. */
static inline float c3f_abs(float x) { float y; __asm__("abs.s %0,%1" : "=f"(y) : "f"(x)); return y; }
static inline float c3f_neg(float x) { float y; __asm__("neg.s %0,%1" : "=f"(y) : "f"(x)); return y; }
/* The libdragon flags pattern-fill automatic arrays; these are always written before they are read. */
#define C3F_UNINIT __attribute__((uninitialized))
static inline bool c3f_finite(float f) { uint32_t u; memcpy(&u, &f, 4); return (u & 0x7f800000u) != 0x7f800000u; }

/* ---- next-token router, run in small pieces inside RSP waits (x5v6_cdb3_route_vec, same order of every sum) ---- */
static struct { unsigned active, l, e, d, best, pos; float sum, logits[X5V6_CDB3_EXPERTS], h[E_D]; } c3f_job;
C3F_HOT void c3f_job_step(void) {
    const float *w = x5v6_cdb3_router[c3f_job.l][c3f_job.e] + c3f_job.d, *h = c3f_job.h + c3f_job.d;
    float sum = c3f_job.sum;
    for (unsigned i = 0; i < 64; i += 4) {
        float p0 = w[i] * h[i], p1 = w[i + 1] * h[i + 1], p2 = w[i + 2] * h[i + 2], p3 = w[i + 3] * h[i + 3];
        sum += p0; sum += p1; sum += p2; sum += p3;
    }
    c3f_job.sum = sum;
    if ((c3f_job.d += 64) < E_D) return;
    unsigned e = c3f_job.e;
    c3f_job.logits[e] = sum; c3f_job.sum = 0.0f; c3f_job.d = 0;
    if (e == 0 || sum > c3f_job.logits[c3f_job.best]) c3f_job.best = e;
    if (++c3f_job.e < X5V6_CDB3_EXPERTS) return;
    float denom = 0.0f;
    for (e = 0; e < X5V6_CDB3_EXPERTS; ++e) denom += e_expf(c3f_job.logits[e] - c3f_job.logits[c3f_job.best]);
    float p = denom > 0.0f ? 1.0f / denom : 1.0f;
    int q = (int)(p * (float)X5V6_CDB3_GATE_Q + 0.5f);
    if (q < 0) q = 0;
    if (q > X5V6_CDB3_GATE_Q) q = X5V6_CDB3_GATE_Q;
    state.moe_next[c3f_job.l] = (uint8_t)c3f_job.best;
    state.moe_gate_next[c3f_job.l] = (float)q * (1.0f / (float)X5V6_CDB3_GATE_Q);
    c3f_job.e = 0; c3f_job.best = 0;
    if (++c3f_job.l < E_LAYERS) return;
    c3f_job.active = 0;
    moe_routes_ready(&stream, c3f_job.pos, state.moe_next, E_LAYERS);
}
static bool c3f_routes_begin(const float *x) {
    float ss = 0.0f;
    if (!x5v6_cdb3_bound) return false;
    for (unsigned d = 0; d < E_D; ++d) ss += x[d] * x[d];
    float inv = 1.0f / sqrtf(ss * (1.0f / (float)E_D) + X5V6_CDB3_EPS);
    for (unsigned d = 0; d < E_D; ++d) c3f_job.h[d] = x[d] * inv * x5v6_cdb3_early_norm[d];
    c3f_job.l = c3f_job.e = c3f_job.d = c3f_job.best = 0; c3f_job.sum = 0.0f; c3f_job.pos = state.pos + 1u;
    c3f_job.active = 1;
    return true;
}

/* ---- RSP ---- */
C3F_HOT bool c3f_wait(rspq_syncpoint_t sp, unsigned kind) {
    if (rspq_syncpoint_check(sp)) return true;
    uint32_t t0 = TICKS_READ();
    while (!rspq_syncpoint_check(sp)) {
        if (C3F_PIPE && c3f_job.active) c3f_job_step();
        if (w7_expired(t0, (uint32_t)TICKS_FROM_MS(W7_RSP_TIMEOUT_MS))) {
            X5_STEP_FAIL("cdb3_fast_rsp_timeout", "kind=%u", kind);
            return false;
        }
    }
    cdb3_rsp_wait += (uint32_t)(TICKS_READ() - t0);
    return true;
}
static inline void c3f_publish(const e_quant *q, unsigned cols) {
    data_cache_hit_writeback(q->act, cols * sizeof(int16_t));
    data_cache_hit_writeback(q->sums, cols / 64 * sizeof(int32_t));
}
static inline const uint16_t *c3f_result(unsigned off, unsigned rows) {
    uint16_t *p = C3F_RAW(off);
    data_cache_hit_invalidate(p, rows * 4u);
    return p;
}

/* ---- fused float loops ---- */
/* Integer codes of y[0..n) for a vector whose largest magnitude is amax (>= 1e-8). */
C3F_HOT bool c3f_codes(const float *y, unsigned n, float amax, e_quant *q) {
    if (!c3f_finite(amax)) return false;
    q->scale = amax / 8191.0f;
    float inv = 1.0f / q->scale;
    int16_t *a = q->act;
    for (unsigned g = 0; g < n / 64; ++g) {
        int32_t sum = 0;
        for (unsigned j = 0; j < 64; j += 4, y += 4, a += 4) {
            int32_t a0 = (int32_t)lrintf(y[0] * inv), a1 = (int32_t)lrintf(y[1] * inv);
            int32_t a2 = (int32_t)lrintf(y[2] * inv), a3 = (int32_t)lrintf(y[3] * inv);
            a[0] = (int16_t)a0; a[1] = (int16_t)a1; a[2] = (int16_t)a2; a[3] = (int16_t)a3;
            sum += a0 + a1 + a2 + a3;
        }
        q->sums[g] = sum;
    }
    return true;
}
C3F_HOT bool c3f_quantize(const float *x, unsigned n, e_quant *q) {
    float m = 1e-8f;
    for (unsigned i = 0; i < n; ++i) {
        if (!c3f_finite(x[i])) return false;
        float a = c3f_abs(x[i]); if (a > m) m = a;
    }
    return c3f_codes(x, n, m, q);
}
/* RMSNorm(x)*g quantized into state.quant; s = sum of x*x in index order. */
C3F_HOT bool c3f_norm_quant(const float *x, const float *g, float s) {
    if (!c3f_finite(s)) return false;
    float inv = 1.0f / sqrtf(s / (float)E_D + 1e-6f), m = 1e-8f;
    float *y = state.n;
    for (unsigned i = 0; i < E_D; i += 4) {
        float y0 = (x[i] * inv) * g[i], y1 = (x[i + 1] * inv) * g[i + 1];
        float y2 = (x[i + 2] * inv) * g[i + 2], y3 = (x[i + 3] * inv) * g[i + 3];
        y[i] = y0; y[i + 1] = y1; y[i + 2] = y2; y[i + 3] = y3;
        y0 = c3f_abs(y0); y1 = c3f_abs(y1); y2 = c3f_abs(y2); y3 = c3f_abs(y3);
        if (y0 > m) m = y0;
        if (y1 > m) m = y1;
        if (y2 > m) m = y2;
        if (y3 > m) m = y3;
    }
    return c3f_codes(y, E_D, m, &state.quant);
}
static inline float c3f_sumsq(const float *x) {
    float s = 0.0f;
    for (unsigned d = 0; d < E_D; ++d) s += x[d] * x[d];
    return s;
}
C3F_HOT float c3f_add_sumsq(float *x, const float *se) {
    float s = 0.0f;
    for (unsigned i = 0; i < E_D; i += 4) {
        float x0 = x[i] + se[i], x1 = x[i + 1] + se[i + 1], x2 = x[i + 2] + se[i + 2], x3 = x[i + 3] + se[i + 3];
        x[i] = x0; x[i + 1] = x1; x[i + 2] = x2; x[i + 3] = x3;
        s += x0 * x0; s += x1 * x1; s += x2 * x2; s += x3 * x3;
    }
    return s;
}
/* x += out, returning s + x*x ; out = dots * f */
C3F_HOT float c3f_add_dots_sumsq(float *x, const uint16_t *r, unsigned rows, float f, float s) {
    for (unsigned i = 0; i < rows; i += 8, r += 16, x += 8)
        for (unsigned j = 0; j < 8; j += 2) {
            float v0 = x[j] + (float)c3f_dot(r, j) * f, v1 = x[j + 1] + (float)c3f_dot(r, j + 1) * f;
            x[j] = v0; x[j + 1] = v1;
            s += v0 * v0; s += v1 * v1;
        }
    return s;
}
C3F_HOT void c3f_add_dots(float *x, const uint16_t *r, unsigned rows, float f) {
    for (unsigned i = 0; i < rows; i += 8, r += 16, x += 8)
        for (unsigned j = 0; j < 8; j += 2) {
            x[j] = x[j] + (float)c3f_dot(r, j) * f;
            x[j + 1] = x[j + 1] + (float)c3f_dot(r, j + 1) * f;
        }
}
C3F_HOT void c3f_add_dots_gated(float *x, const uint16_t *r, unsigned rows, float f, float gate) {
    for (unsigned i = 0; i < rows; i += 8, r += 16, x += 8)
        for (unsigned j = 0; j < 8; j += 2) {
            x[j] = x[j] + gate * ((float)c3f_dot(r, j) * f);
            x[j + 1] = x[j + 1] + gate * ((float)c3f_dot(r, j + 1) * f);
        }
}
C3F_HOT float c3f_floats(const uint16_t *r, unsigned rows, float f, float *out, float m) {
    for (unsigned i = 0; i < rows; i += 8, r += 16, out += 8)
        for (unsigned j = 0; j < 8; ++j) {
            float v = (float)c3f_dot(r, j) * f;
            out[j] = v;
            v = c3f_abs(v); if (v > m) m = v;
        }
    return m;
}
/* SwiGLU of one row window straight from the RSP dots; returns the running max |ff|. */
C3F_HOT float c3f_swiglu(const uint16_t *g, const uint16_t *u, unsigned rows, float f, float *ff, float m) {
    for (unsigned i = 0; i < rows; i += 8, g += 16, u += 16, ff += 8)
        for (unsigned j = 0; j < 8; ++j) {
            float gv = (float)c3f_dot(g, j) * f, uv = (float)c3f_dot(u, j) * f, na = c3f_neg(gv);
            if (na > 87.0f) na = 87.0f;
            float v = (gv / (1.0f + t64_expf(na))) * uv;
            ff[j] = v;
            v = c3f_abs(v); if (v > m) m = v;
        }
    return m;
}

/* ---- attention ---- */
/* One query head: scale, rotate, quantize; returns false on a non-finite value. */
C3F_HOT bool c3f_q_head(unsigned h, const uint16_t *r, float f) {
    float a[E_HD] C3F_UNINIT, m = 1e-8f;
    const float *cs = model.rope_cos[state.pos], *sn = model.rope_sin[state.pos];
    for (unsigned i = 0; i < E_HD; i += 8, r += 16)
        for (unsigned j = 0; j < 8; ++j) a[i + j] = (float)c3f_dot(r, j) * f;
    for (unsigned j = 0; j < 32; ++j) {
        float p = a[j], q = a[j + 32], c = cs[j], s = sn[j];
        float v0 = p * c - q * s, v1 = q * c + p * s;
        a[j] = v0; a[j + 32] = v1;
        v0 = c3f_abs(v0); if (v0 > m) m = v0;
        v1 = c3f_abs(v1); if (v1 > m) m = v1;
    }
    if (!c3f_finite(m)) return false;
    float qs = m / 8191.0f;
    state.qscale[h] = qs;
    int16_t *o = state.qcodes + h * E_HD;
    for (unsigned d = 0; d < E_HD; ++d) o[d] = (int16_t)lrintf(a[d] / qs);
    data_cache_hit_writeback(o, E_HD * sizeof(int16_t));
    return true;
}
#if X5V6_CDB3_FAST >= 3
#define C3F_KN(n) (((n) + 7u) & ~7u)
#define C3F_VN(n) (((n) + 15u) & ~15u)
#else
#define C3F_KN(n) ((unsigned)E_CTX)
#define C3F_VN(n) ((unsigned)E_CTX)
#endif
C3F_HOT void c3f_softmax(unsigned kv, unsigned h, const uint16_t *r, unsigned n) {
    const float *ks = state.ks[kv][h / 4], *vs = state.vs[kv][h / 4];
#if X5V6_CDB3_FAST >= 6
    static float sc[E_CTX] __attribute__((aligned(16))), av[E_CTX] __attribute__((aligned(16)));
    float mxs = -3.402823466e+38f;
    const float qs = state.qscale[h] * 0.125f;   /* a power of two: the same bits as scaling last */
    for (unsigned i = 0; i < n; i += 8, r += 16) {
        unsigned stop = n - i < 8 ? n - i : 8;
        for (unsigned j = 0; j < stop; ++j) {
            float v = ((float)c3f_dot(r, j) * qs) * ks[i + j];
            sc[i + j] = v; if (v > mxs) mxs = v;
        }
    }
#else
    float sc[E_CTX] C3F_UNINIT, mxs = -3.402823466e+38f, qs = state.qscale[h];
    for (unsigned t = 0; t < n; r += 8) {
        unsigned stop = n - t < 8 ? n - t : 8;
        for (unsigned j = 0; j < stop; ++j, ++t, ++r) {
            float v = (float)c3f_dot(r, 0) * qs;
            v = v * ks[t]; v = v * 0.125f;
            sc[t] = v; if (v > mxs) mxs = v;
        }
    }
#endif
#if X5V6_CDB3_FAST >= 6
    int16_t *o = state.wcodes + h * E_CTX;
    state.wscale[h] = x5v6_softmax_codes(sc, av, n, mxs, vs, o);
    unsigned t = n, end = C3F_VN(n);
#else
    float sum = 0.0f;
    for (unsigned t = 0; t < n; ++t) { float e = t64_expf(sc[t] - mxs); sc[t] = e; sum = sum + e; }
    float maxw = 0.0f;
    for (unsigned t = 0; t < n; ++t) { float w = (sc[t] / sum) * vs[t]; sc[t] = w; if (w > maxw) maxw = w; }
    float ws = maxw / 32767.0f;
    if (ws < 1e-12f) ws = 1e-12f;
    state.wscale[h] = ws;
    int16_t *o = state.wcodes + h * E_CTX;
    unsigned t = 0, end = C3F_VN(n);
    for (; t < n; ++t) o[t] = (int16_t)lrintf(sc[t] / ws);
#endif
    for (; t < end; ++t) o[t] = 0;
    data_cache_hit_writeback(o, end * sizeof(int16_t));
}
static bool c3f_attention(const e_mat *W, unsigned kv, float f) {
    e_state *s = &state;
    const unsigned n = s->pos + 1, kn = C3F_KN(n), vn = C3F_VN(n), p = s->pos;
    const unsigned qrows = C3F_PIPE ? 128 : E_QD;
    rspq_syncpoint_t spq[E_QD / 128] C3F_UNINIT, spkv, spk[E_NH] C3F_UNINIT, spv[E_NH] C3F_UNINIT;
    c3f_publish(&s->quant, E_D);
    c3o_ffn_cmd(&W[M_WK], &s->quant, 0, 128, C3F_RAW(C3F_K));
    if (!C3F_PIPE && !c3f_wait(w7_sp_new(), 1)) return false;
    c3o_ffn_cmd(&W[M_WV], &s->quant, 0, 128, C3F_RAW(C3F_V));
    spkv = w7_sp_new();
    if (!C3F_PIPE && !c3f_wait(spkv, 1)) return false;
    for (unsigned r = 0, c = 0; r < E_QD; r += qrows, ++c) {
        c3o_ffn_cmd(&W[M_WQ], &s->quant, r, qrows, C3F_RAW(C3F_Q));
        spq[c] = w7_sp_new();
    }
    if (!C3F_PIPE && !c3f_wait(spq[0], 1)) return false;
    if (!c3f_wait(spkv, 1)) return false;
    c3f_floats(c3f_result(C3F_K, 128), 128, f, s->k, 0.0f);
    c3f_floats(c3f_result(C3F_V, 128), 128, f, s->v, 0.0f);
    t64_rope(s->k, E_NKV, p, (const float (*)[32])model.rope_cos, (const float (*)[32])model.rope_sin);
    t64_kv_store(s->k, s->v, 2, 64, p, (int8_t *)s->kc[kv], (float *)s->ks[kv], (int8_t *)s->vc[kv], (float *)s->vs[kv]);
    for (unsigned h = 0; h < E_NKV; ++h) {
        data_cache_hit_writeback(&s->kc[kv][h][(p >> 3) * E_HD * 8], E_HD * 8);
        data_cache_hit_writeback(&s->vc[kv][h][p * E_HD], E_HD);
    }
    for (unsigned h = 0; h < E_NH; ++h) {
        if (C3F_PIPE && h % 2 == 0 && !c3f_wait(spq[h / 2], 1)) return false;
        if (!c3f_q_head(h, c3f_result(C3F_Q + h * E_HD * 4, E_HD), f)) return false;
        rspq_write(kv_overlay, 0, w7_phys24(s->kc[kv][h / 4]), w7_phys24(s->qcodes + h * E_HD),
                   w7_phys24(C3F_RAW(C3F_KD + h * E_CTX * 4)), kn);
        spk[h] = w7_sp_new();
    }
    for (unsigned h = 0; h < E_NH; ++h) {
        if (!c3f_wait(spk[h], 2)) return false;
        c3f_softmax(kv, h, c3f_result(C3F_KD + h * E_CTX * 4, kn), n);
        rspq_write(kv_overlay, 1, w7_phys24(s->vc[kv][h / 4]), w7_phys24(s->wcodes + h * E_CTX),
                   w7_phys24(C3F_RAW(C3F_VD + h * E_HD * 4)), vn);
        spv[h] = w7_sp_new();
    }
    float m = 1e-8f;
    for (unsigned h = 0; h < E_NH; ++h) {
        if (!c3f_wait(spv[h], 3)) return false;
        m = c3f_floats(c3f_result(C3F_VD + h * E_HD * 4, E_HD), E_HD, s->wscale[h], s->a + h * E_HD, m);
    }
    return c3f_codes(s->a, E_QD, m, &s->quant);
}

/* ---- FFN: gate/up row windows on the RSP, SwiGLU on the CPU ---- */
static void c3f_pair_issue(const e_mat *wg, const e_mat *wu, unsigned rows, unsigned og, unsigned ou, rspq_syncpoint_t *sp) {
    for (unsigned r = 0, c = 0; r < rows; r += C3O_CHUNK, ++c) {
        unsigned n = rows - r < C3O_CHUNK ? rows - r : C3O_CHUNK;
        c3o_ffn_cmd(wg, &state.quant, r, n, C3F_RAW(og));
        c3o_ffn_cmd(wu, &state.quant, r, n, C3F_RAW(ou));
        sp[c] = w7_sp_new();
    }
}
/* Returns max |ff| (>= 1e-8), or a negative value on a timeout. */
static float c3f_pair_swiglu(unsigned rows, unsigned og, unsigned ou, const rspq_syncpoint_t *sp, float f) {
    float m = 1e-8f;
    for (unsigned r = 0, c = 0; r < rows; r += C3O_CHUNK, ++c) {
        unsigned n = rows - r < C3O_CHUNK ? rows - r : C3O_CHUNK;
        if (!c3f_wait(sp[c], 4)) return -1.0f;
        const uint16_t *g = c3f_result(og + r * 4, n), *u = c3f_result(ou + r * 4, n);
        m = c3f_swiglu(g, u, n, f, state.ff + r, m);
    }
    return m;
}
static bool c3f_engram(void);
static bool c3f_ffn(unsigned layer, bool first) {
    e_state *s = &state;
    const e_mat *W = model.w[layer], *EX = model.moe_w[layer];
    const float f = s->quant.scale / 64.0f;
    rspq_syncpoint_t sp[C3O_MAXCHUNKS] C3F_UNINIT, se[C3O_MAXCHUNKS] C3F_UNINIT, sd, so[2];
    float m;
    c3f_publish(&s->quant, E_D);
    c3f_pair_issue(&W[M_WG], &W[M_WU], E_F, C3F_G, C3F_U, sp);
    if (C3F_CHAIN) c3f_pair_issue(&EX[0], &EX[1], X5V6_MOE_EXPERT, C3F_EG, C3F_EU, se);
    if ((m = c3f_pair_swiglu(E_F, C3F_G, C3F_U, sp, f)) < 0.0f || !c3f_codes(s->ff, E_F, m, &c3f_qd)) return false;
    c3f_publish(&c3f_qd, E_F);
    c3o_ffn_cmd(&W[M_WD], &c3f_qd, 0, E_D, C3F_RAW(C3F_D));
    sd = w7_sp_new();
    if (!C3F_CHAIN) {
        if (!c3f_wait(sd, 5)) return false;
        c3f_add_dots(s->x, c3f_result(C3F_D, E_D), E_D, c3f_qd.scale / 64.0f);
        if (first) {
            if (!C3F_PIPE) {
                if (!x5v6_cdb3_routes(s->x, E_LAYERS, s->moe_next, s->moe_gate_next)) return false;
                moe_routes_ready(&stream, s->pos + 1u, s->moe_next, E_LAYERS);
            } else if (!c3f_routes_begin(s->x)) return false;
        }
        c3f_pair_issue(&EX[0], &EX[1], X5V6_MOE_EXPERT, C3F_EG, C3F_EU, se);
    }
    if ((m = c3f_pair_swiglu(X5V6_MOE_EXPERT, C3F_EG, C3F_EU, se, f)) < 0.0f ||
        !c3f_codes(s->ff, X5V6_MOE_EXPERT, m, &c3f_qe)) return false;
    c3f_publish(&c3f_qe, X5V6_MOE_EXPERT);
    for (unsigned c = 0; c < 2; ++c) {
        c3o_ffn_cmd(&EX[2], &c3f_qe, c * 256, 256, C3F_RAW(C3F_ED));
        so[c] = w7_sp_new();
    }
    if (C3F_CHAIN) {
        if (!c3f_wait(sd, 5)) return false;
        c3f_add_dots(s->x, c3f_result(C3F_D, E_D), E_D, c3f_qd.scale / 64.0f);
        if (first && !c3f_routes_begin(s->x)) return false;
    }
    for (unsigned c = 0; c < 2; ++c) {
        if (!c3f_wait(so[C3F_PIPE ? c : 1], 6)) return false;
        c3f_add_dots_gated(s->x + c * 256, c3f_result(C3F_ED + c * 1024, 256), 256, c3f_qe.scale / 64.0f, s->moe_gate[layer]);
    }
    return first ? c3f_engram() : true;
}
static bool c3f_engram(void) {
    e_state *s = &state;
    const e_mat ek = {E_D, E_D, x5v6_cdb3_eng_proj[0], x5v6_cdb3_eng_proj[0] + E_D * E_D / 2};
    const e_mat ev = {E_D, E_D, x5v6_cdb3_eng_proj[1], x5v6_cdb3_eng_proj[1] + E_D * E_D / 2};
    if (!c3f_quantize(s->engram_mem, E_D, &s->quant)) return false;
    const float f = s->quant.scale / 64.0f;
    c3f_publish(&s->quant, E_D);
    c3o_ffn_cmd(&ek, &s->quant, 0, E_D, C3F_RAW(C3F_Q));
    rspq_syncpoint_t sk = w7_sp_new();
    c3o_ffn_cmd(&ev, &s->quant, 0, E_D, C3F_RAW(C3F_O));
    rspq_syncpoint_t sv = w7_sp_new();
    if (!c3f_wait(sk, 7)) return false;
    c3f_floats(c3f_result(C3F_Q, E_D), E_D, f, s->a, 0.0f);
    t64_rmsnorm(s->x, x5v6_cdb3_eng_norm[0], E_D, s->n);
    t64_rmsnorm(s->a, x5v6_cdb3_eng_norm[1], E_D, s->o);
    float dot = 0.0f;
    for (unsigned d = 0; d < E_D; ++d) dot += s->n[d] * s->o[d];
    float z = dot * 0.04419417382415922f; /* 1/sqrt(512) */
    float e = e_expf(-fabsf(z));
    float gate = (z < 0.0f ? e : 1.0f) / (1.0f + e);
    if (!c3f_wait(sv, 7)) return false;
    c3f_add_dots_gated(s->x, c3f_result(C3F_O, E_D), E_D, f, gate);
    return true;
}

static int c3f_step(unsigned token, bool want_logits) {
    e_state *s = &state;
    e_model *m = &model;
    if (token >= E_VOCAB || s->pos >= E_CTX) return -1;
    if (s->pos == 0) c3f_norms_ready = false;
    memcpy(s->moe_current, s->moe_next, E_LAYERS);
    memcpy(s->moe_gate, s->moe_gate_next, E_LAYERS * sizeof(float));
    for (unsigned c = 0; c < E_D; c++) {
        float sc = (float)e_scale_q15(&m->emb, token, c / 64) / 32768.0f;
        s->x[c] = (float)e_code(&m->emb, token, c) * sc;
    }
    c3f_job.active = 0;
    unsigned pass = 0;
    for (unsigned g = 0; g < X5_GROUPS; ++g) {
        if (!stream_group(&stream, m, g)) return -1;
        for (unsigned r = 0; r < LOOPS_PER_GROUP; ++r)
            for (unsigned l = 0; l < LAYERS_PER_GROUP; ++l, ++pass) {
                unsigned layer = g * LAYERS_PER_GROUP + l;
                const e_mat *W = m->w[layer];
                /* the PI chain needs the next token's routes before it can read ahead past this token */
                if (g == 1) while (c3f_job.active) c3f_job_step();
                if (!stream_prepare_layer(&stream, m, g, l)) return -1;
                if (!c3f_norm_quant(s->x, m->attn_norm[layer], c3f_add_sumsq(s->x, m->step_embed[pass]))) return -1;
                if (!c3f_attention(W, pass, s->quant.scale / 64.0f)) return -1;
                c3f_publish(&s->quant, E_QD);
                const unsigned nw = C3F_PIPE ? 2 : 1;
                rspq_syncpoint_t so[2];
                for (unsigned c = 0; c < nw; ++c) {
                    c3o_ffn_cmd(&W[M_WO], &s->quant, c * (E_D / nw), E_D / nw, C3F_RAW(C3F_O));
                    so[c] = w7_sp_new();
                }
                float ss = 0.0f, fo = s->quant.scale / 64.0f;
                for (unsigned c = 0; c < nw; ++c) {
                    unsigned rows = E_D / nw;
                    if (!c3f_wait(so[c], 8)) return -1;
                    ss = c3f_add_dots_sumsq(s->x + c * rows, c3f_result(C3F_O + c * rows * 4, rows), rows, fo, ss);
                }
                if (!c3f_norm_quant(s->x, m->ffn_norm[layer], ss)) return -1;
                if (!c3f_ffn(layer, pass == 0)) return -1;
            }
    }
    if (!stream_token_end(&stream, m)) return -1;
    c3f_norms_ready = true;
    s->pos++;
    if (!want_logits) return 0;
    if (!c3f_norm_quant(s->x, m->final_norm, c3f_sumsq(s->x))) return -1;
    c3f_publish(&s->quant, E_D);
    c3o_ffn_cmd(&m->emb, &s->quant, 0, E_VOCAB, C3F_RAW(0));
    if (!c3f_wait(w7_sp_new(), 9)) return -1;
    const uint16_t *d = c3f_result(0, E_VOCAB);
    const float f = s->quant.scale / 64.0f;
    int best = 0, best_q = c3f_dot(d, 0);
    for (unsigned i = 0; i < E_VOCAB; i += 8, d += 16)
        for (unsigned j = 0; j < 8; ++j) {
            int q = c3f_dot(d, j);
            s->logits[i + j] = (float)q * f;
            if (q > best_q) { best_q = q; best = (int)(i + j); }
        }
    return best;
}
#endif
#endif
