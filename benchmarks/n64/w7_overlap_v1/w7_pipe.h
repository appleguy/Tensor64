/* W7 CPU+RSP overlap schedules (P1 head pipeline, P2 FFN chunks, P3 CPU row share). Hardware-agnostic: the N64 ROM
 * (w7a_main.c) and the host tests (test_w7_sched.c, host_pipe_check.c) drive the very same functions through small
 * ops tables, so the dependency order and the arithmetic that the host verifies is the order and arithmetic the ROM runs.
 * Arithmetic is copied verbatim from e2e_core.c (8e73370) attention()/gemv_with_quant(); only the order changes. */
#ifndef W7_PIPE_H
#define W7_PIPE_H
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include "e2e_core.h"
#include "../kernels/t64_kernels.h"

enum { W7_FFN_CHUNKS = 4, W7_FFN_CHUNK_ROWS = 256, W7_RSP_ROW_GRAN = 32 };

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

/* ---- P2: FFN gate/up chunk pipeline ----
 * RSP queue order: G0 U0 G1 U1 G2 U2 G3 U3 (each chunk = 256 output rows). CPU: epilogues + SwiGLU of chunk k run
 * while the RSP computes chunk k+1.  Quantization of the SwiGLU output and the down GEMV start after chunk 3. */
typedef struct {
    void *ctx;
    bool (*issue)(void *ctx, unsigned chunk, bool up);
    bool (*wait)(void *ctx, unsigned chunk);    /* gate(k) and up(k) complete; q6 slices hold their integer dots */
    bool (*finish)(void *ctx, unsigned chunk);  /* epilogue gate(k), epilogue up(k), SwiGLU(k) */
} w7_ffn_ops;

static inline bool w7_ffn_pipeline(const w7_ffn_ops *o) {
    for (unsigned c = 0; c < W7_FFN_CHUNKS; ++c)
        if (!o->issue(o->ctx, c, false) || !o->issue(o->ctx, c, true)) return false;
    for (unsigned c = 0; c < W7_FFN_CHUNKS; ++c)
        if (!o->wait(o->ctx, c) || !o->finish(o->ctx, c)) return false;
    return true;
}
/* gemv_with_quant() epilogue, unchanged arithmetic, applied to a row range. */
static inline void w7_epilogue(const int32_t *q6, float f, float *out, unsigned rows) {
    for (unsigned r = 0; r < rows; r++) out[r] = (float)q6[r] * f;
}

/* ---- P3: CPU computes the last rows of every body GEMV ----
 * Smallest share >= 1/32 of the rows that keeps the RSP part a multiple of the kernel's 32-row granularity. */
static inline unsigned w7_cpu_rows(unsigned rows) {
    unsigned want = (rows + 31u) / 32u;
    unsigned cpu = (want + W7_RSP_ROW_GRAN - 1u) & ~(W7_RSP_ROW_GRAN - 1u);
    return cpu;
}
typedef struct {
    void *ctx;
    unsigned (*cpu_rows)(void *ctx, const e_mat *m);
    bool (*rsp_issue)(void *ctx, const e_mat *m, const e_quant *q, unsigned rsp_rows);  /* queue; no wait */
    void (*cpu_part)(void *ctx, bool begin);                                            /* timing bracket */
    bool (*rsp_finish)(void *ctx, unsigned rsp_rows, int32_t *out);                     /* wait, invalidate, unpack out[0..rsp_rows) */
} w7_split_ops;
/* The split matrix stores RSP rows [0, rows-cpu) and CPU rows [rows-cpu, rows) as two independently tiled
 * blocks (codes then scales), so each block is itself a valid tiled matrix. */
static inline e_mat w7_split_tail(const e_mat *m, unsigned rsp_rows) {
    e_mat tail = {m->rows - rsp_rows, m->cols,
                  m->codes + (size_t)rsp_rows * m->cols / 2,
                  m->scales + (size_t)rsp_rows * m->cols / 256, m->scale_exp};
    return tail;
}
static inline bool w7_split_gemv_rows(const w7_split_ops *o, const e_mat *m, const e_quant *q,
                                      int32_t *out, unsigned cpu) {
    unsigned rsp = m->rows - cpu;
    if (!cpu || rsp < W7_RSP_ROW_GRAN || (rsp % W7_RSP_ROW_GRAN) || (cpu % 8u)) return false;
    if (!o->rsp_issue(o->ctx, m, q, rsp)) return false;
    e_mat part = w7_split_tail(m, rsp);
    t64_quant tq = {(int16_t *)q->act, (int32_t *)q->sums, q->scale, m->cols};
    if (o->cpu_part) o->cpu_part(o->ctx, true);
    bool ok = t64_gemv_i4_q6((const t64_mat *)&part, &tq, out + rsp);
    if (o->cpu_part) o->cpu_part(o->ctx, false);
    if (!ok) return false;
    return o->rsp_finish(o->ctx, rsp, out);
}
/* Compute both packed blocks on the RSP path. RSP scratch is consumed after each block before the second command may
 * overwrite it, so this returns the complete logical matrix while keeping both independently tiled blocks intact. */
static inline bool w7_full_split_gemv(const w7_split_ops *o, const e_mat *m, const e_quant *q, int32_t *out) {
    unsigned rsp = m->rows - W7_RSP_ROW_GRAN;
    if (rsp < W7_RSP_ROW_GRAN || (rsp % W7_RSP_ROW_GRAN)) return false;
    if (!o->rsp_issue(o->ctx, m, q, rsp) || !o->rsp_finish(o->ctx, rsp, out)) return false;
    e_mat tail = w7_split_tail(m, rsp);
    return o->rsp_issue(o->ctx, &tail, q, tail.rows) && o->rsp_finish(o->ctx, tail.rows, out + rsp);
}
static inline bool w7_split_gemv(const w7_split_ops *o, const e_mat *m, const e_quant *q, int32_t *out) {
    unsigned cpu = o->cpu_rows ? o->cpu_rows(o->ctx, m) : w7_cpu_rows(m->rows);
    return w7_split_gemv_rows(o, m, q, out, cpu);
}
#endif
