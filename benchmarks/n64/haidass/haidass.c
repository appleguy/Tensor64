/* Haidass-2.0-146M-Instruct in plain C11 (libm only).
 *
 * Single-token-at-a-time forward pass with saved state: KV cache, the last
 * two raw qkv rows for the canon filter, and the last two token ids for the
 * n-gram lookup. One call processes one token and returns logits.
 *
 * Details follow modeling_haidass.py:
 *  - 3-tap canon filter on the raw qkv output, history is the raw qkv,
 *    taps to earlier tokens masked off at a document start.
 *  - q/k RMS-normalised per head, then rotary positions on the first 32 of
 *    64 channels (first half paired with second half of those 32).
 *  - layer 0's value mixed into layers 1..30 via value_mix.
 *  - per-head sigmoid gate on the attention output before o_proj.
 *  - gate_up_proj split in two: silu(first half) * second half.
 *  - n-gram vector added just before layer 2; trigram wins over bigram;
 *    a miss uses row 0; keys are sorted int64.
 *  - token 0 ends a document: position, attention, filter history and
 *    n-gram history restart after it.
 *  - output layer is the token embedding table (tied), after final norm.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "weights.h"

#define HIDDEN 512
#define INTERMEDIATE 1664
#define N_LAYERS 31
#define N_HEADS 8
#define N_KV_HEADS 8
#define HEAD_DIM 64
#define ROPE_DIM 32
#define VOCAB 36864
#define QKV_DIM (1536) /* (8 + 2*8) * 64 */
#define NGRAM_RANK 64
#define NGRAM_BIGRAM_ENTRIES 210938
#define NGRAM_TRIGRAM_ENTRIES 23437
#define MAX_SEQ 512
#define EPS 1e-5f
#define ROPE_THETA 10000.0f
#define NGRAM_INSERT_AFTER 2

/* Layer tensor kinds, matching kHaidassLayerKindOffset. */
enum {
    KIND_INPUT_NORM = 0,
    KIND_QKV = 1,
    KIND_CANON = 2,
    KIND_Q_NORM = 3,
    KIND_K_NORM = 4,
    KIND_W_GATE = 5,
    KIND_O_PROJ = 6,
    KIND_VALUE_MIX = 7,
    KIND_POST_NORM = 8,
    KIND_GATE_UP = 9,
    KIND_DOWN = 10
};

typedef struct HaidassState {
    const uint8_t *weights;
    const float *embed;
    const float *final_norm;
    const float *ngram_table;   /* [ngram_rows][NGRAM_RANK] */
    const float *ngram_proj;    /* [HIDDEN][NGRAM_RANK] */
    const int64_t *bigram_keys;
    const int64_t *bigram_rows;
    const int64_t *trigram_keys;
    const int64_t *trigram_rows;
    const float *layer_ptr[N_LAYERS][11];

    /* KV cache: [layer][position][head*HEAD_DIM] */
    float *k_cache;
    float *v_cache;
    /* Residual stream after each layer, for diagnostics. */
    float *resid;

    /* Scratch buffers (allocated once in haidass_init). */
    float *h;
    float *xn;
    float *qkv_raw;
    float *qkv_filt;
    float *q;
    float *k;
    float *v;
    float *v_first;      /* layer 0 value for the current token */
    float *attn_out;     /* gated attention output, [N_HEADS*HEAD_DIM] */
    float *gate_up;      /* [2*INTERMEDIATE] */
    float *mlp_act;      /* [INTERMEDIATE] */
    float *mlp_out;      /* [HIDDEN], mlp result (separate from input) */
    float *scores;       /* [MAX_SEQ] */
    float *canon_prev1;  /* [N_LAYERS][QKV_DIM] previous raw qkv row per layer */
    float *canon_prev2;  /* [N_LAYERS][QKV_DIM] second previous raw qkv row per layer */

    int pos;             /* tokens processed in the current document */
    int prev_token;      /* previous token id, -1 if none */
    int prev2_token;     /* second previous token id, -1 if none */
} HaidassState;

/* ---------- helpers ---------- */

static void rmsnorm(const float *x, const float *weight, float *out, int dim) {
    double ss = 0.0;
    for (int i = 0; i < dim; i++) ss += (double)x[i] * x[i];
    float inv = (float)(1.0 / sqrt(ss / dim + EPS));
    for (int i = 0; i < dim; i++) out[i] = x[i] * inv * weight[i];
}

/* out[j] = sum_i weight[j*in_dim + i] * x[i] (row-major weight [out][in]). */
static void matvec(const float *weight, const float *x, float *out, int out_dim, int in_dim) {
    for (int j = 0; j < out_dim; j++) {
        const float *w = weight + (size_t)j * in_dim;
        double s = 0.0;
        for (int i = 0; i < in_dim; i++) s += (double)w[i] * x[i];
        out[j] = (float)s;
    }
}

static int ngram_lookup(const int64_t *keys, const int64_t *rows, int n, int64_t key) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (keys[mid] == key) return (int)rows[mid];
        if (keys[mid] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0; /* OOV row */
}

/* ---------- stage functions ---------- */

/* qkv_proj: raw qkv for the current token. */
static void qkv_proj(HaidassState *st, int layer, const float *xn, float *out) {
    matvec(st->layer_ptr[layer][KIND_QKV], xn, out, QKV_DIM, HIDDEN);
}

/* Canon 3-tap filter on the raw qkv output. Taps to earlier tokens are
 * off at a document start (pos==0: no history; pos==1: only prev1). */
static void canon_filter(HaidassState *st, int layer, const float *raw, float *out) {
    const float *canon = st->layer_ptr[layer][KIND_CANON]; /* [QKV_DIM][3] */
    const float *prev1 = st->canon_prev1 + (size_t)layer * QKV_DIM;
    const float *prev2 = st->canon_prev2 + (size_t)layer * QKV_DIM;
    for (int i = 0; i < QKV_DIM; i++) {
        float v = raw[i] * (1.0f + canon[(size_t)i * 3 + 0]);
        if (st->pos >= 1) v += prev1[i] * canon[(size_t)i * 3 + 1];
        if (st->pos >= 2) v += prev2[i] * canon[(size_t)i * 3 + 2];
        out[i] = v;
    }
}

/* Per-head RMS norm over HEAD_DIM. */
static void qk_norm(const float *x, const float *weight, float *out, int heads) {
    for (int hd = 0; hd < heads; hd++) {
        rmsnorm(x + (size_t)hd * HEAD_DIM, weight, out + (size_t)hd * HEAD_DIM, HEAD_DIM);
    }
}

/* Rotary positions on the first ROPE_DIM channels of each head:
 * first half paired with second half of those 32. */
static void rope_apply(float *x, int heads, int pos) {
    for (int hd = 0; hd < heads; hd++) {
        float *vec = x + (size_t)hd * HEAD_DIM;
        for (int j = 0; j < ROPE_DIM / 2; j++) {
            double freq = pow((double)ROPE_THETA, -(2.0 * j) / ROPE_DIM);
            double ang = (double)pos * freq;
            float c = (float)cos(ang), s = (float)sin(ang);
            float a = vec[j];
            float b = vec[ROPE_DIM / 2 + j];
            vec[j] = a * c - b * s;
            vec[ROPE_DIM / 2 + j] = a * s + b * c;
        }
    }
}

/* Attention for one layer: scores against cached k, softmax over the
 * current document, weighted sum of cached v. Writes per-head output. */
static void attention(HaidassState *st, int layer, const float *q, float *out) {
    float scale = 1.0f / sqrtf((float)HEAD_DIM);
    float *kcache = st->k_cache + ((size_t)layer * MAX_SEQ) * (N_KV_HEADS * HEAD_DIM);
    float *vcache = st->v_cache + ((size_t)layer * MAX_SEQ) * (N_KV_HEADS * HEAD_DIM);
    for (int hd = 0; hd < N_HEADS; hd++) {
        const float *qh = q + (size_t)hd * HEAD_DIM;
        float max_s = -1e30f;
        for (int p = 0; p <= st->pos; p++) {
            const float *kh = kcache + ((size_t)p * N_KV_HEADS + hd) * HEAD_DIM;
            double s = 0.0;
            for (int d = 0; d < HEAD_DIM; d++) s += (double)qh[d] * kh[d];
            st->scores[p] = (float)(s * scale);
            if (st->scores[p] > max_s) max_s = st->scores[p];
        }
        double sum = 0.0;
        for (int p = 0; p <= st->pos; p++) {
            float e = expf(st->scores[p] - max_s);
            st->scores[p] = e;
            sum += e;
        }
        float *oh = out + (size_t)hd * HEAD_DIM;
        for (int d = 0; d < HEAD_DIM; d++) oh[d] = 0.0f;
        for (int p = 0; p <= st->pos; p++) {
            float w = st->scores[p] / (float)sum;
            const float *vh = vcache + ((size_t)p * N_KV_HEADS + hd) * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; d++) oh[d] += w * vh[d];
        }
    }
}

/* Per-head sigmoid gate from the input-layernorm output, applied to the
 * attention output before o_proj. */
static void head_gate(HaidassState *st, int layer, const float *xn, float *attn_out) {
    const float *w_gate = st->layer_ptr[layer][KIND_W_GATE]; /* [N_HEADS][HIDDEN] */
    for (int hd = 0; hd < N_HEADS; hd++) {
        double s = 0.0;
        const float *w = w_gate + (size_t)hd * HIDDEN;
        for (int i = 0; i < HIDDEN; i++) s += (double)w[i] * xn[i];
        float g = (float)(1.0 / (1.0 + exp(-s)));
        float *oh = attn_out + (size_t)hd * HEAD_DIM;
        for (int d = 0; d < HEAD_DIM; d++) oh[d] *= g;
    }
}

static void o_proj(HaidassState *st, int layer, const float *attn_out, float *out) {
    matvec(st->layer_ptr[layer][KIND_O_PROJ], attn_out, out, HIDDEN, N_HEADS * HEAD_DIM);
}

static void mlp_forward(HaidassState *st, int layer, const float *xn, float *out) {
    matvec(st->layer_ptr[layer][KIND_GATE_UP], xn, st->gate_up, 2 * INTERMEDIATE, HIDDEN);
    for (int i = 0; i < INTERMEDIATE; i++) {
        float g = st->gate_up[i];
        float u = st->gate_up[INTERMEDIATE + i];
        st->mlp_act[i] = (g / (1.0f + expf(-g))) * u; /* silu(g) * u */
    }
    matvec(st->layer_ptr[layer][KIND_DOWN], st->mlp_act, out, HIDDEN, INTERMEDIATE);
}

/* N-gram vector added to the residual stream, before layer 2 runs. */
static void ngram_add(HaidassState *st, int token, float *h) {
    int row;
    if (st->pos == 0) {
        row = 0; /* document start: both lookups miss */
    } else if (st->pos == 1) {
        int64_t key = (int64_t)st->prev_token * VOCAB + token;
        row = ngram_lookup(st->bigram_keys, st->bigram_rows, NGRAM_BIGRAM_ENTRIES, key);
    } else {
        int64_t tri = ((int64_t)st->prev2_token * VOCAB + st->prev_token) * VOCAB + token;
        row = ngram_lookup(st->trigram_keys, st->trigram_rows, NGRAM_TRIGRAM_ENTRIES, tri);
        if (row == 0) {
            int64_t bi = (int64_t)st->prev_token * VOCAB + token;
            row = ngram_lookup(st->bigram_keys, st->bigram_rows, NGRAM_BIGRAM_ENTRIES, bi);
        }
    }
    const float *vec = st->ngram_table + (size_t)row * NGRAM_RANK;
    /* h += proj^T vec, proj is [HIDDEN][NGRAM_RANK]. */
    for (int j = 0; j < HIDDEN; j++) {
        const float *p = st->ngram_proj + (size_t)j * NGRAM_RANK;
        double s = 0.0;
        for (int k = 0; k < NGRAM_RANK; k++) s += (double)p[k] * vec[k];
        h[j] += (float)s;
    }
}

/* Output logits from the tied embedding table after the final norm. */
static void head_logits(HaidassState *st, const float *h_normed, float *logits) {
    matvec(st->embed, h_normed, logits, VOCAB, HIDDEN);
}

/* ---------- public API ---------- */

int haidass_init(HaidassState *st, const uint8_t *weights) {
    memset(st, 0, sizeof(*st));
    st->weights = weights;
    st->embed = (const float *)(weights + HAIDASS_OFF_MODEL_EMBED_TOKENS_WEIGHT);
    st->final_norm = (const float *)(weights + HAIDASS_OFF_MODEL_NORM_WEIGHT);
    st->ngram_table = (const float *)(weights + HAIDASS_OFF_MODEL_NGRAM_TABLE);
    st->ngram_proj = (const float *)(weights + HAIDASS_OFF_MODEL_NGRAM_PROJ);
    st->bigram_keys = (const int64_t *)(weights + HAIDASS_OFF_MODEL_NGRAM_BIGRAM_KEYS);
    st->bigram_rows = (const int64_t *)(weights + HAIDASS_OFF_MODEL_NGRAM_BIGRAM_ROWS);
    st->trigram_keys = (const int64_t *)(weights + HAIDASS_OFF_MODEL_NGRAM_TRIGRAM_KEYS);
    st->trigram_rows = (const int64_t *)(weights + HAIDASS_OFF_MODEL_NGRAM_TRIGRAM_ROWS);
    for (int layer = 0; layer < N_LAYERS; layer++) {
        for (int kind = 0; kind < 11; kind++) {
            st->layer_ptr[layer][kind] =
                (const float *)(weights + kHaidassLayerBase[layer] +
                                kHaidassLayerKindOffset[layer][kind]);
        }
    }
    size_t kv_bytes = (size_t)N_LAYERS * MAX_SEQ * N_KV_HEADS * HEAD_DIM * sizeof(float);
    st->k_cache = malloc(kv_bytes);
    st->v_cache = malloc(kv_bytes);
    st->resid = malloc((size_t)N_LAYERS * HIDDEN * sizeof(float));
    st->h = malloc(HIDDEN * sizeof(float));
    st->xn = malloc(HIDDEN * sizeof(float));
    st->qkv_raw = malloc(QKV_DIM * sizeof(float));
    st->qkv_filt = malloc(QKV_DIM * sizeof(float));
    st->q = malloc(HIDDEN * sizeof(float));
    st->k = malloc(HIDDEN * sizeof(float));
    st->v = malloc(HIDDEN * sizeof(float));
    st->v_first = malloc(HIDDEN * sizeof(float));
    st->attn_out = malloc(N_HEADS * HEAD_DIM * sizeof(float));
    st->gate_up = malloc(2 * INTERMEDIATE * sizeof(float));
    st->mlp_act = malloc(INTERMEDIATE * sizeof(float));
    st->mlp_out = malloc(HIDDEN * sizeof(float));
    st->scores = malloc(MAX_SEQ * sizeof(float));
    st->canon_prev1 = malloc((size_t)N_LAYERS * QKV_DIM * sizeof(float));
    st->canon_prev2 = malloc((size_t)N_LAYERS * QKV_DIM * sizeof(float));
    if (!st->k_cache || !st->v_cache || !st->resid || !st->h || !st->xn ||
        !st->qkv_raw || !st->qkv_filt || !st->q || !st->k || !st->v ||
        !st->v_first || !st->attn_out || !st->gate_up || !st->mlp_act ||
        !st->scores || !st->canon_prev1 || !st->canon_prev2 || !st->mlp_out) {
        return -1;
    }
    st->pos = 0;
    st->prev_token = -1;
    st->prev2_token = -1;
    return 0;
}

void haidass_free(HaidassState *st) {
    free(st->k_cache); free(st->v_cache); free(st->resid);
    free(st->h); free(st->xn); free(st->qkv_raw); free(st->qkv_filt);
    free(st->q); free(st->k); free(st->v); free(st->v_first);
    free(st->attn_out); free(st->gate_up); free(st->mlp_act);
    free(st->scores); free(st->canon_prev1); free(st->canon_prev2);
    free(st->mlp_out);
    memset(st, 0, sizeof(*st));
}

int haidass_step(HaidassState *st, int token, float *logits) {
    if (st->pos >= MAX_SEQ) return -1;
    /* Token 0 ends a document: the next token starts a new document. */
    if (st->pos > 0 && st->prev_token == 0) {
        st->pos = 0;
        st->prev_token = -1;
        st->prev2_token = -1;
    }
    int pos = st->pos;

    /* Embed the token. */
    memcpy(st->h, st->embed + (size_t)token * HIDDEN, HIDDEN * sizeof(float));

    for (int layer = 0; layer < N_LAYERS; layer++) {
        if (layer == NGRAM_INSERT_AFTER) {
            ngram_add(st, token, st->h);
        }
        rmsnorm(st->h, st->layer_ptr[layer][KIND_INPUT_NORM], st->xn, HIDDEN);
        qkv_proj(st, layer, st->xn, st->qkv_raw);
        canon_filter(st, layer, st->qkv_raw, st->qkv_filt);
        /* Save this layer's raw qkv as history for the next token. */
        memcpy(st->canon_prev2 + (size_t)layer * QKV_DIM,
               st->canon_prev1 + (size_t)layer * QKV_DIM, QKV_DIM * sizeof(float));
        memcpy(st->canon_prev1 + (size_t)layer * QKV_DIM,
               st->qkv_raw, QKV_DIM * sizeof(float));
        /* Split into q, k, v (each N_HEADS*HEAD_DIM). */
        memcpy(st->q, st->qkv_filt, HIDDEN * sizeof(float));
        memcpy(st->k, st->qkv_filt + HIDDEN, HIDDEN * sizeof(float));
        memcpy(st->v, st->qkv_filt + 2 * HIDDEN, HIDDEN * sizeof(float));
        qk_norm(st->q, st->layer_ptr[layer][KIND_Q_NORM], st->q, N_HEADS);
        qk_norm(st->k, st->layer_ptr[layer][KIND_K_NORM], st->k, N_HEADS);
        rope_apply(st->q, N_HEADS, pos);
        rope_apply(st->k, N_HEADS, pos);
        if (layer == 0) {
            memcpy(st->v_first, st->v, HIDDEN * sizeof(float));
        } else {
            const float *mix = st->layer_ptr[layer][KIND_VALUE_MIX];
            for (int i = 0; i < HIDDEN; i++)
                st->v[i] = mix[0] * st->v[i] + mix[1] * st->v_first[i];
        }
        /* Store k/v in the cache for this position. */
        memcpy(st->k_cache + ((size_t)layer * MAX_SEQ + pos) * (N_KV_HEADS * HEAD_DIM),
               st->k, HIDDEN * sizeof(float));
        memcpy(st->v_cache + ((size_t)layer * MAX_SEQ + pos) * (N_KV_HEADS * HEAD_DIM),
               st->v, HIDDEN * sizeof(float));
        attention(st, layer, st->q, st->attn_out);
        head_gate(st, layer, st->xn, st->attn_out);
        o_proj(st, layer, st->attn_out, st->xn); /* reuse xn as o_proj output */
        for (int i = 0; i < HIDDEN; i++) st->h[i] += st->xn[i];
        rmsnorm(st->h, st->layer_ptr[layer][KIND_POST_NORM], st->xn, HIDDEN);
        mlp_forward(st, layer, st->xn, st->mlp_out);
        for (int i = 0; i < HIDDEN; i++) st->h[i] += st->mlp_out[i];
        memcpy(st->resid + (size_t)layer * HIDDEN, st->h, HIDDEN * sizeof(float));
    }

    rmsnorm(st->h, st->final_norm, st->xn, HIDDEN);
    head_logits(st, st->xn, logits);

    /* Advance token history for the next token. */
    st->prev2_token = st->prev_token;
    st->prev_token = token;
    st->pos = pos + 1;
    return 0;
}
