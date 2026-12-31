/* Haidass-2.0-146M: the four large matrices are 4-bit Q4_K bands run by the
 * packed kernel (RSP on the console, its integer model with TB_PK_HOST_TEST);
 * the output table, K/V and n-gram tensors are 8-bit (float32 optional on PC).
 * The small per-layer vectors and all vector arithmetic are float32. */
#include <math.h>
#include <stdbool.h>
#include <string.h>

#include "haidass_fixed.h"
#include "q4_fold.h"

#ifndef HD_PC
#define FMT(st, bit) 1
#else
#define FMT(st, bit) ((st)->flags & (bit))
static float *float_k, *float_v;
void hd_set_float_kv(float *k, float *v) { float_k = k; float_v = v; }
#endif

#ifdef HD_TOPVERIFY
void hd_top_checked(int two_step, int full);
#endif
#define EPS 1e-5f
enum { HD_EOD = 0, HD_NGRAM_LAYER = 2, ROPE_HALF = 16,
       BAND512 = 2 * 8 * 1184, BAND768 = 3 * 8 * 1184 };
/* Offsets (floats) inside a layer's small block. */
enum { S_INORM = 0, S_CANON = 512, S_QNORM = 5120, S_KNORM = 5184, S_GATE = 5248,
       S_MIX = 9344, S_PNORM = 9346, S_COUNT = 9858 };

static struct Scratch {
    struct tb_pk_input in[3];
    struct tb_pk_sp sp;
    float h[HD_HIDDEN], xn[HD_HIDDEN], small[S_COUNT];
    float qkv[HD_QKV], v_first[HD_HIDDEN], attn[HD_HIDDEN], out[HD_HIDDEN];
    float gate_up[2 * HD_INTER], act[1792], slice[512];
    float scores[HD_MAX_TOKENS], rope_freq[ROPE_HALF];
} s;

size_t hd_scratch_bytes(void) { return sizeof s; }

static void rmsnorm(const float *x, const float *weight, float *out, int dim)
{
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)dim + EPS);
    for (int i = 0; i < dim; i++) out[i] = x[i] * inv * weight[i];
}

/* out = W x for a 4-bit matrix stored as `bands` blocks of 64 rows. */
static bool q4_matvec(HdState *st, unsigned block, int bands, const float *x, float *out)
{
    if (!tb_pk_prepare(&s.in[0], TB_PK_Q4, x, HD_HIDDEN)) return false;
    for (int b = 0; b < bands; b++) {
        const void *band = hd_need(block + b, BAND512);
        if (!tb_pk_project_q4_fold(&s.sp, &s.in[0], band, BAND512, 64, out + 64 * b)) return false;
    }
    (void)st;
    return true;
}

/* down_proj: 1664 columns padded to 1792 = slices of 512, 512 and 768. */
static bool q4_down(unsigned block, const float *x, float *out)
{
    static const unsigned cols[3] = {512, 512, 768};
    for (int i = 0; i < 3; i++)
        if (!tb_pk_prepare(&s.in[i], TB_PK_Q4, x + 512 * i, cols[i])) return false;
    for (int b = 0; b < 8; b++) {
        for (int i = 0; i < 3; i++) {
            const size_t bytes = cols[i] == 768 ? BAND768 : BAND512;
            const void *band = hd_need(block + 3 * b + i, bytes);
            float *dst = i ? s.slice : out + 64 * b;
            if (!tb_pk_project_q4_fold(&s.sp, &s.in[i], band, bytes, 64, dst)) return false;
            if (i)
                for (int j = 0; j < 64; j++) out[64 * b + j] += s.slice[j];
        }
    }
    return true;
}

/* n codes with scale = peak/limit; returns the scale. */
static float peak_scale(const float *x, int n, float limit)
{
    float peak = 0.0f;
    for (int i = 0; i < n; i++) {
        const float a = fabsf(x[i]);
        if (a > peak) peak = a;
    }
    return peak / limit;
}

static int round_away(float x) { return (int)(x + (x < 0.0f ? -0.5f : 0.5f)); }

static void quant8(const float *x, int n, int8_t *out, float *scale)
{
    *scale = peak_scale(x, n, 127.0f);
    const float inv = *scale > 0.0f ? 1.0f / *scale : 0.0f;
    for (int i = 0; i < n; i++) out[i] = (int8_t)round_away(x[i] * inv);
}

static float quant16(const float *x, int n, int16_t *out)
{
    const float scale = peak_scale(x, n, 32767.0f);
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    for (int i = 0; i < n; i++) {
        const int v = round_away(x[i] * inv);
        out[i] = (int16_t)(v > 32767 ? 32767 : v < -32767 ? -32767 : v);
    }
    return scale;
}

/* Up to 512 terms of |a| <= 32767, |b| <= 127 fit int32. */
static int32_t dot16x8(const int16_t *a, const int8_t *b, int n)
{
    int32_t sum = 0;
    for (int i = 0; i < n; i++) sum += (int32_t)a[i] * b[i];
    return sum;
}

#ifdef HD_PC
static float fdot(const float *a, const float *b, int n)
{
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}
#endif

/* ---------- n-gram ---------- */

/* Binary search in the page index, then in one page: int64 keys then int32 rows. */
static int key_lookup(unsigned first_block, int index_start, int entries, int64_t key)
{
    const int pages = (entries + HD_KEYS_PER_PAGE - 1) / HD_KEYS_PER_PAGE;
    const int64_t *index = hd_need(HD_B_NGIDX, (HD_BI_PAGES + HD_TRI_PAGES) * sizeof(int64_t));
    index += index_start;
    int lo = 0, hi = pages - 1, page = -1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (index[mid] <= key) { page = mid; lo = mid + 1; }
        else hi = mid - 1;
    }
    if (page < 0) return 0;
    const int count = page == pages - 1 ? entries - page * HD_KEYS_PER_PAGE : HD_KEYS_PER_PAGE;
    const uint8_t *data = hd_need(first_block + page, HD_KEYS_PER_PAGE * 12);
    const int64_t *keys = (const int64_t *)data;
    const int32_t *rows = (const int32_t *)(data + HD_KEYS_PER_PAGE * 8);
    lo = 0;
    hi = count - 1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (keys[mid] == key) return rows[mid];
        if (keys[mid] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0;
}

static void ngram_add(HdState *st, int token, float *h)
{
    int row = 0;
    if (st->pos >= 2)
        row = key_lookup(HD_B_TRI, HD_BI_PAGES, HD_TRIGRAMS,
                         ((int64_t)st->prev2 * HD_VOCAB + st->prev) * HD_VOCAB + token);
    if (st->pos >= 1 && row == 0)
        row = key_lookup(HD_B_BI, 0, HD_BIGRAMS, (int64_t)st->prev * HD_VOCAB + token);
    const int chunk = row / HD_ROWS_PER_CHUNK, at = row % HD_ROWS_PER_CHUNK;
#ifdef HD_PC
    if (!FMT(st, HD_NG8)) {
        float vec[HD_RANK];
        const float *tab = hd_need(HD_B_TABF + chunk, (size_t)(at + 1) * HD_RANK * 4);
        memcpy(vec, tab + at * HD_RANK, sizeof vec);
        const float *proj = hd_need(HD_B_PROJF, HD_HIDDEN * HD_RANK * 4);
        for (int j = 0; j < HD_HIDDEN; j++) h[j] += fdot(proj + j * HD_RANK, vec, HD_RANK);
        return;
    }
#endif
    int8_t vec[HD_RANK];
    const int8_t *tab = hd_need(HD_B_TAB8 + chunk, HD_ROWS_PER_CHUNK * (HD_RANK + 4));
    const float vs = ((const float *)(tab + HD_ROWS_PER_CHUNK * HD_RANK))[at];
    memcpy(vec, tab + at * HD_RANK, sizeof vec);
    const int8_t *proj = hd_need(HD_B_PROJ8, HD_HIDDEN * (HD_RANK + 4));
    const float *ps = (const float *)(proj + HD_HIDDEN * HD_RANK);
    for (int j = 0; j < HD_HIDDEN; j++) {
        int32_t sum = 0;
        for (int k = 0; k < HD_RANK; k++) sum += (int32_t)proj[j * HD_RANK + k] * vec[k];
        h[j] += (float)sum * ps[j] * vs;
    }
}

/* ---------- attention ---------- */

static void rope_apply(float *x, int pos)
{
    for (int j = 0; j < ROPE_HALF; j++) {
        const float angle = (float)pos * s.rope_freq[j];
        const float c = cosf(angle), sn = sinf(angle);
        for (int hd = 0; hd < HD_HEADS; hd++) {
            float *vec = x + hd * HD_HEAD;
            const float a = vec[j], b = vec[ROPE_HALF + j];
            vec[j] = a * c - b * sn;
            vec[ROPE_HALF + j] = a * sn + b * c;
        }
    }
}

static void softmax(float *x, int n)
{
    float max = x[0], sum = 0.0f;
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    for (int i = 0; i < n; i++) sum += x[i] = expf(x[i] - max);
    for (int i = 0; i < n; i++) x[i] /= sum;
}

/* Cache this position's k and v, then attend over the document. */
static void attention(HdState *st, int layer, const float *q, const float *k,
                      const float *v, float *out)
{
    const int pos = st->pos;
    const float norm = 0.125f; /* 1/sqrt(64) */
#ifdef HD_PC
    if (!FMT(st, HD_KV8)) {
        float *kc = float_k + (size_t)layer * HD_MAX_TOKENS * HD_HIDDEN;
        float *vc = float_v + (size_t)layer * HD_MAX_TOKENS * HD_HIDDEN;
        memcpy(kc + pos * HD_HIDDEN, k, HD_HIDDEN * 4);
        memcpy(vc + pos * HD_HIDDEN, v, HD_HIDDEN * 4);
        for (int hd = 0; hd < HD_HEADS; hd++) {
            const int at = hd * HD_HEAD;
            for (int p = 0; p <= pos; p++)
                s.scores[p] = fdot(q + at, kc + p * HD_HIDDEN + at, HD_HEAD) * norm;
            softmax(s.scores, pos + 1);
            for (int d = 0; d < HD_HEAD; d++) out[at + d] = 0.0f;
            for (int p = 0; p <= pos; p++)
                for (int d = 0; d < HD_HEAD; d++)
                    out[at + d] += s.scores[p] * vc[p * HD_HIDDEN + at + d];
        }
        return;
    }
#endif
    for (int hd = 0; hd < HD_HEADS; hd++) {
        const int at = hd * HD_HEAD;
        int16_t qc[HD_HEAD];
        quant8(k + at, HD_HEAD, &st->k8[layer][pos][at], &st->ks[layer][pos][hd]);
        quant8(v + at, HD_HEAD, &st->v8[layer][pos][at], &st->vs[layer][pos][hd]);
        const float qs = quant16(q + at, HD_HEAD, qc) * norm;
        for (int p = 0; p <= pos; p++)
            s.scores[p] = (float)dot16x8(qc, &st->k8[layer][p][at], HD_HEAD) * qs * st->ks[layer][p][hd];
        softmax(s.scores, pos + 1);
        for (int d = 0; d < HD_HEAD; d++) out[at + d] = 0.0f;
        for (int p = 0; p <= pos; p++) {
            const float w = s.scores[p] * st->vs[layer][p][hd];
            for (int d = 0; d < HD_HEAD; d++) out[at + d] += w * (float)st->v8[layer][p][at + d];
        }
    }
}

/* ---------- token ---------- */

static void embed(const HdState *st, int token, float *h)
{
    const int chunk = token / HD_ROWS_PER_CHUNK, at = token % HD_ROWS_PER_CHUNK;
    (void)st;
#ifdef HD_PC
    if (!FMT(st, HD_OUT8)) {
        const float *rows = hd_need(HD_B_EMBF + chunk, (size_t)HD_ROWS_PER_CHUNK * HD_HIDDEN * 4);
        memcpy(h, rows + at * HD_HIDDEN, HD_HIDDEN * 4);
        return;
    }
#endif
    const int8_t *rows = hd_need(HD_B_EMB8 + chunk, HD_ROWS_PER_CHUNK * (HD_HIDDEN + 4));
    const float scale = ((const float *)(rows + HD_ROWS_PER_CHUNK * HD_HIDDEN))[at];
    for (int i = 0; i < HD_HIDDEN; i++) h[i] = scale * (float)rows[at * HD_HIDDEN + i];
}

#ifdef HD_HEAD_HOOK
void hd_head_hook(const float *x, int best);    /* state capture on the PC */
#endif

/* Score every row of the tied output table; returns the best token. */
static int head_logits(const HdState *st, const float *x, float *logits)
{
    int best = 0;
    float best_score = -INFINITY;
    int16_t xc[HD_HIDDEN];
    const float xs = quant16(x, HD_HIDDEN, xc);
    (void)st;
#ifdef HD_TOP2
    int top_best = -1;
    if ((st->flags & HD_TOP) && !logits) {
        const int8_t *rows;
        const float *scales;
        const int *ids;
        const int n = hd_top_rows(x, &rows, &scales, &ids);
        for (int i = 0; i < n; i++) {
            const float score = (float)dot16x8(xc, rows + i * HD_HIDDEN, HD_HIDDEN) * xs * scales[i];
            if (score > best_score) { best_score = score; best = ids[i]; }
        }
#ifndef HD_TOPVERIFY
        return best;
#else
        top_best = best;
        best = 0;
        best_score = -INFINITY;
#endif
    }
#endif
    for (int c = 0; c < HD_EMB_CHUNKS; c++) {
        const int8_t *rows = 0;
        const float *scales = 0;
#ifdef HD_PC
        const float *frows = 0;
        if (!FMT(st, HD_OUT8))
            frows = hd_need(HD_B_EMBF + c, (size_t)HD_ROWS_PER_CHUNK * HD_HIDDEN * 4);
        else
#endif
        {
            rows = hd_need(HD_B_EMB8 + c, HD_ROWS_PER_CHUNK * (HD_HIDDEN + 4));
            scales = (const float *)(rows + HD_ROWS_PER_CHUNK * HD_HIDDEN);
        }
        for (int r = 0; r < HD_ROWS_PER_CHUNK; r++) {
            float score;
#ifdef HD_PC
            if (frows)
                score = fdot(frows + r * HD_HIDDEN, x, HD_HIDDEN);
            else
#endif
                score = (float)dot16x8(xc, rows + r * HD_HIDDEN, HD_HIDDEN) * xs * scales[r];
            const int id = c * HD_ROWS_PER_CHUNK + r;
            if (logits) logits[id] = score;
            if (score > best_score) { best_score = score; best = id; }
        }
    }
#ifdef HD_HEAD_HOOK
    hd_head_hook(x, best);
#endif
#ifdef HD_TOPVERIFY
    if (top_best >= 0) hd_top_checked(top_best, best);
#endif
    return best;
}

void hd_init(HdState *st, int flags)
{
    memset(st, 0, sizeof *st);
    st->flags = flags;
    st->prev = st->prev2 = -1;
    memset(&s, 0, sizeof s);
    for (int j = 0; j < ROPE_HALF; j++)
        s.rope_freq[j] = powf(10000.0f, -(float)(2 * j) / 32.0f);
}

int hd_step(HdState *st, int token, float *logits)
{
    if (st->failed) return -1;
    if (st->pos > 0 && st->prev == HD_EOD) {
        st->pos = 0;
        st->prev = st->prev2 = -1;
    }
    const int pos = st->pos;
    if (pos >= HD_MAX_TOKENS || token < 0 || token >= HD_VOCAB) return -1;
    embed(st, token, s.h);

    for (int layer = 0; layer < HD_LAYERS; layer++) {
        const unsigned base = HD_B_LAYER + layer * HD_L_COUNT;
        if (layer == HD_NGRAM_LAYER) ngram_add(st, token, s.h);
        memcpy(s.small, hd_need(base + HD_L_SMALL, sizeof s.small), sizeof s.small);
        rmsnorm(s.h, s.small + S_INORM, s.xn, HD_HIDDEN);

        if (!q4_matvec(st, base + HD_L_QKV, 24, s.xn, s.qkv)) goto fail;
#ifdef HD_TRACE
        hd_trace(1, layer, s.xn, s.qkv);
#endif
        /* Canon 3-tap filter on the raw qkv; history keeps the raw values. */
        const float *canon = s.small + S_CANON;
        for (int i = 0; i < HD_QKV; i++) {
            const float raw = s.qkv[i];
            float v = raw * (1.0f + canon[3 * i]);
            if (pos >= 1) v += st->canon1[layer][i] * canon[3 * i + 1];
            if (pos >= 2) v += st->canon2[layer][i] * canon[3 * i + 2];
            st->canon2[layer][i] = st->canon1[layer][i];
            st->canon1[layer][i] = raw;
            s.qkv[i] = v;
        }
        float *q = s.qkv, *k = s.qkv + HD_HIDDEN, *v = s.qkv + 2 * HD_HIDDEN;
        for (int hd = 0; hd < HD_HEADS; hd++) {
            rmsnorm(q + hd * HD_HEAD, s.small + S_QNORM, q + hd * HD_HEAD, HD_HEAD);
            rmsnorm(k + hd * HD_HEAD, s.small + S_KNORM, k + hd * HD_HEAD, HD_HEAD);
        }
        rope_apply(q, pos);
        rope_apply(k, pos);
        if (layer == 0) {
            memcpy(s.v_first, v, sizeof s.v_first);
        } else {
            const float *mix = s.small + S_MIX;
            for (int i = 0; i < HD_HIDDEN; i++) v[i] = mix[0] * v[i] + mix[1] * s.v_first[i];
        }
        attention(st, layer, q, k, v, s.attn);
        for (int hd = 0; hd < HD_HEADS; hd++) {
            float sum = 0.0f;
            for (int i = 0; i < HD_HIDDEN; i++) sum += s.small[S_GATE + hd * HD_HIDDEN + i] * s.xn[i];
            const float g = 1.0f / (1.0f + expf(-sum));
            for (int d = 0; d < HD_HEAD; d++) s.attn[hd * HD_HEAD + d] *= g;
        }
        if (!q4_matvec(st, base + HD_L_O, 8, s.attn, s.out)) goto fail;
#ifdef HD_TRACE
        hd_trace(6, layer, s.attn, s.out);
#endif
        for (int i = 0; i < HD_HIDDEN; i++) s.h[i] += s.out[i];

        rmsnorm(s.h, s.small + S_PNORM, s.xn, HD_HIDDEN);
        if (!q4_matvec(st, base + HD_L_GATE, 52, s.xn, s.gate_up)) goto fail;
#ifdef HD_TRACE
        hd_trace(9, layer, s.xn, s.gate_up);
#endif
        for (int i = 0; i < HD_INTER; i++) {
            const float g = s.gate_up[i];
            s.act[i] = (g / (1.0f + expf(-g))) * s.gate_up[HD_INTER + i];
        }
        for (int i = HD_INTER; i < 1792; i++) s.act[i] = 0.0f;
        if (!q4_down(base + HD_L_DOWN, s.act, s.out)) goto fail;
#ifdef HD_TRACE
        hd_trace(10, layer, s.act, s.out);
#endif
        for (int i = 0; i < HD_HIDDEN; i++) s.h[i] += s.out[i];
    }

    int next = 0;
    if (logits != HD_NO_OUTPUT) {
        rmsnorm(s.h, hd_need(HD_B_NORM, HD_HIDDEN * 4), s.xn, HD_HIDDEN);
        next = head_logits(st, s.xn, logits);
    }
    st->prev2 = st->prev;
    st->prev = token;
    st->pos = pos + 1;
    return next;
fail:
    st->failed = 1;
    return -1;
}
