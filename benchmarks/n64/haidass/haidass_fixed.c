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
    float scores[HD_HEADS][HD_MAX_TOKENS], rope_freq[ROPE_HALF], rope_cos[ROPE_HALF], rope_sin[ROPE_HALF];
    float gate[HD_HEADS];
} s;

size_t hd_scratch_bytes(void) { return sizeof s; }

static void rmsnorm(const float *x, const float *weight, float *out, int dim)
{
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)dim + EPS);
    for (int i = 0; i < dim; i++) out[i] = x[i] * inv * weight[i];
}

/* ---------- matrix jobs ----------
 * The RSP runs a list of 64-row bands. The CPU's own work calls jobs_pump()
 * every few dozen microseconds, which starts the next band as soon as the last
 * one ends and then converts the finished one; jobs_wait(n) returns once the
 * first n bands' results are in place. */
#ifndef HD_DONE_READING
#define HD_DONE_READING(data, bytes) ((void)0)
#endif
#ifndef HD_TICKS
#define HD_TICKS() 0u
#endif
static uint32_t rsp_wait_ticks;
static struct { const struct tb_pk_input *in; float *out; unsigned block, bytes; bool add; } job[52];
static unsigned jobs_posted, jobs_started, jobs_done;
static bool jobs_failed;

static void jobs_step(bool block)
{
    const bool running = jobs_started > jobs_done;
    if (jobs_failed || jobs_done == jobs_posted) return;
    if (running) {
        if (!tb_pk_q4f_done()) {
            if (!block) return;
            const uint32_t t0 = HD_TICKS();
            if (!tb_pk_q4f_join(&s.sp, jobs_done & 1)) { jobs_failed = true; return; }
            rsp_wait_ticks += (uint32_t)(HD_TICKS() - t0);
        } else if (!tb_pk_q4f_join(&s.sp, jobs_done & 1)) { jobs_failed = true; return; }
    }
    if (jobs_started < jobs_posted) {
        const unsigned j = jobs_started;
        if (!tb_pk_q4f_start(&s.sp, job[j].in, hd_need(job[j].block, job[j].bytes), job[j].bytes, j & 1)) {
            jobs_failed = true;
            return;
        }
        jobs_started++;
    }
    if (running) {
        float *out = job[jobs_done].out;
        if (job[jobs_done].add) {
            tb_pk_q4f_convert(jobs_done & 1, s.slice);
            for (int i = 0; i < 64; i++) out[i] += s.slice[i];
        } else {
            tb_pk_q4f_convert(jobs_done & 1, out);
        }
        jobs_done++;
    }
}
static void jobs_pump(void) { jobs_step(false); }
static bool jobs_wait(unsigned n)
{
    jobs_pump();
    while (jobs_done < n && !jobs_failed) jobs_step(true);
    return !jobs_failed;
}

static void job_add(const struct tb_pk_input *in, unsigned block, unsigned bytes, float *out, bool add)
{
    job[jobs_posted].in = in;
    job[jobs_posted].block = block;
    job[jobs_posted].bytes = bytes;
    job[jobs_posted].out = out;
    job[jobs_posted++].add = add;
}

/* Start out = W x for a 4-bit matrix stored as `bands` blocks of 64 rows. */
static bool q4_start(unsigned block, int bands, const float *x, float *out)
{
    jobs_posted = jobs_started = jobs_done = 0;
    if (jobs_failed || !tb_pk_prepare(&s.in[0], TB_PK_Q4, x, HD_HIDDEN)) return false;
    for (int b = 0; b < bands; b++) job_add(&s.in[0], block + b, BAND512, out + 64 * b, false);
    jobs_pump();
    return true;
}

/* down_proj: 1664 columns padded to 1792 = slices of 512, 512 and 768. */
static bool q4_down_start(unsigned block, const float *x, float *out)
{
    static const unsigned cols[3] = {512, 512, 768};
    jobs_posted = jobs_started = jobs_done = 0;
    if (jobs_failed) return false;
    for (int i = 0; i < 3; i++)
        if (!tb_pk_prepare(&s.in[i], TB_PK_Q4, x + 512 * i, cols[i])) return false;
    for (int b = 0; b < 8; b++)
        for (int i = 0; i < 3; i++)
            job_add(&s.in[i], block + 3 * b + i, cols[i] == 768 ? BAND768 : BAND512, out + 64 * b, i > 0);
    jobs_pump();
    return true;
}

/* e^x to about 5e-6 relative, without the library's double arithmetic. */
static float fast_exp(float x)
{
    if (x < -86.0f) return 0.0f;
    if (x > 86.0f) x = 86.0f;
    const float t = x * 1.44269504f;
    const int n = (int)t - (t < 0.0f);
    const float f = t - (float)n;
    const float p = 1.0f + f * (0.693147181f + f * (0.240226507f + f * (0.0555041087f +
                    f * (0.00961812911f + f * 0.00150438f))));
    const uint32_t bits = (uint32_t)(n + 127) << 23;
    float scale;
    memcpy(&scale, &bits, sizeof scale);
    return p * scale;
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

/* The angles depend only on the position: once a token. */
static void rope_angles(int pos)
{
    for (int j = 0; j < ROPE_HALF; j++) {
        const float angle = (float)pos * s.rope_freq[j];
        s.rope_cos[j] = cosf(angle);
        s.rope_sin[j] = sinf(angle);
    }
}

static void rope_head(float *vec)
{
    for (int j = 0; j < ROPE_HALF; j++) {
        const float a = vec[j], b = vec[ROPE_HALF + j], c = s.rope_cos[j], sn = s.rope_sin[j];
        vec[j] = a * c - b * sn;
        vec[ROPE_HALF + j] = a * sn + b * c;
    }
}

static void softmax(float *x, int n)
{
    float max = x[0], sum = 0.0f;
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    for (int i = 0; i < n; i++) {
        sum += x[i] = fast_exp(x[i] - max);
        if ((i & 31) == 31) jobs_pump();
    }
    const float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

/* One head: keep this position's k, then score the document's positions. */
static void attention_scores(HdState *st, int layer, int hd, const float *q, const float *k)
{
    const int pos = st->pos, at = hd * HD_HEAD;
    float *scores = s.scores[hd];
#ifdef HD_PC
    if (!FMT(st, HD_KV8)) {
        float *kc = float_k + (size_t)layer * HD_MAX_TOKENS * HD_HIDDEN;
        memcpy(kc + pos * HD_HIDDEN + at, k, HD_HEAD * 4);
        for (int p = 0; p <= pos; p++) scores[p] = fdot(q, kc + p * HD_HIDDEN + at, HD_HEAD) * 0.125f;
        softmax(scores, pos + 1);
        return;
    }
#endif
    int16_t qc[HD_HEAD];
    quant8(k, HD_HEAD, &st->k8[layer][pos][at], &st->ks[layer][pos][hd]);
    const float qs = quant16(q, HD_HEAD, qc) * 0.125f;   /* 1/sqrt(64) */
    for (int p = 0; p <= pos; p++) {
        scores[p] = (float)dot16x8(qc, &st->k8[layer][p][at], HD_HEAD) * qs * st->ks[layer][p][hd];
        if ((p & 7) == 7) jobs_pump();
    }
    softmax(scores, pos + 1);
}

/* The same head once its v is known: keep v, then the weighted sum. */
static void attention_values(HdState *st, int layer, int hd, const float *v, float *out)
{
    const int pos = st->pos, at = hd * HD_HEAD;
    float *w = s.scores[hd];
#ifdef HD_PC
    if (!FMT(st, HD_KV8)) {
        float *vc = float_v + (size_t)layer * HD_MAX_TOKENS * HD_HIDDEN;
        memcpy(vc + pos * HD_HIDDEN + at, v, HD_HEAD * 4);
        for (int d = 0; d < HD_HEAD; d++) out[d] = 0.0f;
        for (int p = 0; p <= pos; p++)
            for (int d = 0; d < HD_HEAD; d++) out[d] += w[p] * vc[p * HD_HIDDEN + at + d];
        return;
    }
#endif
    int16_t wc[HD_MAX_TOKENS];
    int32_t sum[HD_HEAD] = {0};
    quant8(v, HD_HEAD, &st->v8[layer][pos][at], &st->vs[layer][pos][hd]);
    for (int p = 0; p <= pos; p++) w[p] *= st->vs[layer][p][hd];
    const float ws = quant16(w, pos + 1, wc);
    for (int p = 0; p <= pos; p++) {             /* 128 terms of 32767 * 127 fit int32 */
        const int32_t weight = wc[p];
        const int8_t *row = &st->v8[layer][p][at];
        if (weight)
            for (int d = 0; d < HD_HEAD; d++) sum[d] += weight * row[d];
        if ((p & 7) == 7) jobs_pump();
    }
    for (int d = 0; d < HD_HEAD; d++) out[d] = ws * (float)sum[d];
}

/* Canon 3-tap filter on 64 raw q, k or v values; history keeps the raw ones. */
static void canon_head(HdState *st, int layer, int first)
{
    const float *canon = s.small + S_CANON + 3 * first;
    float *x = s.qkv + first, *h1 = st->canon1[layer] + first, *h2 = st->canon2[layer] + first;
    const int pos = st->pos;
    for (int i = 0; i < HD_HEAD; i++, canon += 3) {
        const float raw = x[i], one = h1[i];
        float v = raw * (1.0f + canon[0]);
        if (pos >= 1) v += one * canon[1];
        if (pos >= 2) v += h2[i] * canon[2];
        h2[i] = one;
        h1[i] = raw;
        x[i] = v;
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
    rope_angles(pos);
    jobs_failed = false;

    for (int layer = 0; layer < HD_LAYERS; layer++) {
        const unsigned base = HD_B_LAYER + layer * HD_L_COUNT;
        if (layer == HD_NGRAM_LAYER) ngram_add(st, token, s.h);
        const void *small = hd_need(base + HD_L_SMALL, sizeof s.small);
        memcpy(s.small, small, sizeof s.small);
        HD_DONE_READING(small, sizeof s.small);
        rmsnorm(s.h, s.small + S_INORM, s.xn, HD_HIDDEN);

        if (!q4_start(base + HD_L_QKV, 24, s.xn, s.qkv)) goto fail;
#ifdef HD_TRACE
        jobs_wait(24);
        hd_trace(1, layer, s.xn, s.qkv);
#endif
        /* Beside the bands: the output gates, then each head as its rows land. */
        for (int hd = 0; hd < HD_HEADS; hd++) {
            const float *g = s.small + S_GATE + hd * HD_HIDDEN;
            float sum = 0.0f;
            for (int i = 0; i < HD_HIDDEN; i += 64) {
                for (int j = i; j < i + 64; j++) sum += g[j] * s.xn[j];
                jobs_pump();
            }
            s.gate[hd] = 1.0f / (1.0f + fast_exp(-sum));
        }
        float *q = s.qkv, *k = s.qkv + HD_HIDDEN, *v = s.qkv + 2 * HD_HIDDEN;
        for (int hd = 0; hd < HD_HEADS; hd++) {
            const int at = hd * HD_HEAD;
            if (!jobs_wait(hd + 1)) goto fail;
            canon_head(st, layer, at);
            rmsnorm(q + at, s.small + S_QNORM, q + at, HD_HEAD);
            rope_head(q + at);
        }
        for (int hd = 0; hd < HD_HEADS; hd++) {
            const int at = hd * HD_HEAD;
            if (!jobs_wait(HD_HEADS + hd + 1)) goto fail;
            canon_head(st, layer, HD_HIDDEN + at);
            rmsnorm(k + at, s.small + S_KNORM, k + at, HD_HEAD);
            rope_head(k + at);
            jobs_pump();
            attention_scores(st, layer, hd, q + at, k + at);
        }
        for (int hd = 0; hd < HD_HEADS; hd++) {
            const int at = hd * HD_HEAD;
            const float *mix = s.small + S_MIX;
            if (!jobs_wait(2 * HD_HEADS + hd + 1)) goto fail;
            canon_head(st, layer, 2 * HD_HIDDEN + at);
            if (layer == 0)
                memcpy(s.v_first + at, v + at, HD_HEAD * 4);
            else
                for (int i = at; i < at + HD_HEAD; i++) v[i] = mix[0] * v[i] + mix[1] * s.v_first[i];
            jobs_pump();
            attention_values(st, layer, hd, v + at, s.attn + at);
            for (int d = at; d < at + HD_HEAD; d++) s.attn[d] *= s.gate[hd];
        }
        if (!q4_start(base + HD_L_O, 8, s.attn, s.out)) goto fail;
        for (int b = 0; b < 8; b++) {
            if (!jobs_wait(b + 1)) goto fail;
            for (int i = 64 * b; i < 64 * b + 64; i++) s.h[i] += s.out[i];
        }
#ifdef HD_TRACE
        hd_trace(6, layer, s.attn, s.out);
#endif

        rmsnorm(s.h, s.small + S_PNORM, s.xn, HD_HIDDEN);
        if (!q4_start(base + HD_L_GATE, 52, s.xn, s.gate_up)) goto fail;
        for (int b = 0; b < 26; b++) {
            if (!jobs_wait(b + 1)) goto fail;
            for (int i = 64 * b; i < 64 * b + 64; i++) {
                const float g = s.gate_up[i];
                s.act[i] = g / (1.0f + fast_exp(-g));
                if ((i & 15) == 15) jobs_pump();
            }
        }
        for (int b = 0; b < 26; b++) {
            if (!jobs_wait(26 + b + 1)) goto fail;
            for (int i = 64 * b; i < 64 * b + 64; i++) s.act[i] *= s.gate_up[HD_INTER + i];
        }
#ifdef HD_TRACE
        hd_trace(9, layer, s.xn, s.gate_up);
#endif
        for (int i = HD_INTER; i < 1792; i++) s.act[i] = 0.0f;
        if (!q4_down_start(base + HD_L_DOWN, s.act, s.out) || !jobs_wait(24)) goto fail;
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
