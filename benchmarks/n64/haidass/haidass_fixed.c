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
/* A layer's small block. Gate tiles are in the order attention8.S reads. */
struct small {
    int8_t gate[8][64][HD_HEADS];            /* [64 columns][column][head] */
    int8_t canon[3][HD_QKV];                 /* 3 taps */
    int16_t norm[2 * HD_HIDDEN + 2 * HD_HEAD];   /* input, q, k, post-attention */
    float gate_scale[HD_HEADS], canon_scale[3][HD_QKV / HD_HEAD], norm_scale[4], mix[2];
};
enum { N_IN = 0, N_Q = HD_HIDDEN, N_K = N_Q + HD_HEAD, N_POST = N_K + HD_HEAD };

/* One token on its way through the layers. */
typedef struct {
    struct tb_pk_input in;                   /* of the matrix being multiplied */
    float h[HD_HIDDEN], v_first[HD_HIDDEN];
    union {
        _Alignas(16) float w[2 * HD_INTER];  /* q, k, v; then gate and up */
        struct {
            float qkv[HD_QKV];
            _Alignas(16) int16_t code[HD_HIDDEN];   /* the gates' input, beside q, k and v */
            float scale;
        } gate_in;
        struct {
            float act[HD_INTER + 128];       /* gate, turned into down's input in place */
            struct tb_pk_input in2[2];       /* its last 512 and 768 columns */
        } down;
    };
    float gate[HD_HEADS], rope_cos[ROPE_HALF], rope_sin[ROPE_HALF];
    int token, pos, prev, prev2;
#ifdef HD_BESIDE
    struct { int16_t alpha[4]; int exp; } pre[3];   /* per input of this matrix, once */
    unsigned pre_done;                              /* bit per slice */
#endif
} HdToken;

static HdToken single;                       /* hd_step's */
static struct Scratch {
    struct tb_pk_sp sp;
    float xn[HD_HIDDEN];
    const struct small *small;       /* this layer's */
#ifndef HD_SMALL_STAYS
    _Alignas(16) struct small small_copy;
#endif
    float norm[2 * HD_HIDDEN + 2 * HD_HEAD], canon[3 * HD_HEAD];
    float attn[HD_HIDDEN], slice[64];
    float scores[HD_HEADS][HD_MAX_TOKENS], rope_freq[ROPE_HALF];
} s;

size_t hd_scratch_bytes(void) { return sizeof s + sizeof single; }
size_t hd_token_bytes(void) { return sizeof(HdToken); }

/* This layer's norm weights as floats. */
static void norm_expand(unsigned part, unsigned at, unsigned n)
{
    const float scale = s.small->norm_scale[part];
    for (unsigned i = at; i < at + n; i++) s.norm[i] = scale * (float)s.small->norm[i];
}
/* One head's three taps, interleaved; the first with its 1 added. */
static void canon_expand(int first)
{
    const float s0 = s.small->canon_scale[0][first / HD_HEAD], s1 = s.small->canon_scale[1][first / HD_HEAD],
                s2 = s.small->canon_scale[2][first / HD_HEAD];
    const int8_t *c0 = s.small->canon[0] + first, *c1 = s.small->canon[1] + first, *c2 = s.small->canon[2] + first;
    float *out = s.canon;
    for (int i = 0; i < HD_HEAD; i++, out += 3) {
        out[0] = 1.0f + s0 * (float)c0[i];
        out[1] = s1 * (float)c1[i];
        out[2] = s2 * (float)c2[i];
    }
}

static void rmsnorm(const float *x, const float *weight, float *out, int dim)
{
    float ss = 0.0f;
    for (int i = 0; i < dim; i += 4) {          /* dim is a multiple of 4; added in order */
        const float a = x[i], b = x[i + 1], c = x[i + 2], d = x[i + 3];
        ss += a * a; ss += b * b; ss += c * c; ss += d * d;
    }
    const float inv = 1.0f / sqrtf(ss / (float)dim + EPS);
    for (int i = 0; i < dim; i += 4) {
        const float a = x[i], b = x[i + 1], c = x[i + 2], d = x[i + 3];
        out[i] = a * inv * weight[i]; out[i + 1] = b * inv * weight[i + 1];
        out[i + 2] = c * inv * weight[i + 2]; out[i + 3] = d * inv * weight[i + 3];
    }
}

#ifndef HD_TICKS
#define HD_TICKS() 0u
#endif

/* HD_PROF: the CPU's own time by section, without its waits for the RSP. */
#ifdef HD_PROF
enum { PROF_NORM, PROF_PREPARE, PROF_GATES, PROF_Q, PROF_K, PROF_SCORES, PROF_V, PROF_O, PROF_ACT, PROF_UP, PROF_DOWN, PROF_CONVERT, PROF_N };
static uint32_t prof[PROF_N], prof_at, prof_section;
static uint32_t prof_wait[PROF_N];              /* the CPU's waits for the RSP by section */
static void prof_to(unsigned section)
{
    const uint32_t now = HD_TICKS() ;
    prof[prof_section] += now - prof_at;
    prof_at = now;
    prof_section = section;
}
#define PROF(section) const unsigned prof_was = prof_section; prof_to(section)
#define PROF_END() prof_to(prof_was)
#define PROF_TO(section) prof_to(section)
#else
#define PROF(section) ((void)0)
#define PROF_END() ((void)0)
#define PROF_TO(section) ((void)0)
#endif

/* ---------- matrix jobs ----------
 * The RSP multiplies one matrix at a time by every token of the pass, 64 rows a
 * job: the first band for each token, then the next band, so a band stays in one
 * place while all tokens use it. The CPU's own work calls jobs_pump()
 * every few dozen microseconds, which starts the next band as soon as the last
 * one ends and then converts the finished one; jobs_wait(n) returns once the
 * first n jobs' results are in place. */
#ifndef HD_BUS_FREE                            /* no card or bus use until the next hd_need */
#define HD_BUS_FREE() ((void)0)
#endif
#ifndef HD_DONE_READING
#define HD_DONE_READING(data, bytes) ((void)0)
#endif
static uint32_t rsp_wait_ticks;
#ifdef HD_RSPSOLO     /* a measurement build: the CPU idles while each RSP job runs */
static uint32_t solo_ticks[2];                /* matrix bands; attention */
#endif
enum { M_QKV, M_O, M_GATE_UP, M_DOWN };
static const uint8_t matrix_block[4] = {HD_L_QKV, HD_L_O, HD_L_GATE, HD_L_DOWN}, matrix_bands[4] = {24, 8, 52, 24};
static HdToken *pass;                        /* the tokens in work */
static unsigned pass_n, matrix, matrix_at;   /* how many; which matrix; its first block */
static unsigned jobs_posted, jobs_started, jobs_done;   /* posted: jobs whose input is ready */
static bool jobs_failed;

static struct { unsigned band, token; } job_next, job_last;    /* to start, to finish */

#ifdef HD_BESIDE
/* The next job's start in two parts (console only). Everything that does not need a halted RSP is
 * done while the job before it runs; the alphas and the write-back of an input's codes once per
 * input rather than once per band. */
static bool hd_block_held(unsigned block);      /* hd_need() of it would free nothing */
static struct { bool on; const void *packet; } staged;

static void job_stage(bool running)
{
    HdToken *t = &pass[job_next.token];
    const unsigned slice = matrix == M_DOWN ? job_next.band % 3 : 0;
    const unsigned block = matrix_at + job_next.band, bytes = slice == 2 ? BAND768 : BAND512;
    if (!staged.on) {
        if (!(t->pre_done & 1u << slice)) {
            const struct tb_pk_input *in = slice ? &t->down.in2[slice - 1] : &t->in;
            const unsigned slabs = in->cols / 256;
            memset(t->pre[slice].alpha, 0, sizeof t->pre[slice].alpha);
            t->pre[slice].exp = q4f_alpha(in, slabs, t->pre[slice].alpha);
            data_cache_hit_writeback(in->act.q4, slabs * TB_PK_Q4_ACT);
            t->pre_done |= 1u << slice;
        }
        /* The slot's last job is converted: no line of it may be written back over the RSP's data. */
        data_cache_hit_invalidate(&q4f_return[jobs_started & 1], sizeof q4f_return[0]);
        staged.on = true;
        staged.packet = NULL;
    }
    if (!staged.packet && (!running || hd_block_held(block))) staged.packet = hd_need(block, bytes);
}

static bool job_start(void)
{
    HdToken *t = &pass[job_next.token];
    const unsigned slice = matrix == M_DOWN ? job_next.band % 3 : 0;
    const struct tb_pk_input *in = slice ? &t->down.in2[slice - 1] : &t->in;
    const unsigned slot = jobs_started & 1;
    job_stage(false);
    if (!wait_sp(SP_STATUS_HALTED | DMA_MASK, SP_STATUS_HALTED)) return false;
    if (s.sp.loaded != CODE_Q4F) {
        if (!tb_pk_q4f_start(&s.sp, in, staged.packet, slice == 2 ? BAND768 : BAND512, slot)) return false;
    } else {
        const int16_t *alpha = t->pre[slice].alpha;
        q4f_exp[slot] = t->pre[slice].exp;
        SP_DMEM[Q4F_ALPHA / 4] = (uint32_t)(uint16_t)alpha[0] << 16 | (uint16_t)alpha[1];
        SP_DMEM[Q4F_ALPHA / 4 + 1] = (uint32_t)(uint16_t)alpha[2] << 16;
        SP_DMEM[CONFIG / 4] = PhysicalAddr(staged.packet);
        SP_DMEM[CONFIG / 4 + 1] = PhysicalAddr(in->act.q4);
        SP_DMEM[CONFIG / 4 + 2] = PhysicalAddr(&q4f_return[slot]);
        SP_DMEM[CONFIG / 4 + 3] = in->cols / 256;
        SP_DMEM[CONFIG / 4 + 4] = 0;
        MEMORY_BARRIER();
        start_tile(0);
    }
    staged.on = false;
    jobs_started++;
    if (++job_next.token == pass_n) { job_next.token = 0; job_next.band++; }
    return true;
}
#else
static bool job_start(void)
{
    HdToken *t = &pass[job_next.token];
    const unsigned slice = matrix == M_DOWN ? job_next.band % 3 : 0;
    const struct tb_pk_input *in = slice ? &t->down.in2[slice - 1] : &t->in;
    const unsigned block = matrix_at + job_next.band, bytes = slice == 2 ? BAND768 : BAND512;
    if (!tb_pk_q4f_start(&s.sp, in, hd_need(block, bytes), bytes, jobs_started & 1)) return false;
    jobs_started++;
#ifdef HD_RSPSOLO
    const uint32_t t0 = HD_TICKS();
    if (!tb_pk_q4f_join(&s.sp, (jobs_started - 1) & 1)) return false;
    solo_ticks[0] += (uint32_t)(HD_TICKS() - t0);
#endif
    if (++job_next.token == pass_n) { job_next.token = 0; job_next.band++; }
    return true;
}
#endif

/* All 256 bytes are about to be written: take the lines without reading them. */
static void claim_row64(float *to)
{
#ifdef __mips__
    if (((uintptr_t)to & 15u) == 0)
        for (int i = 0; i < 64; i += 4)
            __asm__ volatile("cache 0x0d, 0(%0)" : : "r"(to + i) : "memory");
#else
    (void)to;
#endif
}

static inline __attribute__((always_inline)) void job_finish(void)
{
    HdToken *t = &pass[job_last.token];
    if (matrix == M_QKV || matrix == M_GATE_UP) {
        claim_row64(t->w + 64 * job_last.band);
        tb_pk_q4f_convert(jobs_done & 1, t->w + 64 * job_last.band);
    } else {
        float *h = t->h + 64 * (matrix == M_DOWN ? job_last.band / 3 : job_last.band);
        tb_pk_q4f_convert(jobs_done & 1, s.slice);
        for (int i = 0; i < 64; i += 4) {
            h[i] += s.slice[i]; h[i + 1] += s.slice[i + 1];
            h[i + 2] += s.slice[i + 2]; h[i + 3] += s.slice[i + 3];
        }
    }
    jobs_done++;
    if (++job_last.token == pass_n) { job_last.token = 0; job_last.band++; }
}

static void jobs_step(bool block)
{
    const bool running = jobs_started > jobs_done;
    if (jobs_failed || jobs_done == jobs_posted) return;
    if (running) {
        if (!tb_pk_q4f_done()) {
#ifdef HD_BESIDE
            if (jobs_started < jobs_posted) job_stage(true);
#endif
            if (!block) return;
            const uint32_t t0 = HD_TICKS();
            if (!tb_pk_q4f_join(&s.sp, jobs_done & 1)) { jobs_failed = true; return; }
            rsp_wait_ticks += (uint32_t)(HD_TICKS() - t0);
#ifdef HD_PROF
            prof_at += (uint32_t)(HD_TICKS() - t0);
            prof_wait[prof_section] += (uint32_t)(HD_TICKS() - t0);
#endif
        } else if (!tb_pk_q4f_join(&s.sp, jobs_done & 1)) { jobs_failed = true; return; }
    }
    if (jobs_started < jobs_posted) {
        if (!job_start()) { jobs_failed = true; return; }
    }
    if (running) {
        PROF(PROF_CONVERT);
        job_finish();
        PROF_END();
#ifdef HD_BESIDE
        if (jobs_started < jobs_posted && !jobs_failed) job_stage(true);   /* for the job after */
#endif
    }
}
static void jobs_pump(void) { jobs_step(false); }
#ifdef HD_BESIDE
#define HD_PUMP() jobs_pump()
#else
#define HD_PUMP() ((void)0)
#endif
static bool jobs_wait(unsigned n)
{
    jobs_pump();
    while (jobs_done < n && !jobs_failed) jobs_step(true);
    return !jobs_failed;
}

/* The next matrix; its inputs are posted as they get ready. */
static void matrix_start(int layer, unsigned which)
{
    matrix = which;
    matrix_at = HD_B_LAYER + layer * HD_L_COUNT + matrix_block[which];
    jobs_posted = jobs_started = jobs_done = 0;
    memset(&job_next, 0, sizeof job_next);
    memset(&job_last, 0, sizeof job_last);
#ifdef HD_BESIDE
    staged.on = false;
    for (unsigned i = 0; i < pass_n; i++) pass[i].pre_done = 0;
#endif
}
static void jobs_post_all(void);
/* One more token's input is ready. */
static void jobs_post(bool last)
{
    if (last) { jobs_post_all(); return; }
    jobs_posted++;
    jobs_pump();
}
static void jobs_post_all(void)
{
    jobs_posted = matrix_bands[matrix] * pass_n;
    jobs_pump();
}

/* tb_pk_prepare() for 4-bit weights in one pass: the same codes, sums and
 * scales. Rounding is the nearest-integer add of 1.5 * 2^23, whose low 16 bits
 * are the code; |code| <= 127 because inv comes from the largest value. */
static bool q4_prepare(struct tb_pk_input *in, const float *x, unsigned cols)
{
    typedef uint32_t __attribute__((may_alias)) bits_t;
    for (unsigned slab = 0; slab < cols / 256; slab++, x += 256) {
        const bits_t *bits = (const bits_t *)x;
        int16_t *act = in->act.q4[slab];
        uint32_t most = 0, at = 0;
        for (unsigned j = 0; j < 256; j += 4) {      /* the first of equal peaks wins */
            const uint32_t a = bits[j] << 1, b = bits[j + 1] << 1, c = bits[j + 2] << 1, d = bits[j + 3] << 1;
            if (a > most) { most = a; at = j; }
            if (b > most) { most = b; at = j + 1; }
            if (c > most) { most = c; at = j + 2; }
            if (d > most) { most = d; at = j + 3; }
        }
        if (most >= 0xff000000u) return false;
        if (most < 0x08000000u) {                 /* below 2^-119: zero */
            memset(act, 0, 264 * sizeof *act);
            in->alpha[slab] = 0.0f;
            continue;
        }
        const float inv = -127.0f / x[at];
        in->alpha[slab] = 1.0f / inv;
        for (unsigned g = 0; g < 8; g++) {
            const float *v = x + 32 * g;
            int sum = 0;
            for (unsigned h = 0; h < 2; h++, v += 16, act += 16) {
                for (unsigned i = 0; i < 8; i++) {
                    const union { float f; uint32_t u; } a = {inv * v[2 * i] + 12582912.0f},
                                                         b = {inv * v[2 * i + 1] + 12582912.0f};
                    const int c0 = (int16_t)a.u, c1 = (int16_t)b.u;
                    act[i] = (int16_t)c1;
                    act[i + 8] = (int16_t)(16 * c0 - c1);
                    sum += c0 + c1;
                }
            }
            in->act.q4[slab][256 + g] = (int16_t)sum;
        }
    }
    in->format = TB_PK_Q4;
    in->cols = cols;
    return true;
}

static __attribute__((noinline)) bool q4_input(struct tb_pk_input *in, const float *x, unsigned cols)
{
    PROF(PROF_PREPARE);
    const bool ok = q4_prepare(in, x, cols);
    PROF_END();
    return ok;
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

/* 1 / (1 + e^-x) from a table with straight lines between its points; off by
 * at most 1.3e-5. */
enum { SIG_STEPS = 32, SIG_REACH = 16 };
static float sigmoid_table[2 * SIG_REACH * SIG_STEPS + 2];
static void sigmoid_init(void)
{
    for (int i = 0; i < 2 * SIG_REACH * SIG_STEPS + 2; i++)
        sigmoid_table[i] = 1.0f / (1.0f + fast_exp((float)(SIG_REACH * SIG_STEPS - i) / SIG_STEPS));
}
static float sigmoid(float x)
{
    const float t = (x + (float)SIG_REACH) * (float)SIG_STEPS;
    if (!(t > 0.0f)) return 0.0f;
    if (t >= (float)(2 * SIG_REACH * SIG_STEPS)) return 1.0f;
    const int i = (int)t;
    return sigmoid_table[i] + (t - (float)i) * (sigmoid_table[i + 1] - sigmoid_table[i]);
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

static void ngram_add(const HdState *st, HdToken *t)
{
    const int token = t->token;
    float *h = t->h;
    int row = 0;
    (void)st;
    if (t->pos >= 2)
        row = key_lookup(HD_B_TRI, HD_BI_PAGES, HD_TRIGRAMS,
                         ((int64_t)t->prev2 * HD_VOCAB + t->prev) * HD_VOCAB + token);
    if (t->pos >= 1 && row == 0)
        row = key_lookup(HD_B_BI, 0, HD_BIGRAMS, (int64_t)t->prev * HD_VOCAB + token);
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
    HD_BUS_FREE();
    for (int j = 0; j < HD_HIDDEN; j++) {
        int32_t sum = 0;
        for (int k = 0; k < HD_RANK; k++) sum += (int32_t)proj[j * HD_RANK + k] * vec[k];
        h[j] += (float)sum * ps[j] * vs;
    }
}

/* ---------- attention ---------- */

/* The angles depend only on the position: once a token. */
static void rope_angles(HdToken *t)
{
    for (int j = 0; j < ROPE_HALF; j++) {
        const float angle = (float)t->pos * s.rope_freq[j];
        t->rope_cos[j] = cosf(angle);
        t->rope_sin[j] = sinf(angle);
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

/* For every head and tile: out[lane] = sum over d of operand[d] * tile[d][lane],
 * exact in 32 bits, stored as eight low halves then eight high ones. The console
 * defines HD_ATT_START and HD_ATT_JOIN to run attention8.S instead of this loop. */
static _Alignas(16) int16_t att_operand[2][HD_HEADS][HD_MAX_TOKENS];     /* two tokens in turn */
static _Alignas(16) uint16_t att_out[2][HD_HEADS * (HD_MAX_TOKENS / 8 > 8 ? HD_MAX_TOKENS / 8 : 8) * 16];
static _Alignas(16) uint16_t gate_out[HD_HEADS * 16];

#ifndef HD_ATT_START
#define HD_ATT_FLUSH(data, bytes) ((void)0)
#define HD_ATT_JOIN() true
#define HD_ATT_START att_model
static bool att_model(const int16_t *operand, unsigned operand_stride, const int8_t *cache, unsigned tiles, unsigned depth,
                      unsigned tile_stride, unsigned head_stride, uint16_t *out)
{
    for (int hd = 0; hd < HD_HEADS; hd++)
        for (unsigned t = 0; t < tiles; t++, out += 16) {
            const int8_t *tile = cache + hd * head_stride + t * tile_stride;
            for (unsigned lane = 0; lane < 8; lane++) {
                int64_t sum = 0;
                for (unsigned d = 0; d < depth; d++) sum += (int32_t)operand[hd * operand_stride / 2 + d] * tile[8 * d + lane];
                out[lane] = (uint16_t)sum;
                out[lane + 8] = (uint16_t)(sum >> 16);
            }
        }
    return true;
}
#else
static bool att_start(const int16_t *operand, unsigned operand_stride, const int8_t *cache, unsigned tiles, unsigned depth,
                      unsigned tile_stride, unsigned head_stride, uint16_t *out)
{
    if (!wait_sp(SP_STATUS_HALTED | DMA_MASK, SP_STATUS_HALTED)) return false;
    if (s.sp.loaded != CODE_ATT8) {
        if (!transfer(0x1000, att8_code, att8_end - att8_code, false)) return false;
        s.sp.loaded = CODE_ATT8;
    }
    data_cache_hit_invalidate(out, HD_HEADS * tiles * 32);
    const uint32_t command[8] = {PhysicalAddr(operand), PhysicalAddr(cache), PhysicalAddr(out), tiles,
                                 depth, tile_stride, head_stride, operand_stride};
    for (int i = 0; i < 8; i++) SP_DMEM[0xfc0 / 4 + i] = command[i];
    MEMORY_BARRIER();
    start_tile(0);
#ifdef HD_RSPSOLO
    const uint32_t t0 = HD_TICKS();
    if (!wait_sp(SP_STATUS_HALTED | SP_STATUS_BROKE | DMA_MASK, SP_STATUS_HALTED | SP_STATUS_BROKE)) return false;
    solo_ticks[1] += (uint32_t)(HD_TICKS() - t0);
#endif
    return true;
}

static bool att_join(void)
{
    const unsigned halt = SP_STATUS_HALTED | SP_STATUS_BROKE;
    const uint32_t t0 = HD_TICKS();
    const bool done = wait_sp(halt | DMA_MASK, halt);
    rsp_wait_ticks += (uint32_t)(HD_TICKS() - t0);
#ifdef HD_PROF
    prof_at += (uint32_t)(HD_TICKS() - t0);
    prof_wait[prof_section] += (uint32_t)(HD_TICKS() - t0);
#endif
    return done;
}
#endif

static float att_word(const uint16_t *tile, unsigned lane)
{
    return (float)(int32_t)((uint32_t)tile[lane + 8] << 16 | tile[lane]);
}

/* Keep one head's k or v for this position, in tile order. */
static void keep_k(HdState *st, int pos, int layer, int hd, const float *k)
{
    int8_t code[HD_HEAD];
    int8_t (*tile)[8] = st->k8[layer][hd][pos / 8];
    quant8(k, HD_HEAD, code, &st->ks[layer][hd][pos]);
    for (int d = 0; d < HD_HEAD; d++) tile[d][pos % 8] = code[d];
    HD_ATT_FLUSH(tile, 8 * HD_HEAD);
}

static void keep_v(HdState *st, int pos, int layer, int hd, const float *v)
{
    int8_t code[HD_HEAD];
    quant8(v, HD_HEAD, code, &st->vs[layer][hd][pos]);
    for (int d = 0; d < HD_HEAD; d += 8) {
        int8_t *to = st->v8[layer][hd][d / 8][pos];
        memcpy(to, code + d, 8);
        HD_ATT_FLUSH(to, 8);
    }
}

/* Attention for one token: gate, scores, values, each started here and joined by
 * the caller. `b` is the buffer: two tokens may be in work. */
static float q_scale[2][HD_HEADS], w_scale[2][HD_HEADS];

static void query_ready(const HdToken *t, int b)
{
    for (int hd = 0; hd < HD_HEADS; hd++)
        q_scale[b][hd] = quant16(t->w + hd * HD_HEAD, HD_HEAD, att_operand[b][hd]) * 0.125f;   /* 1/sqrt(64) */
}

/* The output gates' eight sums, each in eight parts of 64 columns. */
static bool gate_start(const HdToken *t)
{
    HD_ATT_FLUSH(t->gate_in.code, sizeof t->gate_in.code);
    return HD_ATT_START(t->gate_in.code, 2 * 64, s.small->gate[0][0], 1, 64, 0, sizeof s.small->gate[0], gate_out);
}
static void gate_finish(HdToken *t)
{
    for (int hd = 0; hd < HD_HEADS; hd++) {
        float sum = 0.0f;
        for (int part = 0; part < 8; part++) sum += att_word(gate_out + part * 16, hd);
        t->gate[hd] = sigmoid(sum * t->gate_in.scale * s.small->gate_scale[hd]);
    }
}

/* Scores of the document's positions for all heads. */
static bool scores_start(HdState *st, int pos, int layer, int b)
{
    HD_ATT_FLUSH(att_operand[b], sizeof att_operand[b]);
    return HD_ATT_START(att_operand[b][0], sizeof att_operand[b][0], st->k8[layer][0][0][0], pos / 8 + 1, HD_HEAD,
                        8 * HD_HEAD, sizeof st->k8[layer][0], att_out[b]);
}

/* Softmax, then this layer's value weights. */
static bool values_start(HdState *st, int pos, int layer, int b)
{
    const int n = pos + 1, tiles = pos / 8 + 1;
    for (int hd = 0; hd < HD_HEADS; hd++) {
        float *w = s.scores[hd];
        const float *ks = st->ks[layer][hd], *vs = st->vs[layer][hd];
        const uint16_t *raw = att_out[b] + hd * tiles * 16;
        int16_t *to = att_operand[b][hd];
        for (int p = 0; p < n; p++) w[p] = att_word(raw + p / 8 * 16, p % 8) * q_scale[b][hd] * ks[p];
        softmax(w, n);
        for (int p = 0; p < n; p++) w[p] *= vs[p];
        w_scale[b][hd] = quant16(w, n, to);
        for (int p = n; p % 8; p++) to[p] = 0;
    }
    HD_ATT_FLUSH(att_operand[b], sizeof att_operand[b]);
    return HD_ATT_START(att_operand[b][0], sizeof att_operand[b][0], st->v8[layer][0][0][0], HD_HEAD / 8, 8 * tiles,
                        8 * HD_MAX_TOKENS, sizeof st->v8[layer][0], att_out[b]);
}

static void values_finish(const float *gate, int b, float *out)
{
    for (int hd = 0; hd < HD_HEADS; hd++) {
        const float scale = w_scale[b][hd] * gate[hd];
        for (int d = 0; d < HD_HEAD; d++)
            out[hd * HD_HEAD + d] = att_word(att_out[b] + (hd * 8 + d / 8) * 16, d % 8) * scale;
    }
}

#ifdef HD_PC
/* The same with float32 k and v, for the checks of the other formats. */
static void attention_float(const HdToken *t, int layer, float *out)
{
    const int pos = t->pos;
    const float *q = t->w, *k = q + HD_HIDDEN, *v = k + HD_HIDDEN;
    float *kc = float_k + (size_t)layer * HD_MAX_TOKENS * HD_HIDDEN;
    float *vc = float_v + (size_t)layer * HD_MAX_TOKENS * HD_HIDDEN;
    memcpy(kc + pos * HD_HIDDEN, k, HD_HIDDEN * 4);
    memcpy(vc + pos * HD_HIDDEN, v, HD_HIDDEN * 4);
    for (int hd = 0; hd < HD_HEADS; hd++) {
        const int at = hd * HD_HEAD;
        float *w = s.scores[hd];
        for (int p = 0; p <= pos; p++) w[p] = fdot(q + at, kc + p * HD_HIDDEN + at, HD_HEAD) * 0.125f;
        softmax(w, pos + 1);
        for (int d = at; d < at + HD_HEAD; d++) out[d] = 0.0f;
        for (int p = 0; p <= pos; p++)
            for (int d = at; d < at + HD_HEAD; d++) out[d] += w[p] * vc[p * HD_HIDDEN + d];
        for (int d = at; d < at + HD_HEAD; d++) out[d] *= t->gate[hd];
    }
}
#endif

/* Canon 3-tap filter on 64 raw q, k or v values; history keeps the raw ones. */
static void canon_head(HdState *st, HdToken *t, int layer, int first)
{
    const float *canon = s.canon;
    float *x = t->w + first, *h1 = st->canon1[layer] + first, *h2 = st->canon2[layer] + first;
    const int pos = t->pos;
    for (int i = 0; i < HD_HEAD; i++, canon += 3) {
        const float raw = x[i], one = h1[i];
        float v = raw * canon[0];
        if (pos >= 1) v += one * canon[1];
        if (pos >= 2) v += h2[i] * canon[2];
        h2[i] = one;
        h1[i] = raw;
        x[i] = v;
    }
}

/* canon_head, rmsnorm and rope_head of a q or k head in two passes instead of
 * four: the same operations on each value, in the same order. */
static void qk_head(HdState *st, HdToken *t, int layer, int first, const float *weight)
{
    const float *canon = s.canon;
    float *x = t->w + first, *h1 = st->canon1[layer] + first, *h2 = st->canon2[layer] + first;
    const int pos = t->pos;
    float ss = 0.0f;
    if (pos >= 2) {
        for (int i = 0; i < HD_HEAD; i++, canon += 3) {
            const float raw = x[i], one = h1[i];
            float v = raw * canon[0];
            v += one * canon[1];
            v += h2[i] * canon[2];
            h2[i] = one;
            h1[i] = raw;
            x[i] = v;
            ss += v * v;
        }
    } else {
        for (int i = 0; i < HD_HEAD; i++, canon += 3) {
            const float raw = x[i], one = h1[i];
            float v = raw * canon[0];
            if (pos >= 1) v += one * canon[1];
            h2[i] = one;
            h1[i] = raw;
            x[i] = v;
            ss += v * v;
        }
    }
    const float inv = 1.0f / sqrtf(ss / (float)HD_HEAD + EPS);
    for (int j = 0; j < ROPE_HALF; j++) {
        const float a = x[j] * inv * weight[j], b = x[ROPE_HALF + j] * inv * weight[ROPE_HALF + j];
        const float c = t->rope_cos[j], sn = t->rope_sin[j];
        x[j] = a * c - b * sn;
        x[ROPE_HALF + j] = a * sn + b * c;
    }
    for (int i = 2 * ROPE_HALF; i < HD_HEAD; i++) x[i] = x[i] * inv * weight[i];
}

/* ---------- token ---------- */

#ifdef HD_EMBED_ROW
const int8_t *hd_embed_row(int token, float *scale);
#endif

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
#ifdef HD_EMBED_ROW
    if (st->flags & HD_TOP) {
        float row_scale;
        const int8_t *row = hd_embed_row(token, &row_scale);
        for (int i = 0; i < HD_HIDDEN; i++) h[i] = row_scale * (float)row[i];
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
        const int8_t *const *rows;
        const float *scales;
        const int *ids;
        const int n = hd_top_rows(x, &rows, &scales, &ids);
        for (int i = 0; i < n; i++) {
            const float score = (float)dot16x8(xc, rows[i], HD_HIDDEN) * xs * scales[i];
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
    sigmoid_init();
    for (int j = 0; j < ROPE_HALF; j++)
        s.rope_freq[j] = powf(10000.0f, -(float)(2 * j) / 32.0f);
}

/* One layer for every token of the pass. */
/* o's input for one token, from its finished values. */
static bool o_input(const HdState *st, HdToken *t, int layer, int b)
{
    (void)st;
    (void)layer;
    values_finish(t->gate, b, s.attn);
#ifdef HD_PC
    if (!FMT(st, HD_KV8)) attention_float(t, layer, s.attn);
#endif
    return q4_input(&t->in, s.attn, HD_HIDDEN);
}

static bool layer_run(HdState *st, int layer)
{
    const unsigned base = HD_B_LAYER + layer * HD_L_COUNT, n = pass_n;
    HdToken *const end = pass + n;
    PROF_TO(PROF_NORM);
    if (layer == HD_NGRAM_LAYER)
        for (HdToken *t = pass; t < end; t++) ngram_add(st, t);
    s.small = hd_need(base + HD_L_SMALL, sizeof *s.small);
#ifndef HD_SMALL_STAYS                         /* the block is only valid until the next one */
    memcpy(&s.small_copy, s.small, sizeof s.small_copy);
    HD_DONE_READING(s.small, sizeof s.small_copy);
    s.small = &s.small_copy;
#endif
    norm_expand(0, N_IN, HD_HIDDEN);

    matrix_start(layer, M_QKV);
    for (HdToken *t = pass; t < end; t++) {
        PROF_TO(PROF_NORM);
        rmsnorm(t->h, s.norm + N_IN, s.xn, HD_HIDDEN);
        if (!q4_input(&t->in, s.xn, HD_HIDDEN)) return false;
        jobs_post(t + 1 == end);
        PROF_TO(PROF_GATES);                   /* the output gates' input, beside the bands */
        t->gate_in.scale = quant16(s.xn, HD_HIDDEN, t->gate_in.code);
        jobs_pump();
    }
    norm_expand(1, N_Q, HD_HEAD);
    norm_expand(2, N_K, HD_HEAD);
    norm_expand(3, N_POST, HD_HIDDEN);
#ifdef HD_TRACE
    if (n == 1) {
        jobs_wait(24);
        hd_trace(1, layer, s.xn, pass->w);
    }
#endif

    /* Each head as its rows land. */
    unsigned due = 0;
    PROF_TO(PROF_Q);
    for (int at = 0; at < HD_HIDDEN; at += HD_HEAD) {
        canon_expand(at);
        for (HdToken *t = pass; t < end; t++) {
            if (!jobs_wait(++due)) return false;
            qk_head(st, t, layer, at, s.norm + N_Q);
        }
    }
    PROF_TO(PROF_K);
    for (int hd = 0; hd < HD_HEADS; hd++) {
        const int at = HD_HIDDEN + hd * HD_HEAD;
        canon_expand(at);
        for (HdToken *t = pass; t < end; t++) {
            if (!jobs_wait(++due)) return false;
            qk_head(st, t, layer, at, s.norm + N_K);
            HD_PUMP();
            keep_k(st, t->pos, layer, hd, t->w + at);
        }
    }
    if (n == 1) {                              /* the RSP scores, then sums the gates, beside the work on v */
        PROF_TO(PROF_SCORES);
        query_ready(pass, 0);
        if (!jobs_wait(3 * HD_HEADS) || !scores_start(st, pass->pos, layer, 0)) return false;
    }
    PROF_TO(PROF_V);
    for (int hd = 0; hd < HD_HEADS; hd++) {
        const int at = hd * HD_HEAD;
        const float *mix = s.small->mix;
        canon_expand(2 * HD_HIDDEN + at);
        if (n == 1 && hd == HD_HEADS / 2 && (!HD_ATT_JOIN() || !gate_start(pass))) return false;
        for (HdToken *t = pass; t < end; t++) {
            float *v = t->w + 2 * HD_HIDDEN + at;
            if (n > 1 && !jobs_wait(++due)) return false;
            canon_head(st, t, layer, 2 * HD_HIDDEN + at);
            HD_PUMP();
            if (layer == 0)
                memcpy(t->v_first + at, v, HD_HEAD * 4);
            else {
                const float m0 = mix[0], m1 = mix[1], *first = t->v_first + at;
                for (int i = 0; i < HD_HEAD; i += 4) {
                    const float a = v[i], b = v[i + 1], c = v[i + 2], d = v[i + 3];
                    v[i] = m0 * a + m1 * first[i]; v[i + 1] = m0 * b + m1 * first[i + 1];
                    v[i + 2] = m0 * c + m1 * first[i + 2]; v[i + 3] = m0 * d + m1 * first[i + 3];
                }
            }
            keep_v(st, t->pos, layer, hd, v);
            HD_PUMP();
        }
    }
    PROF_TO(PROF_SCORES);
    if (n == 1) {
        if (!HD_ATT_JOIN()) return false;
        gate_finish(pass);
        if (!values_start(st, pass->pos, layer, 0) || !HD_ATT_JOIN()) return false;
    } else {
        /* Each RSP start runs beside the CPU's work on the token before or after. */
        for (HdToken *t = pass; t < end; t++) {
            const int b = (t - pass) & 1;
            query_ready(t, b);
            if (t > pass && !HD_ATT_JOIN()) return false;
            if (!gate_start(t)) return false;
            if (t > pass && !o_input(st, t - 1, layer, !b)) return false;
            if (!HD_ATT_JOIN() || !scores_start(st, t->pos, layer, b)) return false;
            gate_finish(t);
            if (!HD_ATT_JOIN() || !values_start(st, t->pos, layer, b)) return false;
        }
        if (!HD_ATT_JOIN()) return false;
    }
    if (!o_input(st, end - 1, layer, (n - 1) & 1)) return false;
#ifdef HD_SMALL_STAYS
    HD_DONE_READING(s.small, sizeof *s.small);
#endif
    PROF_TO(PROF_O);
#ifdef HD_TRACE
    float before[HD_HIDDEN];
    memcpy(before, pass->h, sizeof before);
#endif
    matrix_start(layer, M_O);
    jobs_post_all();
    if (!jobs_wait(8 * n)) return false;
#ifdef HD_TRACE
    if (n == 1) {
        for (int i = 0; i < HD_HIDDEN; i++) before[i] = pass->h[i] - before[i];
        hd_trace(6, layer, s.attn, before);
    }
#endif

    matrix_start(layer, M_GATE_UP);
    PROF_TO(PROF_NORM);
    for (HdToken *t = pass; t < end; t++) {
        rmsnorm(t->h, s.norm + N_POST, s.xn, HD_HIDDEN);
        if (!q4_input(&t->in, s.xn, HD_HIDDEN)) return false;
        jobs_post(t + 1 == end);
    }
    due = 0;
    PROF_TO(PROF_ACT);
    for (int b = 0; b < 26; b++)
        for (HdToken *t = pass; t < end; t++) {
            if (!jobs_wait(++due)) return false;
#ifdef HD_TRACE
            if (n == 1 && !b) {
                jobs_wait(52);
                hd_trace(9, layer, s.xn, t->w);
            }
#endif
            float *g = t->w + 64 * b;
            for (int i = 0; i < 64; i++) {
                g[i] *= sigmoid(g[i]);
                if ((i & 15) == 15) jobs_pump();
            }
        }
    PROF_TO(PROF_UP);
    for (int b = 0; b < 26; b++)
        for (HdToken *t = pass; t < end; t++) {
            if (!jobs_wait(++due)) return false;
            float *g = t->w + 64 * b;
            for (int i = 0; i < 64; i++) g[i] *= g[HD_INTER + i];
        }
    PROF_TO(PROF_DOWN);
#ifdef HD_TRACE
    memcpy(before, pass->h, sizeof before);
#endif
    matrix_start(layer, M_DOWN);
    for (HdToken *t = pass; t < end; t++) {
        /* 1,664 columns padded to 1,792 = slices of 512, 512 and 768 */
        for (int i = HD_INTER; i < HD_INTER + 128; i++) t->down.act[i] = 0.0f;
        if (!q4_input(&t->in, t->down.act, 512)) return false;
        if (n == 1) jobs_post(false);          /* its first band needs the first slice only */
        if (!q4_input(&t->down.in2[0], t->down.act + 512, 512)) return false;
        if (n == 1) jobs_post(false);
        if (!q4_input(&t->down.in2[1], t->down.act + 1024, 768)) return false;
        if (n == 1 || t + 1 == end) jobs_post_all();
        else jobs_post(false);
    }
    if (!jobs_wait(24 * n)) return false;
#ifdef HD_TRACE
    if (n == 1) {
        for (int i = 0; i < HD_HIDDEN; i++) before[i] = pass->h[i] - before[i];
        hd_trace(10, layer, pass->down.act, before);
    }
#endif
    return true;
}

/* As many tokens as `room` allows, all from one document. Returns how many, or -1. */
static int pass_run(HdState *st, const int *tokens, int n, HdToken *work, int room)
{
    if (st->failed) return -1;
    if (st->pos > 0 && st->prev == HD_EOD) {
        st->pos = 0;
        st->prev = st->prev2 = -1;
    }
    pass = work;
    pass_n = 0;
    jobs_failed = false;
    while ((int)pass_n < n && (int)pass_n < room) {
        const int token = tokens[pass_n];
        if (st->pos >= HD_MAX_TOKENS || token < 0 || token >= HD_VOCAB) return -1;
        HdToken *t = &work[pass_n++];
        memset(t, 0, sizeof *t);
        t->token = token;
        t->pos = st->pos++;
        t->prev = st->prev;
        t->prev2 = st->prev2;
        st->prev2 = st->prev;
        st->prev = token;
        embed(st, token, t->h);
        rope_angles(t);
        if (token == HD_EOD) break;
    }
    for (int layer = 0; layer < HD_LAYERS; layer++)
        if (!layer_run(st, layer)) { st->failed = 1; return -1; }
    return pass_n;
}

#ifndef HD_STREAM
void hd_work_free(void) {}
#endif

static int pass_output(HdState *st, float *logits)
{
    rmsnorm(pass[pass_n - 1].h, hd_need(HD_B_NORM, HD_HIDDEN * 4), s.xn, HD_HIDDEN);
    if (pass != &single) hd_work_free();
    HD_BUS_FREE();
    return head_logits(st, s.xn, logits);
}

int hd_step(HdState *st, int token, float *logits)
{
    if (pass_run(st, &token, 1, &single, 1) < 0) return -1;
    return logits == HD_NO_OUTPUT ? 0 : pass_output(st, logits);
}

int hd_prompt(HdState *st, const int *tokens, int n, void *work, int room, bool output)
{
    while (n > 0) {
#ifdef HD_PASS
        HD_PASS(output && n <= room);
#endif
        const int did = pass_run(st, tokens, n, work, room);
        if (did < 0) return -1;
        tokens += did;
        n -= did;
    }
    if (output) return pass_output(st, NULL);
    hd_work_free();
    return 0;
}
