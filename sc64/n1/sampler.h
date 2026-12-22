/* sampler.h: next-token choice for N1. Include after n1.h (it uses n1_exp).
 * C99, no malloc, no libm, no double, no byte-order tricks. float32 + - * / only.
 * Build host and console with -ffp-contract=off and without fast-math, as n1.h already requires.
 *
 * Order: repetition penalty, keep the top_k, softmax at temp, top_p inside that list, draw with xorshift32.
 * Penalty: CTRL (arXiv 1909.05858), sign-aware as in Hugging Face transformers. top_p: arXiv 1904.09751.
 *
 * Console call in demo.c run() (n = prompt length; only generated tokens are penalized):
 *   t = n1_step(n1_st, i < n ? prompts[q].ids[i] : t, y);
 *   if (i >= n - 1) t = n1_sample(y, n1_st->ids + n, i - n + 1, &samp);
 * Reset samp (rng = seed) at the start of each prompt. */
#ifndef N1_SAMPLER_H
#define N1_SAMPLER_H
#ifndef N1_H
#error "include n1.h before sampler.h"
#endif
enum { N1_VOCAB = 2048, N1_TOPK_MAX = 40 };

typedef struct {
    float temp;      /* <= 0: plain greedy, same choice as n1_step; the other fields are ignored */
    float rep;       /* divide (positive) or multiply (negative) the logit of each token in hist; 1 = off */
    float top_p;     /* nucleus mass inside the top_k list; 1 = off */
    int top_k;       /* 1..40; other values mean 40. 1 = best token after the penalty, no draw */
    uint32_t rng;    /* seed; advances by one xorshift32 step per draw. 0 is replaced */
} n1_samp;

/* y: 2048 logits, may be modified. hist[0..n-1]: tokens to penalize (order and duplicates do not matter).
 * Returns the token id. Equal values go to the lowest id. */
static int n1_sample(float *y, const int16_t *hist, int n, n1_samp *s) {
    if (!(s->temp > 0.f)) { int b = 0; for (int i = 1; i < N1_VOCAB; i++) if (y[i] > y[b]) b = i; return b; }
    if (s->rep != 1.f) {
        uint32_t seen[N1_VOCAB / 32] = { 0 };                 /* penalize each token once */
        for (int j = 0; j < n; j++) {
            int t = hist[j]; if (t < 0 || t >= N1_VOCAB || (seen[t >> 5] >> (t & 31) & 1u)) continue;
            seen[t >> 5] |= 1u << (t & 31); y[t] = y[t] > 0.f ? y[t] / s->rep : y[t] * s->rep;
        }
    }
    int k = s->top_k > 0 && s->top_k < N1_TOPK_MAX ? s->top_k : N1_TOPK_MAX, m = 0, id[N1_TOPK_MAX];
    float v[N1_TOPK_MAX], w[N1_TOPK_MAX];
    for (int i = 0; i < N1_VOCAB; i++) {                      /* sorted insert; ids ascend, so ties keep the lowest */
        float x = y[i];
        if (m == k && !(x > v[k - 1])) continue;
        int j = m < k ? m++ : k - 1;
        for (; j > 0 && x > v[j - 1]; j--) { v[j] = v[j - 1]; id[j] = id[j - 1]; }
        v[j] = x; id[j] = i;
    }
    if (k == 1) return id[0];
    float total = 0.f;
    for (int i = 0; i < m; i++) { w[i] = n1_exp((v[i] - v[0]) / s->temp); total += w[i]; }
    if (s->top_p < 1.f) {                                     /* smallest prefix holding top_p of the mass */
        float need = s->top_p * total, c = 0.f; int i = 0;
        while (i < m) { c += w[i++]; if (c >= need) break; }
        m = i; total = c;
    }
    uint32_t x = s->rng ? s->rng : 0x2545F491u;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5; s->rng = x;
    /* multiply scrambles small seeds (1, 2, 3 would otherwise draw near 0); top 24 bits give [0,1) exactly */
    float r = (float)((x * 0x9E3779B1u) >> 8) * 0x1p-24f * total, c = 0.f;
    for (int i = 0; i < m - 1; i++) { c += w[i]; if (r < c) return id[i]; }
    return id[m - 1];
}
#endif
