/* Four independent chains. Each expert still visits its own columns in order. */
static __attribute__((noinline)) void scores_interleaved(void)
{
    for (unsigned e = 0; e < EXPERTS; e += 4) {
        const uint8_t *w0 = router_weights[e], *w1 = router_weights[e+1];
        const uint8_t *w2 = router_weights[e+2], *w3 = router_weights[e+3];
        float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
        for (unsigned i = 0; i < D; ++i) {
            const float x = normalized[i];
            a += x*load_be(w0+4*i);
            b += x*load_be(w1+4*i);
            c += x*load_be(w2+4*i);
            d += x*load_be(w3+4*i);
        }
        logits[e] = a;
        logits[e+1] = b;
        logits[e+2] = c;
        logits[e+3] = d;
    }
}

static __attribute__((noinline)) void select_exact(unsigned k)
{
    for (unsigned r = 0; r < k; ++r) {
        unsigned best = 0;
        for (unsigned e = 1; e < EXPERTS; ++e)
            if (logits[e] > logits[best])
                best = e;
        result.rank[r] = best;
        result.chosen[r] = logits[best];
        logits[best] = -INFINITY;
    }
}

static __attribute__((noinline)) void probabilities(void)
{
    for (unsigned r = 0; r < POST; ++r)
        result.prob[r] = result.chosen[r];
    softmax(result.prob,POST);
}

typedef struct { unsigned norm, scores, rank, prob; } errors;

static errors verify(unsigned k, bool post)
{
    errors bad = {0};
    for (unsigned i = 0; i < D; ++i)
        bad.norm += bits(normalized[i]) != bits(want_norm[i]);
    uint32_t chosen = 0;
    for (unsigned r = 0; r < k; ++r) {
        const unsigned id = result.rank[r];
        bad.rank += id != want_rank[r];
        bad.scores += bits(result.chosen[r]) != bits(want_score[want_rank[r]]);
        if (id < EXPERTS)
            chosen |= UINT32_C(1)<<id;
    }
    for (unsigned e = 0; e < EXPERTS; ++e)
        if (!(chosen & (UINT32_C(1)<<e)))
            bad.scores += bits(logits[e]) != bits(want_score[e]);
    if (post) {
        float p[POST];
        for (unsigned r = 0; r < POST; ++r)
            p[r] = want_score[want_rank[r]];
        softmax(p,POST);
        for (unsigned r = 0; r < POST; ++r)
            bad.prob += bits(p[r]) != bits(result.prob[r]);
    }
    return bad;
}
