#include "sampler_v0.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

static uint32_t random32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *state = x;
}

/* Independent transcription of the actual t64_argmax_q6 reference. */
static uint32_t t64_argmax_q6(const int32_t *scores, unsigned count) {
    if (scores == NULL || count == 0) return UINT32_MAX;
    uint32_t best_id = 0;
    int32_t best = scores[0];
    for (unsigned i = 1; i < count; i++) {
        if (scores[i] > best) { best = scores[i]; best_id = i; }
    }
    return best_id;
}

static sampler_v0_config config(uint32_t flags) {
    sampler_v0_config c = {0};
    c.flags = flags; c.seed = 1; c.window = 64; c.ngram = 3;
    c.k = 40; c.temperature_q6 = 45; c.penalty_q6 = 64;
    return c;
}

static int32_t scores[16384], saved[16384];

static void disabled(void) {
    sampler_v0 s;
    sampler_v0_config c = config(0);
    assert(sampler_v0_init(&s, &c));
    uint32_t rng = 7;
    for (unsigned v = 8192; v <= 16384; v *= 2) {
        for (unsigned trial = 0; trial < 1000; ++trial) {
            for (unsigned i = 0; i < v; ++i) {
                uint32_t bits = random32(&rng);
                memcpy(&scores[i], &bits, sizeof(bits));
            }
            /* Exercise ties and retained history even with all flags off. */
            scores[trial % v] = INT32_MAX;
            scores[(trial + 19) % v] = INT32_MAX;
            assert(sampler_v0_select(&s, scores, v) == t64_argmax_q6(scores, v));
            assert(sampler_v0_observe(&s, trial % v));
        }
    }
    assert(sampler_v0_select(&s, NULL, 1) == UINT32_MAX);
    assert(sampler_v0_select(&s, scores, 0) == UINT32_MAX);
    assert(sampler_v0_select(&s, scores, 16385) == UINT32_MAX);
    for (unsigned i = 0; i < 8; ++i) scores[i] = INT32_MIN;
    assert(sampler_v0_select(&s, scores, 8) == 0);
    c = config(7); c.penalty_q6 = 0; c.ngram = 0; c.k = 0;
    assert(sampler_v0_init(&s, &c));
    assert(sampler_v0_select(&s, scores, 8) == 0);
    c = config(SAMPLER_V0_TOPK); c.temperature_q6 = 0;
    assert(sampler_v0_init(&s, &c));
    assert(sampler_v0_select(&s, scores, 8) == 0);
}

static void hand_cases(void) {
    sampler_v0 s;
    sampler_v0_config c = config(SAMPLER_V0_REPETITION);
    c.penalty_q6 = 25;
    assert(sampler_v0_init(&s, &c));
    assert(sampler_v0_observe(&s, 0)); assert(sampler_v0_observe(&s, 0));
    int32_t p[] = {100, 80, -10};
    assert(sampler_v0_select(&s, p, 3) == 1); /* 100-25=75; once per token ID */
    p[0] = -10; p[1] = -20;
    assert(sampler_v0_select(&s, p, 2) == 1); /* negative gets less likely */
    c.penalty_q6 = INT32_MAX;
    assert(sampler_v0_init(&s, &c)); assert(sampler_v0_observe(&s, 0));
    p[0] = INT32_MIN + 1; p[1] = INT32_MIN;
    assert(sampler_v0_select(&s, p, 2) == 0); /* saturates; first-ID tie */
    for (unsigned n = 3; n <= 4; ++n) {
        c = config(SAMPLER_V0_NGRAM); c.ngram = (uint8_t)n;
        assert(sampler_v0_init(&s, &c));
        unsigned history[] = {0, 1, 2, 3, 0, 1, 2};
        unsigned count = n == 3 ? 6 : 7;
        for (unsigned i = 0; i < count; ++i) assert(sampler_v0_observe(&s, history[i]));
        int32_t q[] = {0, 1, 100, 90, 80};
        /* trigram prefix 0,1 bans 2; fourgram prefix 0,1,2 bans 3 */
        assert(sampler_v0_select(&s, q, 5) == (n == 3 ? 3u : 2u));
    }
    c = config(SAMPLER_V0_NGRAM);
    assert(sampler_v0_init(&s, &c));
    for (unsigned i = 0; i < 3; ++i) assert(sampler_v0_observe(&s, 0));
    assert(sampler_v0_select(&s, p, 1) == UINT32_MAX); /* all banned */
    c = config(SAMPLER_V0_TOPK); c.k = 2;
    assert(sampler_v0_init(&s, &c));
    int32_t equal[] = {0, 0};
    assert(sampler_v0_select(&s, equal, 2) == 1); /* x=270369, draw=8; root ID=1 */
    c.k = 1;
    assert(sampler_v0_init(&s, &c));
    assert(sampler_v0_select(&s, equal, 2) == 0);
    c.k = 40;
    assert(sampler_v0_init(&s, &c));
    int32_t extreme[] = {INT32_MIN, INT32_MAX};
    assert(sampler_v0_select(&s, extreme, 2) == 1);
    c.k = 2; c.temperature_q6 = 1;
    assert(sampler_v0_init(&s, &c));
    int32_t thermal[] = {0, -20};
    assert(sampler_v0_select(&s, thermal, 2) == 0); /* cold: second weight rounds to zero */
    c.temperature_q6 = UINT16_MAX;
    assert(sampler_v0_init(&s, &c));
    assert(sampler_v0_select(&s, thermal, 2) == 1); /* hot: nearly equal, same seed */
    assert(sampler_v0_observe(&s, 0));
    assert(sampler_v0_set_score_units(&s, 50, 1));
    assert(s.count == 1 && s.history[0] == 0);
    assert(sampler_v0_select(&s, thermal, 2) == 0);
    assert(!sampler_v0_set_score_units(&s, -1, 1));
    assert(s.config.penalty_q6 == 50);
    c.window = 2; c.flags = SAMPLER_V0_REPETITION; c.penalty_q6 = 25;
    assert(sampler_v0_init(&s, &c));
    assert(sampler_v0_observe(&s, 0)); assert(sampler_v0_observe(&s, 1));
    assert(sampler_v0_observe(&s, 2));
    assert(s.count == 2 && s.history[0] == 1 && s.history[1] == 2);
    p[0] = 100; p[1] = 110; p[2] = 0;
    assert(sampler_v0_select(&s, p, 3) == 0); /* expired ID 0 no longer penalized */
}

/* Slow, hash-free oracle for penalties/bans, including rolling expiry. */
static uint32_t oracle(const sampler_v0 *s, const int32_t *q, unsigned v) {
    uint32_t best = UINT32_MAX;
    int64_t best_score = INT64_MIN;
    for (unsigned t = 0; t < v; ++t) {
        int seen = 0, banned = 0;
        unsigned n = s->config.ngram, count = s->count;
        for (unsigned i = 0; i < count; ++i) seen |= s->history[i] == t;
        if ((s->config.flags & SAMPLER_V0_NGRAM) && n && count >= n) {
            for (unsigned i = 0; i + n <= count; ++i) {
                unsigned j = 0;
                while (j < n - 1 && s->history[i + j] == s->history[count - n + 1 + j]) ++j;
                if (j == n - 1 && s->history[i + n - 1] == t) banned = 1;
            }
        }
        if (banned) continue;
        int64_t score = q[t];
        if (seen && (s->config.flags & SAMPLER_V0_REPETITION)) score -= s->config.penalty_q6;
        if (score < INT32_MIN) score = INT32_MIN;
        if (score > best_score) { best_score = score; best = t; }
    }
    return best;
}

static void randomized_oracle(void) {
    uint32_t rng = 123;
    for (unsigned n = 3; n <= 4; ++n) {
        for (unsigned flags = 1; flags <= 3; ++flags) {
            sampler_v0 s;
            sampler_v0_config c = config(flags); c.ngram = (uint8_t)n;
            assert(sampler_v0_init(&s, &c));
            for (unsigned step = 0; step < 1000; ++step) {
                unsigned v = 1 + random32(&rng) % 64;
                for (unsigned i = 0; i < v; ++i) scores[i] = (int32_t)(random32(&rng) % 400) - 200;
                assert(sampler_v0_select(&s, scores, v) == oracle(&s, scores, v));
                assert(sampler_v0_observe(&s, random32(&rng) % 16));
            }
        }
    }
    /* Force worst linear-probe cluster: all prefixes of zeros hash to zero. */
    sampler_v0 s;
    sampler_v0_config c = config(SAMPLER_V0_NGRAM);
    assert(sampler_v0_init(&s, &c));
    for (unsigned i = 0; i < 64; ++i) assert(sampler_v0_observe(&s, 0));
    int32_t q[] = {100, 1};
    assert(sampler_v0_select(&s, q, 2) == 1);
}

static void topk_and_seed(void) {
    uint32_t rng = 31;
    for (unsigned k = 1; k <= 40; ++k) {
        sampler_v0 a, b;
        sampler_v0_config c = config(SAMPLER_V0_TOPK); c.k = (uint8_t)k;
        assert(sampler_v0_init(&a, &c)); assert(sampler_v0_init(&b, &c));
        for (unsigned step = 0; step < 100; ++step) {
            for (unsigned i = 0; i < 97; ++i) scores[i] = (int32_t)(random32(&rng) % 101) - 50;
            memcpy(saved, scores, 97 * sizeof(*scores));
            uint32_t token = sampler_v0_select(&a, scores, 97);
            assert(token == sampler_v0_select(&b, scores, 97));
            assert(!memcmp(saved, scores, 97 * sizeof(*scores)));
            unsigned rank = 0;
            for (unsigned i = 0; i < 97; ++i)
                rank += scores[i] > scores[token] || (scores[i] == scores[token] && i < token);
            assert(rank < k);
        }
    }
    sampler_v0 a, b;
    sampler_v0_config c = config(7);
    assert(sampler_v0_init(&a, &c)); assert(sampler_v0_init(&b, &c));
    for (unsigned step = 0; step < 200; ++step) {
        for (unsigned i = 0; i < 64; ++i) scores[i] = (int32_t)(random32(&rng) % 200);
        uint32_t t = sampler_v0_select(&a, scores, 64);
        assert(t == sampler_v0_select(&b, scores, 64));
        assert(t < 64);
        assert(sampler_v0_observe(&a, t)); assert(sampler_v0_observe(&b, t));
    }
    c = config(SAMPLER_V0_TOPK); c.seed = 0;
    assert(sampler_v0_init(&a, &c)); assert(a.rng != 0);
    c.k = 41; assert(!sampler_v0_init(&a, &c));
    c = config(8); assert(!sampler_v0_init(&a, &c));
    c = config(0); c.window = 65; assert(!sampler_v0_init(&a, &c));
    c = config(0); c.ngram = 2; assert(!sampler_v0_init(&a, &c));
    c = config(0); c.penalty_q6 = -1; assert(!sampler_v0_init(&a, &c));
    assert(!sampler_v0_observe(NULL, 0));
    assert(!sampler_v0_observe(&b, 16384));
}

int main(void) {
    assert(sizeof(sampler_v0) <= 4096);
    disabled(); hand_cases(); randomized_oracle(); topk_and_seed();
    printf("PASS: 1000 vectors/vocab disabled equivalence; hand cases; 6000 oracle steps; "
           "4000 top-k/seed cases; combined sequence. state=%zu config=%zu bytes\n",
           sizeof(sampler_v0), sizeof(sampler_v0_config));
    return 0;
}
