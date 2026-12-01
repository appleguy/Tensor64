#include "sampler_v0.h"
#include <limits.h>
#include <string.h>

_Static_assert(sizeof(sampler_v0) <= 4096, "sampler state exceeds 4 KiB");

int sampler_v0_init(sampler_v0 *s, const sampler_v0_config *c) {
    if (!s || !c || (c->flags & ~7u) || c->window > 64 ||
        (c->ngram && c->ngram != 3 && c->ngram != 4) || c->k > 40 ||
        c->penalty_q6 < 0) return 0;
    memset(s, 0, sizeof(*s));
    s->config = *c;
    s->rng = c->seed ? c->seed : UINT32_C(0x6d2b79f5);
    return 1;
}

int sampler_v0_set_score_units(sampler_v0 *s, int32_t penalty_q6, uint16_t temperature_q6) {
    if (!s || penalty_q6 < 0) return 0;
    s->config.penalty_q6 = penalty_q6;
    s->config.temperature_q6 = temperature_q6;
    return 1;
}

int sampler_v0_observe(sampler_v0 *s, uint32_t token) {
    if (!s || token >= SAMPLER_V0_MAX_VOCAB) return 0;
    unsigned w = s->config.window;
    if (!w) return 1;
    if (s->count == w) {
        for (unsigned i = 1; i < w; ++i) s->history[i - 1] = s->history[i];
        --s->count;
    }
    s->history[s->count++] = (uint16_t)token;
    return 1;
}

/* This is the current head_argmax.c loop, including first-ID tie handling. */
static uint32_t greedy(const int32_t *scores, unsigned count) {
    if (!scores || !count) return SAMPLER_V0_ERROR;
    uint32_t best_id = 0;
    int32_t best = scores[0];
    for (unsigned i = 1; i < count; ++i) {
        if (scores[i] > best) { best = scores[i]; best_id = i; }
    }
    return best_id;
}

static unsigned tuple_hash(const uint16_t *p, unsigned prefix) {
    uint32_t h = 0;
    for (unsigned j = 0; j < prefix; ++j)
        h = (h << 5) ^ (h >> 2) ^ p[j];
    return h & (SAMPLER_V0_HASH - 1u);
}

/* Build a collision-safe multimap: every complete ngram has one slot.
 * Equal prefixes may have several successor tokens. Compare full prefixes;
 * a hash match alone must never ban a token. Rebuild drops expired ngrams.
 */
static unsigned prepare(sampler_v0 *s, int repetition, unsigned n) {
    unsigned used = 0, count = s->count;
    for (unsigned i = 0; i < count; ++i) {
        uint16_t token = s->history[i];
        unsigned j = 0;
        while (j < used && s->adjusted[j].token < token) ++j;
        if (j < used && s->adjusted[j].token == token) continue;
        for (unsigned k = used; k > j; --k) s->adjusted[k] = s->adjusted[k - 1];
        s->adjusted[j].token = token;
        s->adjusted[j].flags = repetition ? 1u : 0u;
        ++used;
    }
    if (!n || count < n) return used;
    memset(s->slots, 0, sizeof(s->slots));
    unsigned prefix = n - 1;
    for (unsigned i = 0; i + n <= count; ++i) {
        unsigned h = tuple_hash(s->history + i, prefix);
        while (s->slots[h]) h = (h + 1u) & (SAMPLER_V0_HASH - 1u);
        s->slots[h] = (uint16_t)(i + 1u);
    }
    const uint16_t *tail = s->history + count - prefix;
    unsigned h = tuple_hash(tail, prefix);
    while (s->slots[h]) {
        unsigned i = s->slots[h] - 1u, j = 0;
        while (j < prefix && s->history[i + j] == tail[j]) ++j;
        if (j == prefix) {
            uint16_t token = s->history[i + prefix];
            for (unsigned a = 0; a < used; ++a)
                if (s->adjusted[a].token == token) { s->adjusted[a].flags |= 2u; break; }
        }
        h = (h + 1u) & (SAMPLER_V0_HASH - 1u);
    }
    return used;
}

static int better(sampler_v0_candidate a, sampler_v0_candidate b) {
    return a.score > b.score || (a.score == b.score && a.token < b.token);
}

/* Heap root is worst; stable score/ID ordering preserves greedy k=1. */
static void heap_add(sampler_v0 *s, unsigned *size, unsigned k,
                     sampler_v0_candidate value) {
    unsigned i;
    if (*size < k) {
        i = (*size)++;
        while (i) {
            unsigned parent = (i - 1u) >> 1;
            if (!better(s->heap[parent], value)) break;
            s->heap[i] = s->heap[parent];
            i = parent;
        }
        s->heap[i] = value;
        return;
    }
    if (!better(value, s->heap[0])) return;
    i = 0;
    while (2u * i + 1u < k) {
        unsigned child = 2u * i + 1u;
        if (child + 1u < k && better(s->heap[child], s->heap[child + 1u])) ++child;
        if (!better(value, s->heap[child])) break;
        s->heap[i] = s->heap[child];
        i = child;
    }
    s->heap[i] = value;
}

/* Q16 exp(-delta/T), using a 16-entry exp2 fraction table.
 * 369/256 approximates log2(e); range checks keep every product in uint32.
 * LUT rounding + Q4 exponent truncation are part of this v0 ABI.
 */
static uint32_t weight(uint32_t delta, uint32_t temperature) {
    static const uint32_t lut[16] = {
        65536, 62757, 60097, 57549, 55109, 52773, 50535, 48393,
        46341, 44376, 42495, 40693, 38968, 37316, 35734, 34219
    };
    if (delta >= temperature * 16u) return 0;
    uint32_t q = ((delta * 369u) / temperature) >> 4;
    if ((q >> 4) > 16u) return 0;
    return lut[q & 15u] >> (q >> 4);
}

uint32_t sampler_v0_select(sampler_v0 *s, const int32_t *scores, unsigned vocab) {
    if (!s || !scores || !vocab || vocab > SAMPLER_V0_MAX_VOCAB) return SAMPLER_V0_ERROR;
    const sampler_v0_config *c = &s->config;
    int repetition = (c->flags & SAMPLER_V0_REPETITION) && c->penalty_q6 && s->count;
    unsigned n = (c->flags & SAMPLER_V0_NGRAM) ? c->ngram : 0;
    if (s->count < n) n = 0;
    unsigned k = (c->flags & SAMPLER_V0_TOPK) && c->temperature_q6 ? c->k : 0;
    if (!repetition && !n && !k) return greedy(scores, vocab);
    unsigned used = (repetition || n) ? prepare(s, repetition, n) : 0;
    unsigned a = 0, size = 0;
    sampler_v0_candidate best = {INT32_MIN, SAMPLER_V0_ERROR};
    for (unsigned token = 0; token < vocab; ++token) {
        unsigned flags = 0;
        if (a < used && s->adjusted[a].token == token) flags = s->adjusted[a++].flags;
        if (flags & 2u) continue;
        int32_t score = scores[token];
        if (flags & 1u) {
            score = score < INT32_MIN + c->penalty_q6 ? INT32_MIN : score - c->penalty_q6;
        }
        sampler_v0_candidate value = {score, token};
        if (k) heap_add(s, &size, k, value);
        else if (better(value, best)) best = value;
    }
    if (!k) return best.token;
    if (!size) return SAMPLER_V0_ERROR;
    best = s->heap[0];
    for (unsigned i = 1; i < size; ++i) if (better(s->heap[i], best)) best = s->heap[i];
    if (size == 1) return best.token;
    uint32_t total = 0;
    for (unsigned i = 0; i < size; ++i) {
        /* unsigned subtraction gives exact nonnegative delta up to UINT32_MAX */
        uint32_t delta = (uint32_t)best.score - (uint32_t)s->heap[i].score;
        s->weights[i] = weight(delta, c->temperature_q6);
        total += s->weights[i];
    }
    uint32_t x = s->rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s->rng = x;
    /* Bounded multiply-high mapping, no rejection loop. Bias < 1/2^32
     * per integer bucket for uniform 32-bit input (xorshift excludes zero).
     */
    uint32_t draw = (uint32_t)(((uint64_t)x * total) >> 32);
    for (unsigned i = 0; i < size; ++i) {
        if (draw < s->weights[i]) return s->heap[i].token;
        draw -= s->weights[i];
    }
    return SAMPLER_V0_ERROR; /* unreachable: total >= weight(best) == 65536 */
}
