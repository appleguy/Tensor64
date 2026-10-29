/* HOST-only certified skipping, ABI n7-q6-v1. See ABI_AND_BOUNDS.md.
 * The baseline is the UNMODIFIED pinned vendor/head_argmax.c.
 * Offline metadata and dimensions are validated by harness.py before use.
 */
#include "vendor/t64_kernels.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <fenv.h>

enum { RANK = 128, GROUPS = 2 };
typedef struct {
    uint64_t scanned_blocks, skipped_blocks, scanned_rows, fallback_blocks;
    uint64_t bound_macs, bound_floors, row_macs, row_floors;
    int64_t best_score;
    uint64_t first_block;
} n7_stats;

static int64_t floor512(int64_t n) {
    return n >= 0 ? n / 512 : -((-n + 511) / 512);
}

static int32_t row_score(const t64_mat *m, const int16_t *q, unsigned r) {
    int64_t acc = 0;
    for (unsigned g = 0; g < GROUPS; ++g) {
        int32_t dot = 0;
        for (unsigned j = 0; j < 64; ++j)
            dot += t64_mat_get_code(m, r, 64*g+j) * (int32_t)q[64*g+j];
        acc += floor512((int64_t)dot * t64_mat_get_scale_q15(m, r, g));
    }
    /* ABI range proof makes this representable. */
    return (int32_t)acc;
}

/* scheme 0: [lo_0..lo_127, hi_0..hi_127], 1024 bytes/block.
 * scheme 1: [center_0..center_127, L1radius_g0,g1,0,0], 528 bytes/block.
 * Effective weights are code * Q15, not float dequantized weights.
 */
void n7_bounds(const int16_t *q, const int32_t *meta, unsigned blocks,
               int scheme, int64_t *upper) {
    int32_t qmax[GROUPS] = {0,0};
    if (scheme == 1) {
        for (unsigned c = 0; c < RANK; ++c) {
            int32_t a = q[c] < 0 ? -(int32_t)q[c] : q[c];
            if (a > qmax[c/64]) qmax[c/64] = a;
        }
    }
    unsigned stride = scheme == 0 ? 256 : 132;
    for (unsigned b = 0; b < blocks; ++b) {
        const int32_t *p = meta + (size_t)b*stride;
        int64_t u = 0;
        for (unsigned g = 0; g < GROUPS; ++g) {
            int64_t t = 0;
            for (unsigned j = 0; j < 64; ++j) {
                unsigned c = 64*g+j;
                int32_t w = scheme == 0 ? p[c + (q[c] >= 0 ? 128 : 0)] : p[c];
                t += (int64_t)w * q[c];
            }
            if (scheme == 1) t += (int64_t)p[128+g]*qmax[g];
            u += floor512(t);
        }
        upper[b] = u;
    }
}

static int cannot_win(int64_t upper, unsigned min_id, int64_t best, unsigned best_id) {
    return upper < best || (upper == best && min_id > best_id);
}

int n7_skip(const t64_mat *m, const t64_quant *q, const int32_t *meta,
            unsigned vocab, unsigned block_rows, int scheme, int first_override,
            int force_fallback, int64_t *upper, uint8_t *skipped, n7_stats *st) {
    if (!vocab || m->rows < vocab || m->cols != RANK || !block_rows || block_rows % 8 ||
        (scheme != 0 && scheme != 1) || fegetround() != FE_TONEAREST) return -1;
    for (unsigned c = 0; c < RANK; ++c) if (q->act[c] < -8191 || q->act[c] > 8191) return -2;
    unsigned nb = (vocab + block_rows - 1)/block_rows;
    if (first_override >= (int)nb) return -3;
    memset(st, 0, sizeof(*st));
    memset(skipped, 0, nb);
    n7_bounds(q->act, meta, nb, scheme, upper);
    st->bound_macs = (uint64_t)nb * (RANK + (scheme == 1 ? GROUPS : 0));
    st->bound_floors = (uint64_t)nb*GROUPS;
    unsigned first = 0;
    for (unsigned b = 1; b < nb; ++b) if (upper[b] > upper[first]) first = b;
    if (first_override >= 0) first = (unsigned)first_override;
    st->first_block = first;
    int64_t best = INT64_MIN;
    unsigned best_id = UINT_MAX;
    /* First evaluate the largest upper bound, then original token-block order.
     * No vocabulary reordering or stored permutation. */
    for (unsigned it = 0; it < nb; ++it) {
        unsigned b = it == 0 ? first : (it-1 < first ? it-1 : it);
        unsigned start = b*block_rows, end = start+block_rows;
        if (end > vocab) end = vocab;
        if (it && !force_fallback && cannot_win(upper[b], start, best, best_id)) {
            skipped[b] = 1; st->skipped_blocks++; continue;
        }
        st->scanned_blocks++;
        if (it && force_fallback) st->fallback_blocks++;
        for (unsigned r = start; r < end; ++r) {
            int32_t v = row_score(m, q->act, r);
            if (v > best || (v == best && r < best_id)) { best = v; best_id = r; }
        }
        st->scanned_rows += end-start;
    }
    st->row_macs = st->scanned_rows*RANK;
    st->row_floors = st->scanned_rows*GROUPS;
    st->best_score = best;
    return (int)best_id;
}

/* Full factorized head from the same hidden vector: quantize h, A, requantize
 * the rank vector, then B full-scan or B bound+scan. No normalization/trunk. */
int n7_complete(const t64_mat *a, const t64_mat *b, const float *hidden,
                const int32_t *meta, unsigned vocab, unsigned block_rows,
                int scheme, int full, int64_t *upper, uint8_t *skipped, n7_stats *st) {
    if (a->cols != 512 || a->rows != RANK || b->cols != RANK) return -1;
    int16_t ha[512], ra[RANK];
    int32_t hs[8], rs[2];
    float rank[RANK];
    t64_quant hq = {ha,hs,0,512}, rq = {ra,rs,0,RANK};
    if (!t64_quantize_act(hidden,512,&hq) || !t64_gemv_i4_f32(a,&hq,rank) ||
        !t64_quantize_act(rank,RANK,&rq)) return -2;
    if (full) return t64_head_argmax(b,&rq,NULL,vocab);
    return n7_skip(b,&rq,meta,vocab,block_rows,scheme,-1,0,upper,skipped,st);
}
