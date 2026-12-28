/* This post-audit uses only the existing RDRAM leases. No card access
 * and no PI operations. Exercise the full-range extensions separately. */
static bool edge_audit(void)
{
    unsigned raw_bad = 0, sum_bad = 0, score_bad = 0;
    int8_t *w = cached(landing[0]);
    float *scales = cached(landing[0]+CODES);
    int16_t *act = cached(ACT);
    for (unsigned k = 0; k < COLS; k++) act[k] = edge_act(k);
    for (unsigned r = 0; r < ROWS; r++) {
        scales[r] = 1.0f;
        for (unsigned g = 0; g < GROUPS; g++)
            for (unsigned k = 0; k < GROUP; k++)
                w[(g*ROWS+r)*GROUP+k] = edge_code(g,r,k);
    }
    data_cache_hit_writeback(w, BAND);
    pi_queue quiet = {.next = PIPE_WIRES};
    band_span timing = {0};
    const volatile int32_t *got = (const volatile int32_t *)unc(RAW);
    arm = 'r';
    rspq_syncpoint_t fence = submit(0, &timing);
    join_w(&quiet, fence, 0, &timing);
    for (unsigned g = 0; g < GROUPS; g++)
        for (unsigned r = 0; r < ROWS; r++)
            raw_bad += got[g*ROWS+r] != edge_dot(g,r)*256;
    seed(RAW, NULL, RAW_BYTES);
    arm = 't';
    fence = submit(0, &timing);
    join_w(&quiet, fence, 0, &timing);
    score_state state = {-FLT_MAX, 0};
    finish(&quiet, &state, 0, &timing);
    const float *out = cached(SCORE);
    for (unsigned r = 0; r < ROWS; r++) {
        int32_t sum = edge_sum(r);
        float want = (float)sum * ACT_SCALE;
        sum_bad += got[r] != sum;
        score_bad += memcmp(&want, out+r, sizeof(want)) != 0;
    }
    check proof = {0};
    guard_check(&proof);
    unsigned ok = !(raw_bad | sum_bad | score_bad | proof.guard_bad | state.winner);
    debugf("HVS,EDGE,raw=2048,sums=128,scores=128,tie=%u,raw_bad=%u,sum_bad=%u,score_bad=%u,guard_bad=%u,ok=%u\n",
           state.winner,raw_bad,sum_bad,score_bad,proof.guard_bad,ok);
    return ok;
}

// sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.259
