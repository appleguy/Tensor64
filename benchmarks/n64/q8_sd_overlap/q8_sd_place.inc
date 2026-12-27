/* Physical timing uses the stock file oracles and no PI during down compute. */
enum { PLACE_DOWN_OFFSET = GATE_BANDS * GATE_BYTES };

typedef struct {
    span time;
    int winner;
} place_band;

#ifdef SDOV_FACTOR
typedef struct {
    unsigned gate_nonzero, up_nonzero, cutoff_negative, gated_nonzero;
    unsigned code_nonzero, scale_nonzero, cutoff_with_up;
} place_upstream;

static place_upstream rsp_place_upstream(unsigned expert, const float logits[BANDS][RSP_ROWS])
{
    place_upstream stats = {0};
    const rsp_gated_input *input = &rsp_down[expert];
    for (unsigned i = 0; i < GATED_ROWS; ++i) {
        unsigned band = i / RSP_ROWS, row = i % RSP_ROWS;
        float gate = logits[band][row], up = logits[band + GATED_UP_BAND][row];
        stats.gate_nonzero += gate != 0.0f;
        stats.up_nonzero += up != 0.0f;
        stats.cutoff_negative += gate < -80.0f;
        stats.gated_nonzero += input->intermediate[i] != 0.0f;
        stats.code_nonzero += input->codes[i / RSP_K][i % RSP_K] != 0;
        stats.cutoff_with_up += gate < -80.0f && up != 0.0f;
    }
    for (unsigned block = 0; block < RSP_DOWN_BLOCKS; ++block)
        stats.scale_nonzero += input->scales[block] != 0.0f;
    return stats;
}
#endif

static unsigned duo_place_prepare(rsp_gated_reference prepared[DUO_BUNDLES],
                                  rsp_gated_reference reference[DUO_BUNDLES]
#ifdef SDOV_FACTOR
                                  , place_upstream upstream[DUO_BUNDLES]
#endif
                                  )
{
    unsigned bad = 0;
    for (unsigned expert = 0; expert < DUO_BUNDLES; ++expert) {
        const duo_bundle *bundle = &bundles[expert];
        float (*logits)[RSP_ROWS] = rsp_logits + expert * BANDS;
        set_guards(bundle->ram, SD_BYTES);
        for (unsigned i = 0; i < SD_BYTES; ++i)
            bundle->ram[i] = bundle->oracle[i];
        MEMORY_BARRIER();
        rsp_select_base_input();
        for (unsigned band = 0, offset = 0; band < GATE_BANDS; ++band) {
            unsigned bytes = band_size(band);
            uint8_t *weights = CachedAddr(bundle->ram + offset);
            data_cache_hit_invalidate(weights, bytes);
            int winner = rsp_consume_clear(weights, rsp_blocks(band), logits[band]);
            if (winner < 0)
                return bad + 1;
            bad += rsp_compare(bundle->oracle + offset, rsp_blocks(band), logits[band], winner, false);
            offset += bytes;
        }
        rsp_gated_prepare(expert, logits);
        bad += rsp_gated_check(expert, logits, &reference[expert]);
#ifdef SDOV_FACTOR
        upstream[expert] = rsp_place_upstream(expert, logits);
#endif
        memcpy(prepared[expert].codes, rsp_down[expert].codes, sizeof(prepared[expert].codes));
        memcpy(prepared[expert].scales, rsp_down[expert].scales, sizeof(prepared[expert].scales));
    }
    return bad;
}

static bool duo_place_measure(const char *name, unsigned alternate,
                              const rsp_gated_reference prepared[DUO_BUNDLES],
                              const rsp_gated_reference reference[DUO_BUNDLES])
{
#ifdef SDOV_FACTOR
    const unsigned swap = 0, code_source = alternate / DUO_BUNDLES;
    const unsigned scale_source = alternate % DUO_BUNDLES;
    rsp_gated_reference mixed;
    rsp_gated_mix(&mixed, &prepared[code_source], &prepared[scale_source]);
#elif defined(SDOV_CROSS)
    const unsigned swap = 0, cross = alternate;
#else
    const unsigned swap = alternate, cross = 0;
#endif
    place_band bands[DUO_BUNDLES][DOWN_BANDS];
    unsigned operand_bad = 0, logit_bad = 0, payload_bad = 0, guard_bad = 0;
    for (unsigned expert = 0; expert < DUO_BUNDLES; ++expert) {
#ifdef SDOV_FACTOR
        rsp_place_upload(expert, &mixed);
#else
        rsp_place_upload(expert ^ swap, &prepared[expert ^ cross]);
#endif
    }
    bool idle_before = pi_idle();
    if (!idle_before) {
        debugf("SDOV,PLACE_END,case=%s,operand_bad=0,logit_bad=0,payload_bad=0,guard_bad=0,pi_idle=0,errors=1\n",
               name);
        return false;
    }

    disable_interrupts();
    for (unsigned expert = 0; expert < DUO_BUNDLES; ++expert) {
        rsp_place_select(expert ^ swap);
        for (unsigned band = 0, offset = PLACE_DOWN_OFFSET; band < DOWN_BANDS; ++band) {
            uint8_t *weights = CachedAddr(bundles[expert].ram + offset);
            float *logits = rsp_logits[expert * BANDS + GATE_BANDS + band];
            place_band *b = &bands[expert][band];
            b->time.start = stamp();
            data_cache_hit_invalidate(weights, DOWN_BYTES);
            b->winner = rsp_consume_clear(weights, RSP_DOWN_BLOCKS, logits);
            b->time.end = stamp();
            offset += DOWN_BYTES;
        }
    }
    enable_interrupts();
    bool idle_after = pi_idle();
    debugf("SDOV,PLACE_CASE,case=%s,swap=%u,bands=24,calls=384\n", name, swap);
#ifdef SDOV_FACTOR
    debugf("SDOV,FACTOR_CASE,case=%s,codes=%c,scales=%c\n", name, 'a' + code_source, 'a' + scale_source);
#elif defined(SDOV_CROSS)
    debugf("SDOV,CROSS_CASE,case=%s,cross=%u\n", name, cross);
#endif
    for (unsigned expert = 0; expert < DUO_BUNDLES; ++expert) {
        const duo_bundle *bundle = &bundles[expert];
        const unsigned slot = expert ^ swap;
#ifdef SDOV_FACTOR
        const rsp_gated_reference *resident = &mixed;
        const int16_t (*codes)[RSP_K] = reference[code_source].codes;
        const float *scales = reference[scale_source].scales;
#else
        const unsigned input = expert ^ cross;
        const rsp_gated_reference *resident = &prepared[input];
        const int16_t (*codes)[RSP_K] = reference[input].codes;
        const float *scales = reference[input].scales;
#endif
        for (unsigned band = 0, offset = PLACE_DOWN_OFFSET; band < DOWN_BANDS; ++band) {
            const place_band *b = &bands[expert][band];
            const float *logits = rsp_logits[expert * BANDS + GATE_BANDS + band];
            unsigned bad = b->winner < 0 ? 1 : rsp_compare_input(bundle->oracle + offset,
                RSP_DOWN_BLOCKS, logits, b->winner, false, codes, scales);
            logit_bad += bad;
            debugf("SDOV,PLACE_BAND,case=%s,expert=%u,band=%u,slot=%u,lo=%lu,hi=%lu,winner=%d,bad=%u"
#ifdef SDOV_FACTOR
                   ",codes=%c,scales=%c"
#elif defined(SDOV_CROSS)
                   ",input=%c"
#endif
                   "\n",
                   name, expert, GATE_BANDS + band, slot, (unsigned long)b->time.start,
                   (unsigned long)b->time.end, b->winner, bad
#ifdef SDOV_FACTOR
                   , 'a' + code_source, 'a' + scale_source
#elif defined(SDOV_CROSS)
                   , 'a' + input
#endif
                   );
            offset += DOWN_BYTES;
        }
        operand_bad += rsp_place_check(slot, resident);
        for (unsigned i = 0; i < SD_BYTES; ++i)
            payload_bad += bundle->ram[i] != bundle->oracle[i];
        guard_bad += guard_errors(bundle->ram, SD_BYTES);
    }
    unsigned errors = operand_bad + logit_bad + payload_bad + guard_bad + !idle_after;
    debugf("SDOV,PLACE_END,case=%s,operand_bad=%u,logit_bad=%u,payload_bad=%u,guard_bad=%u,pi_idle=%d,errors=%u\n",
           name, operand_bad, logit_bad, payload_bad, guard_bad, idle_after, errors);
    return errors == 0;
}

#ifdef SDOV_CROSS
static void duo_cross_classes(const rsp_gated_reference reference[DUO_BUNDLES])
{
    for (unsigned expert = 0; expert < DUO_BUNDLES; ++expert) {
#ifdef SDOV_FACTOR
        for (unsigned combination = 0; combination < DUO_BUNDLES * DUO_BUNDLES; ++combination) {
            unsigned code_source = combination / DUO_BUNDLES, scale_source = combination % DUO_BUNDLES;
#else
        for (unsigned input = 0; input < DUO_BUNDLES; ++input) {
            unsigned code_source = input, scale_source = input;
#endif
            const int16_t (*codes)[RSP_K] = reference[code_source].codes;
            const float *scales = reference[scale_source].scales;
            unsigned code_zero = 0, scale_zero = 0, scale_pow2 = 0;
            rsp_cross_stats stats = {0};
            for (unsigned b = 0; b < RSP_DOWN_BLOCKS; ++b) {
                scale_zero += scales[b] == 0.0f;
                scale_pow2 += rsp_normal_power_two(scales[b]);
                for (unsigned k = 0; k < RSP_K; ++k)
                    code_zero += codes[b][k] == 0;
            }
            for (unsigned offset = PLACE_DOWN_OFFSET; offset < SD_BYTES; offset += DOWN_BYTES)
                rsp_compare_count(bundles[expert].oracle + offset, RSP_DOWN_BLOCKS, NULL, -1,
                                  false, codes, scales, &stats);
            debugf(
#ifdef SDOV_FACTOR
                   "SDOV,FACTOR_CLASS,weights=%c,codes=%c,scales=%c,code_count=%u,code_zero=%u,scale_count=%u,scale_zero=%u,"
#else
                   "SDOV,CROSS_CLASS,weights=%c,input=%c,codes=%u,code_zero=%u,scales=%u,scale_zero=%u,"
#endif
                   "scale_pow2=%u,dots=%u,dot_zero=%u,dot_pow2=%u,weight_pow2=%u,mul_zero=%u,"
                   "mul_pow2=%u,term_zero=%u,term_pow2=%u,acc_zero=%u,logit_zero=%u\n",
                   'a' + expert, 'a' + code_source,
#ifdef SDOV_FACTOR
                   'a' + scale_source,
#endif
                   GATED_ROWS, code_zero, RSP_DOWN_BLOCKS, scale_zero, scale_pow2,
                   DOWN_BANDS * RSP_ROWS * RSP_DOWN_BLOCKS, stats.dot_zero, stats.dot_pow2,
                   stats.weight_pow2, stats.mul_zero, stats.mul_pow2, stats.term_zero,
                   stats.term_pow2, stats.acc_zero, stats.logit_zero);
        }
    }
}
#endif

static unsigned duo_place_suite(unsigned *cases, bool original)
{
#ifdef SDOV_FACTOR
    static const char *const names[] = {"aa0", "ab1", "bb2", "ba3", "ba4", "bb5", "ab6", "aa7"};
    static const unsigned inputs[] = {0, 1, 3, 2, 2, 3, 1, 0};
    place_upstream upstream[DUO_BUNDLES];
#elif defined(SDOV_CROSS)
    static const char *const names[] = {"original0", "cross1", "cross2", "original3"};
#else
    static const char *const names[] = {"normal0", "swap1", "swap2", "normal3"};
#endif
    rsp_gated_reference prepared[DUO_BUNDLES], reference[DUO_BUNDLES];
    debugf("SDOV,PLACE_LAYOUT,source=%s,code_a=0x%08lx,scale_a=0x%08lx,code_b=0x%08lx,scale_b=0x%08lx,"
           "weights_a=0x%08lx,weights_b=0x%08lx,logits_a=0x%08lx,logits_b=0x%08lx\n",
           original ? "file" : "synthetic",
           (unsigned long)(uintptr_t)rsp_down[0].codes, (unsigned long)(uintptr_t)rsp_down[0].scales,
           (unsigned long)(uintptr_t)rsp_down[1].codes, (unsigned long)(uintptr_t)rsp_down[1].scales,
           (unsigned long)(uintptr_t)CachedAddr(bundles[0].ram),
           (unsigned long)(uintptr_t)CachedAddr(bundles[1].ram),
           (unsigned long)(uintptr_t)rsp_logits[0], (unsigned long)(uintptr_t)rsp_logits[BANDS]);
    if (original) {
        for (unsigned expert = 0; expert < DUO_BUNDLES; ++expert)
            debugf("SDOV,PLACE_SOURCE,expert=%u,offset=%u,lba=%lu,sectors=%u\n", expert,
                   (expert ? slice_b_offset : duo_window[0]) / SECTOR_BYTES,
                   (unsigned long)bundles[expert].lba, EXTENT_SECTORS);
    }
    prepare_rsp_consumer();
    unsigned bad = duo_place_prepare(prepared, reference
#ifdef SDOV_FACTOR
                                     , upstream
#endif
                                     );
    debugf("SDOV,PLACE_PREP,experts=2,pairs=1024,blocks=32,bad=%u\n", bad);
    if (bad)
        return 1;
    for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        ++*cases;
#ifdef SDOV_FACTOR
        if (!duo_place_measure(names[i], inputs[i], prepared, reference))
#else
        if (!duo_place_measure(names[i], i == 1 || i == 2, prepared, reference))
#endif
            return 1;
    }
    rsp_select_base_input();
#ifdef SDOV_FACTOR
    for (unsigned expert = 0; expert < DUO_BUNDLES; ++expert) {
        const place_upstream *s = &upstream[expert];
        debugf("SDOV,UPSTREAM,source=%c,rows=%u,gate_nonzero=%u,up_nonzero=%u,cutoff_negative=%u,"
               "gated_nonzero=%u,code_nonzero=%u,scale_nonzero=%u,cutoff_with_up=%u\n",
               'a' + expert, GATED_ROWS, s->gate_nonzero, s->up_nonzero, s->cutoff_negative,
               s->gated_nonzero, s->code_nonzero, s->scale_nonzero, s->cutoff_with_up);
    }
#endif
#ifdef SDOV_CROSS
    duo_cross_classes(reference);
#endif
    return 0;
}

static unsigned duo_place_smoke(void)
{
    if (!duo_allocate())
        return 1;
    uint32_t seed = 0xb746cb39u;
    for (unsigned expert = 0; expert < DUO_BUNDLES; ++expert) {
        uint8_t *oracle = bundles[expert].oracle;
        for (unsigned i = 0; i < SD_BYTES; ++i) {
            seed = next_payload(seed);
            oracle[i] = seed >> 24;
        }
#ifdef SDOV_FACTOR
        /* Force exact zero A gates on Ares and leave both down weights intact. */
        if (expert == 0)
            for (unsigned b = 0; b < GATED_UP_BAND; ++b)
                memset(oracle + b * GATE_BYTES, 0, RSP_ROWS * RSP_GATE_BLOCKS * RSP_K);
#endif
    }
    unsigned cases = 0, errors = duo_place_suite(&cases, false);
    debugf("SDOV,PLACE_SMOKE,cases=%u,errors=%u\n", cases, errors);
    return errors;
}
