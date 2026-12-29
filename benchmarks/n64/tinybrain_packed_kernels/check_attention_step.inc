/* Extend the existing independent position-major oracle. Only the test
 * retains a second history. The adapter has no second storage path. */
#include "attention_step.h"
static unsigned step_skips, step_queries, step_words, step_changed;

static unsigned step_rows(unsigned layer, unsigned position, unsigned count,
                          unsigned predict, unsigned expect_first, unsigned edge)
{
    enum { LAYERS = 12 };
    unsigned n = count, i = layer;
    /* TB_LAST_ONLY_FIRST */
    if (first != (int)expect_first) return 1;
    for (unsigned t = 0; t < n; ++t) {
        unsigned pos = position + t;
        int ask = t >= expect_first;
        unsigned before = calls, sm = reductions, resident = sp.loaded;
        append_fixture(pos, edge);
        att_output.lo = att_output.hi = poison_word;
        for (unsigned j = 0; j < 768; ++j) {
            att_output.y[j] = from_bits(poison_word);
            query[j] = ask ? att_sample(131071 + 768 * (pos+1) + j) : 65536.f;
        }
        if (ask) {
            quantized_reference(pos+1);
            tb_v6_grouped(query, half_k, half_v, 128, pos+1, cpu_out, cpu_scores);
        }
        enum tb_pk_step_result rc = tb_pk_attention_step(
            &sp, &step_history, pos, ask, ask ? query : NULL, step_key, step_value,
            !ask && (t & 1) ? NULL : att_output.y, ask ? counted_softmax : NULL);
        if (rc != (ask ? TB_PK_STEP_ATTENDED : TB_PK_STEP_APPENDED)) return 1;
        if (step_history.live != pos+1 || sp.failed || att_output.lo != poison_word ||
            att_output.hi != poison_word || calls != before + 8*ask ||
            reductions != sm + 12*ask || (!ask && resident != sp.loaded)) return 1;
        for (unsigned j = 0; j < 768; ++j) {
            if (bits(att_output.y[j]) != (ask ? bits(quant_out[j]) : poison_word)) return 1;
            if (ask) step_changed += bits(cpu_out[j]) != bits(att_output.y[j]);
        }
        step_words += ask*768;
        step_queries += ask;
        step_skips += !ask;
    }
    /* Static objects start equal, including padding outside live rows. */
    return memcmp(&history, &step_history, sizeof history) != 0;
}

static unsigned check_attention_step(void)
{
    unsigned bad = 0;
    /* Ordinary layer, final append-only prefill chunks, query only the last
     * row of the final prompt chunk, then decode. Repeat across both seams. */
    bad += step_rows(0, 0, 3, 0, 0, 0);
    bad += step_rows(11, 0, 16, 0, 16, 0);
    bad += step_rows(11, 16, 7, 1, 6, 0);
    bad += step_rows(11, 23, 1, 1, 0, 0);
    bad += step_rows(11, 0, 32, 0, 32, 1);
    bad += step_rows(11, 32, 32, 1, 31, 1);
    bad += step_rows(11, 64, 1, 1, 0, 1);
    bad += step_rows(11, 65, 31, 0, 31, 1);
    bad += step_rows(11, 96, 32, 1, 31, 1);
    bad += att_errors;
    unsigned prior = calls;
    /* Reject capacity, discontinuity, and late invalid V. No query work. */
    bad += tb_pk_attention_step(&sp, &step_history, 128, 0, NULL,
                                step_key, step_value, NULL, NULL) != TB_PK_STEP_ERROR;
    bad += step_history.live != 0;
    bad += tb_pk_attention_step(&sp, &step_history, 1, 0, NULL,
                                step_key, step_value, NULL, NULL) != TB_PK_STEP_ERROR;
    step_value[255] = 65536.f;
    bad += tb_pk_attention_step(&sp, &step_history, 0, 0, NULL,
                                step_key, step_value, NULL, NULL) != TB_PK_STEP_ERROR;
    bad += calls != prior || step_history.live || sp.failed;
    bad += step_skips != 147 || step_queries != 8 || reductions != 96 || calls != 64;
    ATT_LOG("ATSTEP,skips=%u,queries=%u,dispatch=%u,softmax=%u,words=%u,changed=%u,bad=%u\n",
            step_skips, step_queries, calls, reductions, step_words, step_changed, bad);
    return bad;
}
