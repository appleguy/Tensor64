from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / 'head_argmax_v2_candidate.c').read_text()
old = '''    if (status == T64_STATUS_OK) *out_token = t64_argmax_q6(scores, vocab_size);'''
new = '''    /* Greedy selection is over the same rounded FP32 logits exposed to callers.
       Strict greater-than resolves equal values, including signed zero, to the
       lowest token ID. The preceding pass has rejected all nonfinite values. */
    if (status == T64_STATUS_OK) {
        float best;
        (void)t64_q6_epilogue(scores[0], q->scale, &best);
        uint32_t best_id = 0;
        for (unsigned r = 1; r < vocab_size; r++) {
            float value;
            (void)t64_q6_epilogue(scores[r], q->scale, &value);
            if (value > best) { best = value; best_id = r; }
        }
        *out_token = best_id;
    }'''
assert source.count(old) == 1
(root / 'head_argmax_v2_float_candidate.c').write_text(source.replace(old, new))
