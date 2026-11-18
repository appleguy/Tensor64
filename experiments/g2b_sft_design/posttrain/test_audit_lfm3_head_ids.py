import json

import pytest

from experiments.g2b_sft_design.posttrain.audit_lfm3_head_ids import reconcile, scan


def test_declared_and_synthetic_ids_are_separate():
    t = {'model': {'vocab': {'x': 0}},
         'added_tokens': [{'id': i, 'content': str(i)} for i in (1, 2, 3)]}
    c = {'vocab_size': 5, 'hidden_size': 2, 'tie_word_embeddings': True,
         'bos_token_id': 1, 'eos_token_id': 2, 'pad_token_id': 3}
    m = {'general.architecture': 'lfm3', 'tokenizer.ggml.tokens': [b'x', b'1', b'2', b'3', b'[PAD4]'],
         'tokenizer.ggml.token_type': [1, 3, 3, 3, 5],
         'tokenizer.ggml.bos_token_id': 1, 'tokenizer.ggml.eos_token_id': 2,
         'tokenizer.ggml.padding_token_id': 3}
    s = {'token_embd.weight': [2, 5]}
    assert reconcile(m, s, t, c)['synthetic_suffix_count'] == 1
    m['tokenizer.ggml.token_type'][-1] = 3
    with pytest.raises(ValueError, match='unclassified'):
        reconcile(m, s, t, c)


def test_scan_counts_listed_and_observed_separately_and_rejects_outside_head(tmp_path):
    p = tmp_path / 'fixture.jsonl'
    x = {'ids': [32, 1], 'top_ids': [list(range(32)), list(range(1, 33))],
         'top_lp': [[-7] * 32] * 2}
    p.write_text(json.dumps(x) + '\n')
    a = scan(p, 'fineweb', 32, 33)['cohorts']['fineweb']
    assert a == dict(documents=1, rows=2, suffix_listed_rows=1, suffix_listed_slots=1, suffix_observed_ids=1)
    with pytest.raises(ValueError, match='invalid native'):
        scan(p, 'fineweb', 32, 32)
