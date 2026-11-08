import copy
import json

import pytest

from experiments.convention_curriculum_v1 import compile_qa_diagnostic_v1 as compiler
from experiments.g2b_sft_design.templates import EOS, IGNORE, load_tokenizer


def sample():
    source = {'source_id': 's', 'source_group': 'g', 'fact_cluster': 'f',
              'rights_class': 'RC1', 'role': 'train', 'approved_for_training': True,
              'fixture_only': False, 'text': 'source'}
    source['source_sha256'] = compiler.sha(source['text'].encode())
    pair = {'source_id': 's', 'neutral': 'Yes. <EOS>', 'ultra': 'Indeed! <EOS>'}
    raw = json.dumps(pair, separators=(',', ':')).replace('<', r'\u003c').replace('>', r'\u003e')
    item = {'id': 'r1', 'source': source, 'pair': pair, 'question': 'Question?',
            'answer_sha256': compiler.sha(raw.encode()), 'author': 'test'}
    reg = {'families': [{'source_ids': ['s'], 'role': 'train', 'credit_state': 'credited',
                         'rights_class': 'RC1', 'family_id': 'family'}]}
    return item, reg


def test_pair_masks_and_exclusions():
    item, reg = sample()
    tok = load_tokenizer(compiler.TOKENIZER)
    rows = compiler.compile_pairs([item], reg, tok)
    assert [r['voice'] for r in rows] == ['neutral', 'ultra']
    for row in rows:
        assert row['labels'][-1] == EOS
        assert sum(x != IGNORE for x in row['labels']) == row['assistant_tokens'] + 1
        assert row['fact_cluster'] == 'f' and row['source_id'] == 's'
    for change in ('role', 'rights', 'hash', 'pair'):
        bad, badreg = copy.deepcopy(item), copy.deepcopy(reg)
        if change == 'role': bad['source']['role'] = 'selection'
        if change == 'rights': badreg['families'][0]['rights_class'] = 'held'
        if change == 'hash': bad['source']['text'] = 'modified'
        if change == 'pair': bad['pair']['ultra'] = 'modified <EOS>'
        with pytest.raises(ValueError): compiler.compile_pairs([bad], badreg, tok)
    with pytest.raises(ValueError): compiler.compile_pairs([item, item], reg, tok)
