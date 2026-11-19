import hashlib
import json
import random

import pytest

from experiments.g2b_sft_design.retro_run.d640 import audit_frozen_story_pair as audit
from experiments.g2b_sft_design.retro_run.d640 import rematch_short_story as rematch
from experiments.g2b_sft_design.sft_open import batches, load_documents, pack_documents, split
from experiments.g2b_sft_design.test_sft_open_execution import toy_tokenizer
from experiments.g2b_sft_design.templates import load_tokenizer


def test_control_restores_pair_id_and_excludes_original_holdout():
    heldout = next(str(i) for i in range(1000) if int(hashlib.sha256(str(i).encode()).hexdigest(), 16) % 1000 < 50)
    train = next(str(i) for i in range(1000) if int(hashlib.sha256(str(i).encode()).hexdigest(), 16) % 1000 >= 50)
    turns = [['user', 'question'], ['assistant', 'answer']]
    frozen = [{'source_record_id': rid, 'turns': turns} for rid in ('one', 'two')]
    original = [{'record_id': 'one', 'pair_id': heldout, 'turns': turns},
                {'record_id': 'two', 'pair_id': train, 'turns': turns}]
    chosen = rematch.control_records(frozen, original)
    assert [r['record_id'] for r in chosen] == ['two']
    assert chosen[0]['pair_id'] == train
    original[1]['turns'] = [['user', 'tampered'], ['assistant', 'answer']]
    with pytest.raises(ValueError, match='differs'):
        rematch.control_records(frozen, original)


def test_audit_counts_the_actual_shuffled_consumed_windows(tmp_path):
    tok = load_tokenizer(toy_tokenizer(tmp_path / 'tok.json'))
    path = tmp_path / 'records.jsonl'
    records = [{'record_id': str(i), 'turns': [['user', 'toy question'],
               ['assistant', 'toy answer word ' * (i + 1)]]} for i in range(100)]
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    report = audit.measure(path, tok, batch=2, steps=2, seed=1997)
    documents = load_documents(path, tok, 512, objective='instruction')
    train, _ = split(documents, .05)
    packed, _ = pack_documents(train, {}, 512, 2, 'train')
    actual = list(batches(packed, 2, random.Random(1997)))[:2]
    assert report['consumed_labels'] == sum(w['labels'] for batch in actual for w in batch)
    with pytest.raises(ValueError, match='exceed'):
        audit.measure(path, tok, batch=2, steps=1000, seed=1997)


def test_memory_pair_gates_and_uses_trainer_loader(tmp_path, monkeypatch):
    tok = load_tokenizer(toy_tokenizer(tmp_path / 'tok.json'))
    records = [{'record_id': str(i), 'turns': [['user', audit.INSTRUCTION + 'toy question'],
                ['assistant', 'toy answer word ' * 120]]} for i in range(100)]
    monkeypatch.setattr(audit, 'rows', lambda path: records)
    monkeypatch.setattr(audit, 'story_records', lambda rows, tok: rows)
    monkeypatch.setattr(audit, 'control_records', lambda rows, original: rows)
    monkeypatch.setattr(audit, 'select', lambda stories, controls, tok: controls)
    pair, report = audit.build_memory_pair(None, None, None, tok, batch=2)
    assert pair['story'] == pair['control'] == records
    assert report['story_steps'] == report['control_steps'] > 0
    assert report['label_delta_fraction'] == report['consumed_label_delta_fraction'] == 0
    with pytest.raises(ValueError, match='seed'):
        audit.build_memory_pair(None, None, None, tok, batch=2, seed=2)
    monkeypatch.setattr(audit, 'select', lambda stories, controls, tok: controls[:10])
    with pytest.raises(ValueError, match='update mismatch'):
        audit.build_memory_pair(None, None, None, tok, batch=2)
