import json
import sys

import pytest

from experiments.g2b_sft_design.retro_run.d640.score_recipe_retention import heldout
from experiments.g2b_sft_design.sft_open import load_documents, pack_documents, split
from experiments.g2b_sft_design.test_sft_open_execution import toy_tokenizer
from experiments.g2b_sft_design.templates import load_tokenizer


def test_heldout_is_trainer_group_split_then_packed(tmp_path):
    tok = load_tokenizer(toy_tokenizer(tmp_path / 'tok.json'))
    path = tmp_path / 'records.jsonl'
    rows = [{'record_id': str(i), 'pair_id': 'p' + str(i // 2),
             'turns': [['user', 'toy question'], ['assistant', 'toy answer word ' * 10]]} for i in range(400)]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    windows, count, labels = heldout(path, tok, 2)
    _, val = split(load_documents(path, tok, 512, objective='instruction'), .05)
    expected, _ = pack_documents(val, {}, 512, 2, 'val')
    assert count == len(val) > 0
    assert labels == sum(w['labels'] for w in expected) > 0
    assert windows == expected


def test_scoring_rejects_outside_gpu_queue_before_cuda(monkeypatch):
    from experiments.g2b_sft_design.retro_run.d640 import score_recipe_retention as score
    argv = ['score']
    for key in ('parent', 'control', 'story', 'records', 'tokenizer'):
        argv += ['--' + key, key, '--' + key + '-receipt', key + '-receipt']
    argv += ['--out', 'out']
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(score, 'queue_guard', lambda: (_ for _ in ()).throw(RuntimeError('queue required')))
    monkeypatch.setattr(score.torch.cuda, 'device_count', lambda: pytest.fail('CUDA queried before queue admission'))
    with pytest.raises(RuntimeError, match='queue required'):
        score.main()


def test_deferred_checkpoint_identity_detects_replacement(tmp_path):
    from experiments.g2b_sft_design.retro_run.d640.score_recipe_retention import checkpoint_identity
    checkpoint = tmp_path / 'final.pt'
    checkpoint.write_bytes(b'one')
    before = checkpoint_identity(checkpoint)
    assert before['sha256'] is None
    checkpoint.write_bytes(b'two changed')
    assert checkpoint_identity(checkpoint) != before


def test_rebind_accepts_unreceipted_arm_by_deferred_identity(tmp_path):
    from experiments.g2b_sft_design.retro_run.d640.score_recipe_retention import checkpoint_identity, rebind
    checkpoint = tmp_path / 'final.pt'
    checkpoint.write_bytes(b'arm')
    identities = {'story': checkpoint_identity(checkpoint)}
    assert rebind('story', checkpoint, None, identities) is None
    with pytest.raises(ValueError, match='no matching deferred identity'):
        rebind('parent', checkpoint, None, identities)
    checkpoint.write_bytes(b'replaced arm')
    with pytest.raises(ValueError, match='no matching deferred identity'):
        rebind('story', checkpoint, None, identities)
