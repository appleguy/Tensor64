"""python -m pytest experiments/g2b_sft_design/retro_run/d640/tok4k8k/test_prefix_tok.py (CPU)."""
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from experiments.g2b_sft_design.retro_run.d640.tok4k8k.prefix_tok import build_prefix

SRC = Path('/Volumes/NVM/Tensor64-Private/working/tok-match/best/LFM3-1.7B/8192/tokenizer.json')
DOCS = Path('/Volumes/NVM/Tensor64-Private/working/b-856u0/mix8k_fineweb_1m.input.jsonl')


@pytest.mark.parametrize('size', [2048, 4096])
def test_prefix(size):
    tj = json.loads(SRC.read_text())
    new, k = build_prefix(tj, size)
    assert build_prefix(tj, size)[0] == new                       # deterministic
    assert len(new['model']['vocab']) == size
    assert sorted(new['model']['vocab'].values()) == list(range(size))
    for key in ('normalizer', 'pre_tokenizer', 'decoder', 'post_processor', 'added_tokens'):
        assert new[key] == tj[key]
    assert new['model']['ignore_merges'] is True
    tok = Tokenizer.from_str(json.dumps(new))
    assert tok.get_vocab_size() == size
    docs = [json.loads(l)['text'] for _, l in zip(range(100), DOCS.open())]
    assert len(docs) == 100
    for d in docs:
        ids = tok.encode(d).ids
        assert max(ids) < size and tok.decode(ids) == d
