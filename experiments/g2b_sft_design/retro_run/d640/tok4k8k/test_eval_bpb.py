import pytest
import torch

from experiments.g2b_sft_design.retro_run.d640.tok4k8k import eval_bpb as e


class TinyTokenizer:
    def encode(self, text, **kwargs):
        class Encoding:
            ids = [ord(c) for c in text]
        return Encoding()

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


ROW = ('fixed95:1', 'fixed95', 'U', 'ab')


def test_next_label_uses_assistant_logit_and_last_answer_logit():
    _, _, x, y, prompt, nb = e.prepare(TinyTokenizer(), ROW, context=12, gen_max=3)
    assert x == [0, 5, ord('U'), 2, 6, ord('a'), ord('b')]
    assert y == [-100, -100, -100, -100, ord('a'), ord('b'), 1]
    assert prompt == x[:5] and nb == 2
    logits = torch.full((len(x), 128), -15.0)
    for n, yi in enumerate(y):
        if yi != e.T.IGNORE:
            logits[n, yi] = 15
    got = e.measure(logits, torch.tensor(y))
    assert got['ans_nll_sum'] < 1e-5 and got['ans_tokens'] == 2
    assert got['eos_top1'] and got['eos_nll'] < 1e-5
    # The old evaluator's double shift both charged a wrong answer
    # token and scored EOS against the penultimate answer position.
    shifted = e.measure(logits[:-1], torch.tensor(y[1:]))
    assert shifted['ans_nll_sum'] > 30 and not shifted['eos_top1']


def test_budget_and_incomplete_prompt_fail_closed():
    with pytest.raises(ValueError, match='no truncation'):
        e.prepare(TinyTokenizer(), ROW, context=6, gen_max=0)
    with pytest.raises(ValueError, match='no truncation'):
        e.prepare(TinyTokenizer(), ROW, context=7, gen_max=4)
    with pytest.raises(ValueError, match='non-round-trip'):
        e.prepare(TinyTokenizer(), ('p:1', 'p', 'U', ''), context=12, gen_max=0)
