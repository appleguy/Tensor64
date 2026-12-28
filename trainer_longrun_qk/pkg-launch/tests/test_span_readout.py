"""Made-up prompts for the frozen extractive vs generated answer diagnostic."""
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from experiments.span_readout import (ABSTAIN, SPAN, adjust, extract, features, fit, frozen, legal_pairs,
                                      parse_prompt, select, targets)


class Characters:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(text.encode("ascii")),
                               offsets=[(i, i + 1) for i in range(len(text))])


class Toy:
    tokenizer, device, eot_token_id, batch_size = Characters(), "cpu", 2, 3

    def __init__(self):
        self.model = torch.nn.Module()
        self.model.embedding = torch.nn.Embedding(128, 16)
        self.model.requires_grad_(False)

    def tok_encode(self, text):
        return self.tokenizer.encode(text).ids

    def _logits(self, inputs):
        ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in inputs], batch_first=True)
        states = self.model.embedding(ids).cumsum(dim=1)
        return F.linear(states, self.model.embedding.weight)


PROMPT = "Eva has Jade. Eva needs Gold.\nQuestion: What does Eva have?\nAnswer:"


def test_offsets_and_only_training_answer_targets():
    lm = Toy()
    parsed = parse_prompt(lm, PROMPT)
    assert "".join(PROMPT[i] for i in parsed["query"]) == "What does Eva have?"
    assert parsed["passage"] == "Eva has Jade. Eva needs Gold."
    for value in ("Jade", "Gold", None):
        pair, ids, y = targets(lm, PROMPT, value, parsed)
        assert extract(parsed, pair) == value
        assert y == lm.tok_encode(" " + (value or ABSTAIN)) + [2]
        assert ids[len(ids) - len(y)] == ord(":")
    with pytest.raises(ValueError, match="occurrence"):
        targets(lm, PROMPT, "Eva", parsed)
    with pytest.raises(ValueError, match="room"):
        parse_prompt(lm, "x" * 100 + PROMPT)


def test_no_partial_null_reverse_or_excess_length():
    scores = torch.zeros(4, 20, 2)
    scores[0, 4, 0], scores[0, 1, 1] = 8, 7
    scores[0, 5, 1] = 5
    scores[1, :, :] = -1
    scores[1, 0, 0] = 10
    scores[2, 1, 0], scores[2, SPAN + 1, 1] = 6, 7
    scores[2, SPAN, 1] = 4
    assert select(scores) == [(4, 5), (0, 0), (1, SPAN), (0, 0)]
    matrix = legal_pairs(scores).view(4, 20, 20)
    assert torch.isneginf(matrix[:, 0, 1:]).all()
    assert torch.isneginf(matrix[:, 1:, 0]).all()
    assert matrix[2, 1, SPAN].isfinite() and matrix[2, 1, SPAN + 1].isneginf()


def test_teacher_forced_positions_and_frozen_weights():
    torch.manual_seed(19)
    lm = Toy()
    entries = [{"prompt": PROMPT, "answer": answer} for answer in ("Jade", None)]
    held = PROMPT.replace("Jade", "Bold")
    parsed = [parse_prompt(lm, text) for text in (PROMPT, PROMPT, held)]
    data = features(lm, entries, parsed)
    mem, q, lengths, bounds, x, logits, y = data
    assert len(mem) == len(q) == 3 and len(bounds) == len(y) == 2
    assert torch.equal(mem[0], mem[1]) and torch.equal(q[0], q[1])
    assert torch.equal(x[0, 0], x[1, 0])
    assert bounds[1].tolist() == [0, 0]
    assert y[0].tolist() == lm.tok_encode(" Jade") + [2, -100, -100, -100]
    table = lm.model.embedding.weight
    original = table.clone()
    state, raw = frozen(lm, [parsed[0]["ids"]])
    assert torch.equal(raw, lm._logits([parsed[0]["ids"]]))
    assert torch.equal(logits[0, 0], raw[0, -1]) and torch.equal(x[0, 0], state[0, -1])
    pointer, decoder, losses = fit(data, table, epochs=2)
    assert len(losses) == 2 and all(v > 0 for v in losses[0])
    assert sum(p.numel() for p in pointer.parameters()) == sum(p.numel() for p in decoder.parameters())
    assert torch.equal(table, original) and table.grad is None
    scores = pointer(mem, q, lengths)
    assert scores[:, 0, :].eq(0).all()
    assert scores[0, lengths[0] + 1:].isneginf().all()
    assert torch.equal(scores[0], scores[1])
    assert not torch.equal(adjust(decoder, x, logits, table), logits)


def test_no_silent_fallback_to_untied_projection():
    lm = Toy()
    lm._logits = lambda ids: torch.zeros((1, 2, 128))
    with pytest.raises(RuntimeError, match="pre-projection"):
        frozen(lm, [[10, 20]])
# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.51.6
