"""Synthetic support decisions with no model assets or held questions."""
import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from experiments import support_probe as probe


def test_ridge_uses_only_the_practice_rows():
    x = torch.tensor([[1., 4.], [-1., 4.], [1., 4.], [-1., 4.], [2., 4.], [-2., 4.]])
    scores, accuracy = probe.ridge(x, [True, False, True, False])
    assert accuracy == 1.0
    torch.testing.assert_close(scores, x[:, 0].double() / 2)
    modified = torch.cat((x, torch.full((20, 2), 1e8)))
    newer, _ = probe.ridge(modified, [True, False, True, False])
    torch.testing.assert_close(newer[:6], scores)
    with pytest.raises(ValueError, match="balanced"):
        probe.ridge(x, [True, True])


class Toy:
    batch_size = 3
    vocab = SimpleNamespace(size=4100)

    def __init__(self):
        self.model = SimpleNamespace(embedding=torch.nn.Embedding.from_pretrained(torch.eye(128)))

    def tok_encode(self, text):
        return list(text.encode("ascii"))

    def _logits(self, inputs):
        tokens = torch.nn.utils.rnn.pad_sequence([torch.tensor(seq) for seq in inputs], batch_first=True)
        return F.linear(self.model.embedding(tokens), self.model.embedding.weight)


def test_uses_last_live_prompt_state_not_padding():
    states, probs, lengths = probe.prompt_features(Toy(), ["abc", "xx", "y", "xxxxxz"])
    assert lengths == [3, 2, 1, 6]
    assert states.argmax(1).tolist() == list(b"cxyz")
    torch.testing.assert_close(probs, torch.eye(128)[0].softmax(-1).max().expand_as(probs))
    with pytest.raises(ValueError):
        probe.prompt_features(Toy(), ["x" * 128])


def test_held_keys_cannot_change_scores_or_confidence(monkeypatch):
    monkeypatch.setattr(probe, "TRAIN", 4)
    monkeypatch.setattr(probe, "PANELS", (("a", 1), ("b", 2)))
    train = [dict(prompt=f"{i} " + ("Y" if i % 2 else "N"),
                  reply=" oak" if i % 2 else " Unknown") for i in range(4)]
    held = [dict(id=i, prompt=f"held {i} {s}", answer=None) for i, s in enumerate("YNY")]

    def run(rows):
        payload = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
        return probe.compare(Toy(), payload, probe.digest(payload))

    out = run(train + held)
    other = run(train + [dict(row, answer="wrong") for row in held])
    assert out["fit_accuracy"] == 1.0 and len(out["records"]) == 3
    assert [r["support_score"] > 0 for r in out["records"]] == [True, False, True]
    assert out["records"] == other["records"]
    assert out["streams_sha256"]["practice"] == other["streams_sha256"]["practice"]
    assert out["streams_sha256"]["a"] != other["streams_sha256"]["a"]
    with pytest.raises(ValueError, match="Repeated"):
        run(train + [dict(held[0], prompt=train[0]["prompt"]), *held[1:]])


# tensor64-training-lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
