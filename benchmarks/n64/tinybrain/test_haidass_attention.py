"""Small CPU checks for the one-pass attention fit. No model files required."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from haidass_attention import AttentionDelta, END, PAD, encode_turn, padded, step


class Tokenizer:
    def __call__(self, text, add_special_tokens):
        return SimpleNamespace(input_ids=[ord(c) if c != "!" else END
                                          for c in text.replace("<|im_end|>", "!")])

    def decode(self, ids, skip_special_tokens):
        return "".join(chr(i) if i != END else "<|im_end|>" for i in ids)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(8, 4)
        self.projection = nn.Linear(4, 8, bias=False)
        self.requires_grad_(False)
        parametrize.register_parametrization(self.projection, "weight",
                                             AttentionDelta(self.projection.weight, rank=2))

    def forward(self, input_ids, labels, **kwargs):
        # Use the same direct weight access and label shift as the publisher.
        x = self.table(input_ids.masked_fill(input_ids == PAD, 0))
        logits = F.linear(x, self.projection.weight)
        return SimpleNamespace(loss=F.cross_entropy(logits[:, :-1].flatten(0, 1),
                                                   labels[:, 1:].flatten()))


class AttentionTest(unittest.TestCase):
    def test_first_target_and_end(self):
        row = dict(prompt="Question: Who?\nAnswer:", reply=" Pat")
        tk = Tokenizer()
        ids, start = encode_turn(row, tk)
        self.assertEqual(tk.decode(ids[start:], False), "Final answer: Pat<|im_end|>")
        batch = padded([(ids, start), ([3, 4, END], 2)], "cpu")
        self.assertEqual(batch["labels"][0, start-1:start+1].tolist(), [-100, ord("F")])
        self.assertEqual(batch["labels"][1, :4].tolist(), [-100, -100, END, -100])
        self.assertEqual(int(batch["attention_mask"][1].sum()), 3)
        self.assertFalse(batch["use_cache"])

    def test_bad_framing_or_overflow(self):
        for prompt in ("Who?", "Question: " + "a" * 120 + "\nAnswer:"):
            with self.assertRaises(ValueError):
                encode_turn(dict(prompt=prompt, reply=" Pat"), Tokenizer())

    def test_microbatches_equal_one_mean_over_targets_and_merge(self):
        turns = [([2, 1, 2], 2), ([4, 2, 5, 1, 2], 2), ([1, 2, 6], 1)]
        results = []
        for micro in (1, 3):
            torch.manual_seed(113)
            model = Model()
            base = model.projection.parametrizations.weight.original
            self.assertFalse(base.requires_grad)
            self.assertTrue(torch.equal(model.projection.weight, base))
            params = [p for p in model.parameters() if p.requires_grad]
            self.assertEqual(len(params), 2)
            loss, norm = step(model, torch.optim.AdamW(params, lr=0.001, weight_decay=0.),
                              params, turns, "cpu", micro=micro)
            self.assertIsNone(base.grad)
            merged = model.projection.weight.detach()
            self.assertFalse(torch.equal(merged, base))
            parametrize.remove_parametrizations(model.projection, "weight", leave_parametrized=True)
            self.assertTrue(torch.equal(merged, model.projection.weight))
            results.append((loss, norm, merged))
        for x, y in zip(*results):
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
