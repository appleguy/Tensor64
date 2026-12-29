"""Synthetic guidance decisions, without loading model weights."""
import unittest
from types import SimpleNamespace

import torch

from broad64_t1_guidance import guided_panel


class GuidanceTest(unittest.TestCase):
    def test_blank_follows_guided_history_as_active_batch_shrinks(self):
        tok = SimpleNamespace(encode=lambda *args, **kwargs: SimpleNamespace(ids=[9]))
        prompts = {"a": [2, 3], "b": [2, 4]}
        original = [dict(id=k, prompt_ids=v, ids=[2, 1]) for k, v in prompts.items()]
        stats = {}
        seen = []

        def predict(rows):
            seen.append(rows)
            return torch.tensor({
                1: [[0., 0., 4., 3.], [0., 5., 1., 0.]],
                2: [[0., 0., 4., 0.], [0., 5., 1., 0.]],
                3: [[0., 3., 0., 1.]],
                4: [[0., 3., 0., 1.]],
            }[len(seen)], dtype=torch.bfloat16).float()

        def generate(tok, prompts, choose):
            a, b = choose(list(prompts.values()))
            last, = choose([prompts["a"] + [a]])
            return [dict(id="a", prompt_ids=prompts["a"], ids=[a, last]),
                    dict(id="b", prompt_ids=prompts["b"], ids=[b])]

        out = guided_panel(generate, tok, prompts, predict, original, stats)
        self.assertEqual([r["ids"] for r in out], [[3, 1], [1]])
        self.assertEqual(seen, [[[2, 3], [2, 4]], [[9], [9]], [[2, 3, 3]], [[9, 3]]])
        traces = stats["choices_on_guided_history"]
        self.assertEqual(traces["a"]["shared_decisions"], 1)
        self.assertEqual(traces["a"]["plain_drift"], 0)
        self.assertEqual(traces["b"]["plain_drift"], 1)
        self.assertEqual(stats["phases"]["first"]["ids"], 2)
        self.assertEqual(stats["phases"]["later"]["blank_positions"], 2)
        self.assertEqual(stats["phases"]["later"]["question_positions"], 3)

    def test_reject_mismatched_prompt_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "Control prompt"):
            guided_panel(None, None, {"a": [3]}, None, [dict(id="a", prompt_ids=[4])], {})
