"""Check that the two attention layouts keep the same initialization across controls."""
import unittest

import torch

from experiments import lean_attention as study
from experiments import recurrent_moe as ref
from experiments import recurrent_pilot as pilot


class AttentionControls(unittest.TestCase):
    def test_seed_and_phrase_alignment(self):
        self.addCleanup(setattr, pilot, "SEED", pilot.SEED)
        small = dict(vocab=32, width=16, head_dim=4, dense_width=24, expert_width=12,
                     experts=4, top=2, bigrams=32, trigrams=64, hash_rows=37, hash_rank=4)
        configs = {"haidass": ref.Config.haidass(**small), "v6": ref.Config.v6(**small)}
        starts = []
        for host in ("flux", "wrx80"):
            lean, shared, diff = study.matched(ref, pilot, configs, host)
            phrases, more, other = study.matched(ref, pilot, configs, host, True)
            self.assertEqual(list(lean), ["v6"] if host == "flux" else ["haidass", "v6"])
            if host == "flux":
                extra, count, _ = study.matched(ref, pilot, configs, host, True, True)
                self.assertEqual(list(extra), ["haidass"])
                self.assertEqual(count, more)
                self.assertTrue(torch.equal(extra["haidass"].embed.weight, lean["v6"].embed.weight))
                with self.assertRaises(ValueError):
                    study.matched(ref, pilot, configs, host, False, True)
            self.assertGreater(more, shared)
            self.assertEqual(diff, other)
            self.assertTrue(all(".attn." in key for key in diff))
            starts.append(lean["v6"].embed.weight)
            for name, net in lean.items():
                self.assertIsNone(net.lexical)
                self.assertIsNotNone(phrases[name].lexical)
                available = phrases[name].state_dict()
                for key, tensor in net.state_dict().items():
                    self.assertTrue(torch.equal(tensor, available[key]), key)
        self.assertFalse(torch.equal(*starts))
