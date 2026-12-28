"""Synthetic learning and document boundary checks for both pilot arms."""
import unittest

import torch

from experiments import recurrent_moe as ref
from experiments import recurrent_pilot as pilot


class PilotTest(unittest.TestCase):
    def test_cut(self):
        x = torch.arange(16).view(2, 8)
        y = x + 1
        pos = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2], [0, 1, 0, 1, 2, 3, 4, 0]])
        a, b, reset = pilot.windows(torch.stack((x, y, pos)), 4)
        self.assertTrue(torch.equal(x, a.reshape_as(x)))
        self.assertTrue(torch.equal(y, b.reshape_as(y)))
        self.assertEqual(reset.nonzero().tolist(), [[0, 0], [1, 0], [1, 1], [2, 0], [2, 2], [3, 0], [3, 3]])

    def configs(self):
        common = dict(vocab=32, width=16, head_dim=4, dense_width=24, expert_width=12,
                      experts=4, top=2, hash_rows=37, hash_rank=4,
                      pkm_heads=2, half_keys=5, half_dim=3, picks=3, value_width=7)
        return [ref.Config.haidass(q_heads=4, kv_heads=4, **common),
                ref.Config.v6(q_heads=6, kv_heads=2, **common)]

    def test_no_phrases(self):
        batch = torch.randint(1, 32, (3, 4, 8))
        batch[2] = torch.arange(8)
        for pkm in (False, True):
            original, shared, distinct = pilot.pair(ref, self.configs(), pkm=pkm)
            rng = torch.get_rng_state()
            controls, retained, diff = pilot.pair(ref, self.configs(), pkm=pkm, phrases=False)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(distinct, diff)
            for old, net in zip(original, controls, strict=True):
                self.assertIsNone(net.lexical)
                self.assertEqual(net.pkm is not None, pkm)
                self.assertEqual(shared - retained, sum(p.numel() for p in old.lexical.parameters()))
                expected = {k: v for k, v in old.state_dict().items() if not k.startswith("lexical.")}
                self.assertEqual(net.state_dict().keys(), expected.keys())
                for key, value in net.state_dict().items():
                    self.assertTrue(torch.equal(value, expected[key]), key)
                opt = torch.optim.AdamW(net.parameters())
                metrics = pilot.update(net, opt, pilot.windows(batch, 8), 1)
                self.assertTrue(torch.isfinite(metrics).all())
                self.assertIs(net.embed.weight, net.head.weight)
                if pkm:
                    self.assertGreater(net.pkm.values.weight.grad.abs().sum().item(), 0)

    def test_pair(self):
        models, shared, distinct = pilot.pair(ref, self.configs())
        self.assertTrue(distinct and all(".attn." in k for k in distinct))
        self.assertGreater(shared, 0)
        for name, value in models[0].named_parameters():
            if name not in distinct:
                self.assertTrue(torch.equal(value, dict(models[1].named_parameters())[name]))
        batch = torch.randint(1, 32, (3, 4, 8))
        batch[2] = torch.arange(8)
        for net in models:
            opt = torch.optim.AdamW(net.parameters())
            before = pilot.evaluate(net, batch, 4, 2, tokens=8)
            self.assertEqual(before["targets"], 32)
            self.assertEqual(len(before["routes"]), 8)
            self.assertTrue(all(sum(x) == 64 for x in before["routes"]))
            metrics = pilot.update(net, opt, pilot.windows(batch, 8), 1)
            self.assertTrue(torch.isfinite(metrics).all())
            for param in (net.embed.weight, net.pkm.values.weight, net.lexical.tables[0].weight,
                          net.core[0].routers[1].weight):
                self.assertGreater(param.grad.abs().sum().item(), 0)
            self.assertIs(net.embed.weight, net.head.weight)
            self.assertNotEqual(before["ce"], pilot.evaluate(net, batch, 4, 2, tokens=8)["ce"])
