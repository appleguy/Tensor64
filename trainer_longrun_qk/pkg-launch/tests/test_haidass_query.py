"""Small CPU fixtures for the paired Haidass query study."""
from dataclasses import asdict
import unittest

import torch

from experiments import haidass_pair as pair
from experiments import haidass_query as query
from experiments import pkm_frozen as reader
from experiments import recurrent_moe as ref
from experiments import recurrent_pilot as pilot


class QueryTest(unittest.TestCase):
    def setUp(self):
        self.cfg = ref.Config.haidass(vocab=32, width=16, head_dim=4, dense_width=24,
                                     expert_width=12, experts=4, top=2, hash_rows=37,
                                     hash_rank=4, pkm_heads=2, half_keys=5, half_dim=3,
                                     picks=3, value_width=7, q_heads=4, kv_heads=4)

    def test_seeded_state_and_update(self):
        control = pair.models(ref, self.cfg, pilot.SEED)["on"]
        arms = query.matched(ref, pilot, self.cfg)
        x = torch.randint(1, 32, (4, 16))
        for name, net in arms.items():
            self.assertIsNone(net.lexical)
            self.assertEqual(net.pkm.query_half_layernorm, name == "normalized")
            for k, value in control.state_dict().items():
                self.assertTrue(torch.equal(net.state_dict()[k], value), k)
            opt = torch.optim.AdamW(net.parameters(), betas=(.9, .95), weight_decay=.1)
            pilot.update(net, opt, (x, x.roll(-1, 1), torch.zeros_like(x, dtype=torch.bool)), 1)
            self.assertEqual(opt.param_groups[0]["lr"], .0008 / 16)
        self.assertFalse(torch.equal(arms["original"].pkm.query.weight, arms["normalized"].pkm.query.weight))

    def test_held_and_shuffle(self):
        held = torch.randint(1, 32, (3, 4, 512))
        held[2] = torch.arange(512)
        for net in query.matched(ref, pilot, self.cfg).values():
            prior = pair.panels(pilot, net, held, 2, tokens=512)
            self.assertEqual(set(prior), {"128", "512"})
            audit = query.intervention(net, pilot, reader, held, 2, prior["128"], tokens=512)
            self.assertEqual(audit["native_minus_saved"], 0)
            self.assertEqual(audit["bypass"], prior["128"]["bypass"])
            self.assertNotEqual(audit["permuted"]["ce"], audit["native"]["ce"])
            self.assertEqual(audit["diagnostics"]["all_picks"]["picks"], 2048 * 2 * 3)
            self.assertEqual(pilot.evaluate(net, held, 128, 2, 512), audit["native"])

    def test_alignment(self):
        hashes = [str(i) for i in range(32)]
        cfg = asdict(self.cfg)
        del cfg["pkm_query_half_layernorm"]
        cursor = {k: [513, 1, 0] for k in pilot.DOMAINS}
        old = dict(model_sha=pair.MODEL, pilot_sha=pair.PILOT, stream_revision=pair.SOURCE,
                   seed=pilot.SEED, held=pilot.HELD, train=hashes, cursor_after_4096=cursor,
                   config=cfg, rows=4, micro=2, train_length=512, steps_per_batch=128,
                   balance=.01, phrases=False)
        query.aligned(old, self.cfg, pilot, pair, hashes, cursor)
        for changed in (dict(train=hashes[::-1]), dict(held="wrong"), dict(cursor_after_4096={})):
            with self.assertRaises(ValueError):
                query.aligned(dict(old, **changed), self.cfg, pilot, pair, hashes, cursor)
