"""Small CPU checks for the two new placements and the saved 1142 control."""
from dataclasses import asdict
import unittest

import torch

from experiments import haidass_pair as pair
from experiments import haidass_placement as placement
from experiments import pkm_frozen as reader
from experiments import recurrent_moe as ref
from experiments import recurrent_pilot as pilot


class PlacementTest(unittest.TestCase):
    def setUp(self):
        cfg = ref.Config.haidass(vocab=32, width=16, head_dim=4, dense_width=24,
                                 expert_width=12, experts=4, top=2, hash_rows=37,
                                 hash_rank=4, pkm_heads=2, half_keys=5, half_dim=3,
                                 picks=3, value_width=7, q_heads=4, kv_heads=4)
        control = pair.models(ref, cfg, pilot.SEED)["on"]
        config = asdict(cfg)
        del config["pkm_placement"]
        self.control = control
        self.arms = placement.matched(ref, ref, pilot, config, sum(p.numel() for p in control.parameters()))

    def test_training(self):
        self.assertEqual(set(self.arms), {"late", "early+late"})
        x = torch.randint(1, 32, (4, 16))
        for name, (net, cfg) in self.arms.items():
            self.assertIsNone(net.lexical)
            self.assertEqual(cfg["pkm_placement"], name)
            self.assertFalse(net.pkm.query_half_layernorm)
            for k, v in self.control.state_dict().items():
                self.assertTrue(torch.equal(net.state_dict()[k], v), k)
            opt = torch.optim.AdamW(net.parameters(), betas=(.9, .95), weight_decay=.1)
            pilot.update(net, opt, (x, x.roll(-1, 1), torch.zeros_like(x, dtype=torch.bool)), 1)
            self.assertFalse(torch.equal(net.pkm.values.weight, self.control.pkm.values.weight))

    def test_panels(self):
        held = torch.randint(1, 32, (3, 4, 512))
        held[2] = torch.arange(512)
        baseline = pair.panels(pilot, self.control, held, 2, tokens=512)
        for name, (net, cfg) in self.arms.items():
            sites = tuple(name.split("+"))
            result = placement.panels(pilot, net, held, 2, 512, sites=sites, reader=reader)
            scores = placement.endpoint(pilot, net, held, 2, sites, result, 512)
            for length in ("128", "512"):
                panel = result[length]
                self.assertEqual(panel["bypass"], baseline[length]["bypass"])
                self.assertEqual(panel["pkm"]["picks"], len(sites) * 2048 * 2 * 3)
                for site in sites:
                    self.assertEqual(panel["pkm"]["by_site"][site]["picks"], 2048 * 2 * 3)
                if name == "early+late":
                    self.assertEqual(scores[length]["late"], prior[length]["late"])
                    self.assertEqual(scores[length]["early"], baseline[length]["ce"])
                self.assertEqual(pilot.evaluate(net, held, int(length), 2, 512)["ce"], panel["ce"])
            prior = scores

    def test_wrong_cursor(self):
        data = dict(model_sha=placement.ORIGINAL, pair_sha=placement.PAIR, reader_sha=placement.READER,
                    pilot_sha=pair.PILOT, stream_revision=pair.SOURCE, train=list(range(32)),
                    held=pilot.HELD, cursor_after_4096={"a": [1]}, rows=4, micro=2,
                    steps_per_batch=128, train_length=512, balance=.01, seed=pilot.SEED,
                    phrases=False, pkm=True)
        placement.aligned(data, pilot, pair, data["train"], data["cursor_after_4096"])
        with self.assertRaisesRegex(ValueError, "cursor"):
            placement.aligned(data, pilot, pair, data["train"], {})
