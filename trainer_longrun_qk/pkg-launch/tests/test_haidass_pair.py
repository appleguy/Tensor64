"""Small CPU checks for matched initialization, PKM use and continuation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import haidass_pair as study
from experiments import recurrent_moe as ref
from experiments import recurrent_pilot as pilot


class HaidassTest(unittest.TestCase):
    def setUp(self):
        self.cfg = ref.Config.haidass(vocab=32, width=16, head_dim=4, dense_width=24,
                                     expert_width=12, experts=4, top=2, hash_rows=37,
                                     hash_rank=4, pkm_heads=2, half_keys=5, half_dim=3,
                                     picks=3, value_width=7, q_heads=4, kv_heads=4)
        self.pair = study.models(ref, self.cfg, pilot.SEED)

    def test_pilot_initializations(self):
        for name, model in self.pair.items():
            old = pilot.pair(ref, [self.cfg, self.cfg], pkm=name == "on", phrases=False)[0][0]
            self.assertIsNone(model.lexical)
            for k, v in old.state_dict().items():
                self.assertTrue(torch.equal(v, model.state_dict()[k]), k)

    def test_panels(self):
        held = torch.randint(1, 32, (3, 4, 512))
        held[2] = torch.arange(512)
        net = self.pair["on"]
        memory = net.pkm
        result = study.panels(pilot, net, held, 2, tokens=512)
        self.assertIs(net.pkm, memory)
        for length in (128, 512):
            read = result[str(length)]
            self.assertEqual(read["pkm"]["picks"], 2048 * 2 * 3)
            control = pilot.evaluate(self.pair["off"], held, length, 2, tokens=512)
            self.assertEqual(read["bypass"], control)

    def test_resume(self):
        batch = pilot.windows(torch.randint(1, 32, (3, 4, 8)), 8)
        net = self.pair["on"]
        opt = torch.optim.AdamW(net.parameters())
        pilot.update(net, opt, batch, 1)
        with tempfile.TemporaryDirectory() as folder, patch.object(study, "SAVES", (1,)):
            path = Path(folder) / "state.pt"
            study.save(path, net, opt, 1, {"seed": 1}, [])
            rng = torch.get_rng_state()
            pilot.update(net, opt, batch, 2)
            new = study.models(ref, self.cfg, 22)["on"]
            new_opt = torch.optim.AdamW(new.parameters())
            self.assertEqual(study.restore(path, new, new_opt, {"seed": 1}), (1, []))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            pilot.update(new, new_opt, batch, 2)
            for k, v in new.state_dict().items():
                self.assertTrue(torch.equal(v, net.state_dict()[k]), k)
            with self.assertRaises(ValueError):
                study.restore(path, new, new_opt, {"seed": 2})
