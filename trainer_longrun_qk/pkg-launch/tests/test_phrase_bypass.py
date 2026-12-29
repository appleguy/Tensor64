"""Read-only phrase bypass against a small explicit lexical=False reference."""
from dataclasses import asdict
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from experiments import haidass_pair as pair
from experiments import phrase_bypass as study
from experiments import recurrent_moe as ref
from experiments import recurrent_pilot as pilot


class FrozenPhrases(unittest.TestCase):
    def test_bypass(self):
        for layout in (ref.Config.haidass, ref.Config.v6):
            cfg = layout(vocab=32, width=16, head_dim=4, dense_width=24, expert_width=12,
                         experts=4, top=2, bigrams=32, trigrams=64, hash_rows=37, hash_rank=4)
            net = ref.RecurrentMoE(cfg, lexical_hash=True)
            x = torch.randint(1, 32, (2, 16))
            expected = net(x, lexical=False)[0].detach()
            ident = dict(config=asdict(cfg), phrases=True, pkm=False, held=pilot.HELD,
                         pilot_sha=pair.PILOT, model_sha=pair.MODEL, pair_sha=study.PAIR,
                         reference_sha=study.REFERENCE, torch=str(torch.__version__), device="cpu")
            native = dict(targets=65536, ce=2., by_domain=dict.fromkeys(pilot.DOMAINS, 2.))
            report = dict(step=4096, arm="test", held={"128": native, "512": native})
            state = dict(identity=ident, step=4096, reports=[report], model=net.state_dict())

            def evaluate(model, held, length, top, tokens):
                self.assertIsNone(model.lexical)
                self.assertIs(model.head.weight, model.embed.weight)
                torch.testing.assert_close(model(held)[0], expected)
                return dict(targets=65536, ce=2.5, by_domain=dict.fromkeys(pilot.DOMAINS, 2.5),
                            active=32, min_hits=1, max_hits=2, routes=[])

            with patch.object(torch, "load", return_value=state), \
                    patch.object(torch.cuda, "get_device_name", return_value="cpu"), \
                    patch.object(ref.RecurrentMoE, "cuda", lambda m: m), \
                    patch.object(pilot, "evaluate", evaluate):
                _, scores = study.score(Path("test.pt"), ref, pilot, pair, x)
                self.assertEqual([v["delta"] for v in scores.values()], [.5, .5])
                state["step"] = 2048
                with self.assertRaises(ValueError):
                    study.score(Path("test.pt"), ref, pilot, pair, x)
