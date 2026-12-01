"""Source-bound checks of lookahead context assembly, not numerical parity."""
import hashlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
SOURCE = ROOT / 'experiments/t64_quality/moe_lookahead.py'
EXPECTED = '8d2e0dfb47524121bb67c68bbdd2bc0bbb7e4c26c4623b2dd6ee6d3c88126ab0'
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.moe_lookahead import LookaheadRouting, RouteCtx
from route_context_v2 import shifted
from graph_trace_v2 import trace


class RouteContextTests(unittest.TestCase):
    def test_against_training_sources(self):
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), EXPECTED)
        default = [0.5, -0.25, 3.0]
        for mode in ('prev_token', 'prev_token_early'):
            cfg = SimpleNamespace(moe_route_source=mode, d_model=3, rms_norm_eps=1e-5)
            module = LookaheadRouting(cfg)
            with torch.no_grad():
                module.default_h.copy_(torch.tensor(default))
            for b, s in ((1, 1), (2, 1), (2, 4)):
                values = torch.arange(b * s * 3, dtype=torch.float32).reshape(b, s, 3) / 7
                if mode == 'prev_token':
                    for prior in (None, values):
                        result = module.shifted(prior, b, s).reshape(b, s, 3)
                        expected = shifted(default, b, s, None if prior is None else prior.tolist())
                        self.assertTrue(torch.equal(result, torch.tensor(expected)))
                else:
                    ctx = RouteCtx()
                    module.set_source(ctx, values)
                    normalized = module.early_norm(values).detach().tolist()
                    expected = shifted(default, b, s, normalized)
                    self.assertTrue(torch.equal(ctx.source.reshape(b, s, 3), torch.tensor(expected)))
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), EXPECTED)

    def test_validation_and_trace(self):
        with self.assertRaises(ValueError):
            shifted([1], 2, 2, [[[1], [2]]])
        cfg = dict(n_groups=1, n_physical_layers=1, loops_per_group=[1], loops=1,
                   route_mode='per_layer', kv_share_loops=True, engram_after_step=0)
        names = [e[0] for e in trace(cfg, 'prev_token_early')]
        self.assertLess(names.index('set_source'), names.index('route_prev_token_early'))
        self.assertLess(names.index('route_prev_token_early'), names.index('experts'))


if __name__ == '__main__':
    unittest.main()
