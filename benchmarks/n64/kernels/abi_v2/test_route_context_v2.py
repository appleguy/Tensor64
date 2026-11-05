"""Synthetic lookahead row assembly; normalization belongs to the caller."""
import unittest
import torch
from benchmarks.n64.kernels.abi_v2.route_context_v2 import shifted
from benchmarks.n64.kernels.abi_v2.graph_trace_v2 import trace


class RouteContextTests(unittest.TestCase):
    def test_independent_batch_shift(self):
        default = [0.5, -0.25, 3.0]
        for batch, length in ((1, 1), (2, 1), (2, 4)):
            prior = torch.arange(batch * length * 3, dtype=torch.float32).reshape(batch, length, 3) / 7
            expected = torch.cat((torch.tensor(default).expand(batch, 1, 3), prior[:, :-1]), dim=1)
            self.assertEqual(shifted(default, batch, length, prior.tolist()), expected.tolist())
            self.assertEqual(shifted(default, batch, length), [[default] * length for _ in range(batch)])

    def test_validation_and_trace(self):
        with self.assertRaises(ValueError):
            shifted([1], 2, 2, [[[1], [2]]])
        cfg = dict(n_groups=1, n_physical_layers=1, loops_per_group=[1], loops=1,
                   route_mode='per_layer', kv_share_loops=True, engram_after_step=0)
        names = [e[0] for e in trace(cfg, 'prev_token_early')]
        self.assertLess(names.index('set_source'), names.index('route_prev_token_early'))
        self.assertLess(names.index('route_prev_token_early'), names.index('experts'))
