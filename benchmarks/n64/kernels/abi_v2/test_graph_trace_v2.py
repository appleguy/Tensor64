import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""Tests for proposed graph control order, not arithmetic or target parity."""
import unittest
from benchmarks.n64.kernels.abi_v2.graph_trace_v2 import trace, forward_trace


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(n_groups=2, n_physical_layers=2, loops_per_group=[2, 2],
                        loops=2, route_mode='per_layer', kv_share_loops=True,
                        engram_after_step=0, loop_gate=True)

    def test_deferred_route_then_reuse(self):
        events = trace(self.cfg, 'early_layer')
        names0 = [event[0] for event in events if event[1] == 0]
        self.assertEqual(names0, ['step_embed', 'attn_norm', 'attention', 'attention_residual',
                                  'ffn_norm', 'shared_ffn', 'set_source', 'route_early_layer',
                                  'experts', 'ffn_residual', 'engram'])
        self.assertLess(events.index(('route_early_layer', 1, 1)), events.index(('attention', 1, 1)))
        self.assertIn(('route_reuse', 2, 0), events)
        self.assertIn(('attention_reuse_kv', 2, 0), events)
        self.assertEqual([e[1] for e in events if e[0] == 'loop_gate'], [2, 6])
        self.assertEqual(sum(e[0] == 'set_source' for e in events), 1)

    def test_present_and_previous_token_routes(self):
        for mode, present in [('early_layer', True), ('prev_token', False), ('none', False)]:
            events = trace(self.cfg, mode, present)
            self.assertNotIn('set_source', [e[0] for e in events])
            self.assertLess(events.index(('route_' + mode, 0, 0)), events.index(('attention', 0, 0)))
        self.cfg['route_mode'] = 'per_step'
        self.assertFalse(any(e[0] == 'route_reuse' for e in trace(self.cfg, 'prev_token')))
        with self.assertRaises(ValueError):
            trace(self.cfg, 'unknown')

    def test_forward_boundaries_and_head_modes(self):
        for rank, suffix in ((None, ['final_norm', 'head_tied']),
                             (32, ['final_norm', 'head_a', 'head_b'])):
            self.cfg['head_rank'] = rank
            names = [event[0] for event in forward_trace(self.cfg, 'none')]
            self.assertEqual(names[:2], ['input_embedding', 'rotary_tables'])
            self.assertEqual(names[-len(suffix):], suffix)
            features = [event[0] for event in forward_trace(self.cfg, 'none', return_head_features=True)]
            self.assertEqual(features[-2:], ['final_norm', 'head_features'])
        self.cfg['eval_head_fp16'] = True
        with self.assertRaises(ValueError):
            forward_trace(self.cfg, 'none', return_head_features=True)
        with self.assertRaises(ValueError):
            forward_trace(self.cfg, 'none', return_head_features=1)


if __name__ == '__main__':
    unittest.main()
