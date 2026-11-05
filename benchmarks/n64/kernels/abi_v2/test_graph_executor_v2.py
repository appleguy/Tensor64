import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""Host orchestration tests; these do not validate model arithmetic."""
import unittest

from benchmarks.n64.kernels.abi_v2.graph_executor_v2 import execute
from benchmarks.n64.kernels.abi_v2.graph_trace_v2 import forward_trace


class GraphExecutorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(n_groups=1, n_physical_layers=2, loops_per_group=[2],
                        loops=2, route_mode='per_layer', kv_share_loops=True,
                        engram_after_step=0, loop_gate=True, head_rank=2)

    def test_executes_every_event_in_order_and_threads_result(self):
        events = forward_trace(self.cfg, 'early_layer')
        operations = {name: (lambda state, step, identity, name=name:
                             state + [(name, step, identity)])
                      for name, _, _ in events}
        self.assertEqual(execute(self.cfg, 'early_layer', [], operations), events)
        self.assertIn(('route_reuse', 2, 0), events)
        self.assertIn(('attention_reuse_kv', 2, 0), events)

    def test_missing_late_binding_rejected_before_any_callback(self):
        events = forward_trace(self.cfg, 'none')
        called = []
        def operation(state, step, identity):
            called.append((step, identity))
            return state
        operations = {name: operation for name, _, _ in events}
        del operations['head_b']
        with self.assertRaisesRegex(ValueError, 'head_b'):
            execute(self.cfg, 'none', None, operations)
        self.assertEqual(called, [])
        operations['head_b'] = None
        with self.assertRaisesRegex(ValueError, 'head_b'):
            execute(self.cfg, 'none', None, operations)
        self.assertEqual(called, [])

    def test_mute_and_feature_path_only_require_reachable_bindings(self):
        events = forward_trace(self.cfg, 'none', engram_muted=True,
                               return_head_features=True)
        operations = {name: (lambda state, step, identity: state + 1)
                      for name, _, _ in events}
        self.assertNotIn('engram', operations)
        self.assertNotIn('head_b', operations)
        self.assertEqual(execute(self.cfg, 'none', 0, operations,
                                 engram_muted=True, return_head_features=True), len(events))


if __name__ == '__main__':
    unittest.main()
