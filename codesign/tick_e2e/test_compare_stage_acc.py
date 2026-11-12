import unittest

from .compare_stage_acc import _fit_attention_value_residual
from .event_ir import Event, Graph
from .inventory import Quantity
from .token_triage import TICKS_PER_MS


class CompareStageAccTests(unittest.TestCase):
    def test_v_stage_subtracts_priced_unpack_and_fits_reduction_events(self):
        events = (
            Event('p00.attention.value.first_invalidate', 'cache_invalidate', (), ('cpu',), 'src', 'svc.a'),
            Event('p00.attention.value0.unpack_first', 'unpack_dots', (), ('cpu',), 'src', 'svc.b'),
            Event('p00.attention.value0.reduce', 'checked_ordered_add', (), ('cpu',), 'src', 'svc.c'),
            Event('p00.attention.value1.reduce', 'checked_ordered_add', (), ('cpu',), 'src', 'svc.d'),
            Event('p00.attention.finish', 'attention_finish', (), ('cpu',), 'src', 'svc.e'),
        )
        graph = Graph(events)
        baseline = {
            events[0].id: Quantity(10, 'cp0_tick', 'test', 'test'),
            events[1].id: Quantity(20, 'cp0_tick', 'test', 'test'),
        }
        prices = {}
        stages = {'attn_V_unpack_sum': {'ms': 47 / TICKS_PER_MS}}

        fit = _fit_attention_value_residual(graph, baseline, prices, stages)

        self.assertAlmostEqual(30, fit['already_priced_ms'] * TICKS_PER_MS)
        self.assertAlmostEqual(17, fit['residual_ms'] * TICKS_PER_MS)
        self.assertEqual(2, fit['events'])
        self.assertEqual([9, 8], [prices[e.id].value for e in events[2:4]])
        self.assertNotIn(events[4].id, prices)


if __name__ == '__main__':
    unittest.main()
