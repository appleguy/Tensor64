import unittest
from .event_ir import Event, Quantity
from .group_pricing import (G3_SIM, interpolate, price_group_event, sp_dma_leave_one_size_out, sp_dma_ticks, spin_rows)
from .service_catalog import price_graph, G3_PI_SOURCE
from .g3_recipe import compile_g3_reference
from .full_expansion import expand_all


def ev(op, size, resources, eid='p00.x', source=G3_PI_SOURCE):
    return Event(eid, op, (), resources, source, 'a', Quantity(size, 'byte', 'MEASURED', 's', 'c', 'n') if size else None)


class GroupPricingTest(unittest.TestCase):
    def test_interpolation_and_bounds(self):
        self.assertEqual(interpolate([(8, 10), (16, 20)], 12), 15)
        self.assertIsNone(sp_dma_ticks('to_dmem', 8192, 'lower'))
        lo, hi = sp_dma_ticks('to_dmem', 96, 'lower')[0], sp_dma_ticks('to_dmem', 96, 'upper')[0]
        self.assertLessEqual(lo, hi)

    def test_exact_spin_row_is_not_interpolated(self):
        size = spin_rows('from_dmem')[3][0]
        self.assertIn('ANALYTIC', sp_dma_ticks('from_dmem', size, 'lower')[1])

    def test_sp_dma_priced_and_scales_2d_excluded(self):
        q = price_group_event(ev('sp_output_dma', 640, ('sp_dma',)), 'lower')
        self.assertEqual(q.unit, 'cp0_tick'); self.assertGreater(q.value, 0)
        self.assertIsNone(price_group_event(ev('sp_input_dma_scales_2d', 640, ('sp_dma',)), 'lower'))

    def test_cpu_groups(self):
        for op, size in (('cache_invalidate', 640), ('cache_invalidate', 2560), ('cache_writeback', 1280), ('unpack_dots', 2560)):
            self.assertGreater(price_group_event(ev(op, size, ('cpu',)), 'lower').value, 0, op)
        q = price_group_event(ev('cache_invalidate', None, ('cpu',), 'p03.eg.invalidate'), 'lower')
        self.assertGreater(q.value, 0)
        q = price_group_event(ev('cpu', None, ('cpu',), 'p00.swiglu_shared', G3_SIM), 'lower')
        self.assertGreater(q.value, 0)
        self.assertIsNone(price_group_event(ev('q6_to_float', 640, ('cpu',)), 'lower'))

    def test_invalid_profile(self):
        with self.assertRaises(ValueError):
            price_group_event(ev('sp_output_dma', 64, ('sp_dma',)), 'median')

    def test_heldout_errors_reported(self):
        for d in ('to_dmem', 'from_dmem'):
            errs = sp_dma_leave_one_size_out(d)
            self.assertTrue(errs); self.assertLess(max(x['relative_error'] for x in errs), 0.25)

    def test_default_price_graph_unchanged_and_opt_in_reduces_unpriced(self):
        graph = expand_all(compile_g3_reference(), overlap=True)
        base = price_graph(graph)
        opt = price_graph(graph, group_profile='lower')
        self.assertLess(len(opt.unpriced), len(base.unpriced))
        self.assertTrue(set(base.prices) <= set(opt.prices))
        self.assertTrue(all(base.prices[k] == opt.prices[k] for k in base.prices))
        with self.assertRaises(ValueError):
            price_graph(graph, group_profile='bogus')


if __name__ == '__main__':
    unittest.main()
