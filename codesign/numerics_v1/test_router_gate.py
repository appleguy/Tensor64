import unittest
from codesign.numerics_v1.router_gate import router_gate_slice
from codesign.tick_e2e.cpsat import solve
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.spec import UnpricedService


def prices(cpu, fixed):
    values = {'gate.cpu_f32': cpu, 'gate.rsp_fixed': fixed,
              'gate.quant': 2, 'gate.writeback': 2, 'gate.submit': 2,
              'gate.table_dma': 2, 'gate.dma_in': 2, 'gate.dma_out': 2, 'gate.wait': 2,
              'gate.invalidate': 2, 'gate.dequant': 2}
    return {k: Quantity(v, 'cp0_tick', 'TEST-HYPOTHESIS', 'synthetic test') for k, v in values.items()}


class RouterGateChoiceTest(unittest.TestCase):
    def test_choices_include_conversions_and_handoffs(self):
        graph = router_gate_slice()
        a = solve(graph, prices(40, 5))
        self.assertEqual(a.choices, {'router_gate': 'rsp_q8_8'})
        self.assertEqual(a.makespan, 23)
        b = solve(graph, prices(10, 5))
        self.assertEqual(b.choices, {'router_gate': 'cpu_f32'})
        self.assertEqual(b.makespan, 10)

    def test_dma_is_padded_and_table_is_priced(self):
        graph = router_gate_slice()
        sizes = {event.id: event.size.value for event in graph.events if event.size is not None}
        self.assertEqual(sizes, {"rsp.table_dma": 1032, "rsp.dma_in": 24, "rsp.dma_out": 8})
        missing = prices(40, 5)
        del missing["gate.table_dma"]
        with self.assertRaises(UnpricedService):
            solve(graph, missing)

    def test_unpriced_fails_closed(self):
        with self.assertRaises(UnpricedService):
            solve(router_gate_slice(), {})
