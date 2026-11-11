import random
import struct
import unittest
from codesign.numerics_v1.router_gate import router_gate_slice, solve_allowed
from codesign.numerics_v1.route_preserving import route_preserving
from codesign.numerics_v1.fixed_gate import gate_q8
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

    def test_quality_filtered_choices_and_costs(self):
        cost = prices(40, 5)
        cost['gate.argmax_f32'] = Quantity(3, 'cp0_tick', 'TEST-HYPOTHESIS', 'synthetic test')
        result = solve_allowed(cost, ['cpu_f32', 'rsp_preserve_route'])
        self.assertEqual(result.choices, {'router_gate': 'rsp_preserve_route'})
        self.assertEqual(result.makespan, 26)
        cost['gate.cpu_f32'] = Quantity(10, 'cp0_tick', 'TEST-HYPOTHESIS', 'synthetic test')
        self.assertEqual(solve_allowed(cost, ['cpu_f32','rsp_preserve_route']).choices, {'router_gate':'cpu_f32'})
        self.assertEqual(solve_allowed(cost, ['cpu_f32']).makespan, 10)
        del cost['gate.argmax_f32']
        self.assertEqual(solve_allowed(cost, ['cpu_f32']).makespan, 10)
        with self.assertRaises(UnpricedService): solve_allowed(cost, ['cpu_f32','rsp_preserve_route'])
        with self.assertRaises(ValueError): solve_allowed(cost, [])

    def test_float_route_survives_quantized_tie(self):
        values = [0.0, 0.0001, -1.0]
        q = [round(v*256) for v in values]
        self.assertEqual(gate_q8(q)[0], 0)
        index, gate = route_preserving(values)
        self.assertEqual(index, 1)
        self.assertEqual(gate, gate_q8(q)[1])
        for invalid in ([0.0,0.0], [1.0,1.0+1e-8], [float('nan')], [128.0], []):
            with self.assertRaises(ValueError): route_preserving(invalid)

    def test_route_preserving_randomized_f32(self):
        rng = random.Random(1996)
        for _ in range(500):
            values = [struct.unpack('>f', struct.pack('>f', rng.uniform(-20, 20)))[0] for _ in range(10)]
            if values.count(max(values)) != 1:
                continue
            index, gate = route_preserving(values)
            self.assertEqual(index, values.index(max(values)))
            q = [round(v*256) for v in values]
            self.assertEqual(q[index], max(q))
            self.assertEqual(gate, gate_q8(q)[1])

    def test_unpriced_fails_closed(self):
        with self.assertRaises(UnpricedService):
            solve(router_gate_slice(), {})
