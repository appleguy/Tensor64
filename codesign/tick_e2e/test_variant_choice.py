"""Variant choice flips with SYNTHETIC prices; no timing claim."""
import unittest

from .codec import dumps, loads
from .event_ir import Conversion, Event, Handoff, Graph
from .variant_choice import ROWS, build_graph, choose, default_prices, price


class VariantChoiceTest(unittest.TestCase):
    def test_choice_flips_with_prices(self):
        base = default_prices()
        choice, span, _ = choose(base)
        self.assertEqual(set(choice.values()), {'rsp_fixed'})
        self.assertEqual(span, 3 * (10 * 4 + 30))
        for row in ROWS:  # make the RSP path expensive for one row only
            prices = dict(base, **{f'{row.name}.rsp': price(1000)})
            flipped, _, _ = choose(prices)
            self.assertEqual(flipped[row.name], 'cpu_float')
            self.assertTrue(all(v == 'rsp_fixed' for k, v in flipped.items() if k != row.name))
        cheap_float = {k: price(1) if k.endswith('.float') else v for k, v in base.items()}
        self.assertEqual(set(choose(cheap_float)[0].values()), {'cpu_float'})

    def test_handoff_cost_alone_flips(self):
        prices = dict(default_prices(), **{'router_gate.send': price(500)})
        choice, _, _ = choose(prices)
        self.assertEqual(choice['router_gate'], 'cpu_float')
        self.assertEqual(choice['rms_norm'], 'rsp_fixed')

    def test_prices_labelled_synthetic(self):
        self.assertTrue(all(q.evidence_class == 'SYNTHETIC' for q in default_prices().values()))

    def test_ir_roundtrip_and_legacy_output(self):
        graph = build_graph()
        self.assertEqual(loads(dumps(graph)), graph)
        legacy = Graph((Event('a', 'a', (), (), 'test'),), complete=True)
        self.assertNotIn('conversion', dumps(legacy))
        self.assertNotIn('handoff', dumps(legacy))
        with self.assertRaises(ValueError):
            Handoff('cpu', 'cpu', 'f32', 4)
        with self.assertRaises(ValueError):
            Conversion('cpu', 'f32', ' ', 4)


if __name__ == '__main__':
    unittest.main()
