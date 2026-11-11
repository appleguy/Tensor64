import json
from pathlib import Path
import unittest

from codesign.numerics_v1.guest_inventory import generate
from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.service_catalog import price_graph


class GuestInventoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = generate()

    def test_exact_graph_and_price_coverage(self):
        graph = compile_g3_reference()
        prices = price_graph(graph)
        events = self.doc['events']
        self.assertEqual([e['id'] for e in events], [e.id for e in graph.events])
        self.assertEqual(self.doc['priced_event_count'], len(prices.prices))
        self.assertEqual(self.doc['unpriced_service_count'], len(prices.unpriced))
        self.assertEqual(len(events), sum(self.doc[k] for k in
                         ('priced_event_count', 'unpriced_service_count', 'no_service_count')))
        for event, source in zip(events, graph.events):
            self.assertEqual(event['prerequisites'], list(source.prerequisites))
            group = self.doc['groups'][event['group']]
            self.assertEqual((group['operation'], group['source']), (source.operation, source.source))
            self.assertEqual(event['price_state'] == 'priced', event['id'] in prices.prices)
        self.assertIsNone(self.doc['wall_time_coverage'])
        self.assertFalse(self.doc['complete'])

    def test_generated_current(self):
        path = Path(__file__).with_name('guest_inventory.json')
        self.assertEqual(json.loads(path.read_text()), self.doc)


if __name__ == '__main__':
    unittest.main()
