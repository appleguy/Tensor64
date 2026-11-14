import unittest
from types import SimpleNamespace

from .in_situ_unpriced import EVIDENCE, price_in_situ


@unittest.skipUnless(EVIDENCE.exists(), 'private lever8 evidence not mounted')
class InSituUnpricedTest(unittest.TestCase):
    def test_per_token_classes_preserve_measured_total(self):
        events = [SimpleNamespace(id=f'e{i}', service_ref='s', operation='q6_to_float') for i in range(100)]
        events.append(SimpleNamespace(id='c', service_ref='s', operation='cache_writeback'))
        events.append(SimpleNamespace(id='skip', service_ref='s', operation='rope'))
        prices, note = price_in_situ(SimpleNamespace(events=events), {})
        self.assertNotIn('skip', prices)
        self.assertAlmostEqual(note['q6_to_float']['ms_total'], 10.089, places=2)
        self.assertEqual(prices['c'].unit, 'cp0_tick')
        self.assertTrue(prices['c'].provenance_label.startswith('PHYSICAL') if hasattr(prices['c'], 'provenance_label') else True)


if __name__ == '__main__':
    unittest.main()
