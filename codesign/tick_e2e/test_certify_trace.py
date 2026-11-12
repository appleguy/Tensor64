"""G3 console price audit must partition events without inventing physical data."""
import unittest

from .certify_trace import audit_coverage, source_reasons
from .event_ir import Event, Graph
from .inventory import Quantity


def q(ticks, label='ANALYTIC-from-MEASURED-PHYS'):
    return Quantity(ticks, 'cp0_tick', label, 'fixture:isolated')


class CertifyTraceTest(unittest.TestCase):
    def setUp(self):
        self.events = (
            Event('one', 'pi_weight', (), ('pi',), 'measured:pi', 'ref.one'),
            Event('two', 'rsp_submit', ('one',), ('cpu',), 'guest:submit', 'ref.two'),
            Event('three', 'sp_input_dma_sums', ('two',), ('sp_dma',),
                  'guest:short_dma', 'ref.three',
                  Quantity(32, 'byte', 'SOURCE-CODE', 'fixture')),
            Event('end', 'marker', ('three',), (), 'marker'),
        )

    def test_partition_and_no_fabricated_zero(self):
        graph = Graph(self.events, omissions=('cross-token ring owner',))
        base = {'one': q(12)}
        candidate = {'one': base['one'], 'two': q(4, 'OBSERVED-PHYS-CONDITIONAL-UPPER')}
        out = audit_coverage(graph, base, candidate)
        self.assertEqual((out['total_events'], out['zero_service_events'],
                          out['catalog_priced'], out['candidate_priced'],
                          out['remaining_unpriced']), (4, 1, 1, 1, 1))
        self.assertEqual('three', out['remaining_groups'][0]['example_id'])
        self.assertIn('Sub-512', out['remaining_groups'][0]['reason'])
        self.assertEqual('UNCERTIFIED', out['status'])
        self.assertTrue(out['coverage_sum_verified'])
        self.assertFalse(out['certificate_valid'])

    def test_nonexclusive_candidate_does_not_mint_certificate(self):
        complete = Graph(self.events)
        base = {'one': q(12), 'three': q(60)}
        candidates = dict(base, two=q(3, 'MEASURED-PHYS-INSITU-CANDIDATE'))
        out = audit_coverage(complete, base, candidates)
        self.assertEqual(0, out['remaining_unpriced'])
        self.assertFalse(out['certificate_valid'])
        self.assertEqual(1, out['candidate_priced'])

    def test_only_truly_complete_priced_graph_is_eligible(self):
        graph = Graph(self.events)
        prices = {e.id: q(4) for e in graph.events if e.service_ref is not None}
        result = audit_coverage(graph, prices, dict(prices))
        self.assertTrue(result['certificate_valid'])
        self.assertEqual('ELIGIBLE_FOR_INDEPENDENT_VALIDATION', result['status'])

    def test_unknown_source_keeps_reason(self):
        self.assertIn('no matching isolated physical service',
                      source_reasons('routed_op', ('cpu',), 'unknown guest'))


if __name__ == '__main__':
    unittest.main()
