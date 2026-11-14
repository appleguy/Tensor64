import unittest
from copy import deepcopy
from pathlib import Path
import lease_model as lm


def trace(experts):
    return [(layer, experts[layer]) for _ in range(2) for layer in range(lm.LAYERS)]


def fixture(second=True, a1=1, a2=1):
    meta = dict(accepted1=a1, accepted2=a2, evaluated_second=int(second), stopped=0,
                snapshot_bytes=100, snapshot_count=6)
    traces = {0: trace([0]*lm.LAYERS)}
    if second:
        traces[1] = trace([0, 1]*5)
    return dict(metadata=meta, traces=traces)


class LeaseModelTest(unittest.TestCase):
    def test_unions_fences_and_declared_peak(self):
        out = lm.model_case(fixture())
        group = 2*lm.SHARED + 3*lm.EXPERT
        self.assertEqual(out['chain_payload_bytes_assuming_one_fetch_per_union'], 5*group)
        self.assertEqual(out['maximum_group_payload_bytes'], group)
        self.assertEqual(out['declared_components_peak_bytes'], 600+group)
        for entry in out['groups']:
            live = set()
            sizes = {}
            uses = 0
            for event in entry['events']:
                if event['op'] == 'acquire':
                    self.assertNotIn(event['region'], live)
                    live.add(event['region'])
                    sizes[event['region']] = event['bytes']
                elif event['op'] == 'read':
                    self.assertTrue(set(event['regions']) <= live)
                    uses += 1
                else:
                    self.assertIn(event['region'], live)
                    live.remove(event['region'])
                self.assertEqual(event['live_group_payload_bytes'], sum(sizes[x] for x in live))
                self.assertEqual(event['live_declared_components_bytes'], 600 + sum(sizes[x] for x in live))
            self.assertEqual(uses, 8)
            self.assertFalse(live)

    def test_rejection_keeps_wasted_candidate_and_single_skips_it(self):
        rejected = lm.model_case(fixture(a1=0, a2=0))
        accepted = lm.model_case(fixture())
        self.assertTrue(rejected['wrong_first_candidate_evaluated_and_discarded'])
        self.assertEqual(rejected['chain_payload_bytes_assuming_one_fetch_per_union'],
                         accepted['chain_payload_bytes_assuming_one_fetch_per_union'])
        single = lm.model_case(fixture(False, 0, 0))
        self.assertEqual(single['chain_payload_bytes_assuming_one_fetch_per_union'],
                         lm.LAYERS*(lm.SHARED+lm.EXPERT))
        self.assertFalse(single['wrong_first_candidate_evaluated_and_discarded'])

    def test_captured_host_cases(self):
        cases = lm.parse_log(Path(__file__).with_name('lease-routes-20261113.log'))
        self.assertEqual(set(cases), {'accept_both', 'reject_first', 'reject_second',
                                      'reject_first_eos_draft', 'reject_second_eos_draft'})
        accepted = lm.model_case(cases['accept_both'])
        rejected = lm.model_case(cases['reject_first'])
        eos = lm.model_case(cases['reject_first_eos_draft'])
        self.assertEqual(accepted['chain_payload_bytes_assuming_one_fetch_per_union'], 15272960)
        self.assertEqual(accepted['maximum_group_payload_bytes'], 3252736)
        self.assertEqual(rejected['chain_payload_bytes_assuming_one_fetch_per_union'], 15272960)
        self.assertTrue(rejected['wrong_first_candidate_evaluated_and_discarded'])
        self.assertEqual(eos['candidate_count'], 1)
        self.assertEqual(eos['chain_payload_bytes_assuming_one_fetch_per_union'], 13786880)

    def test_fail_closed_on_missing_or_changing_routes(self):
        case = fixture()
        bad = deepcopy(case); bad['traces'][1].pop()
        with self.assertRaises(ValueError): lm.model_case(bad)
        bad = deepcopy(case); bad['traces'][1][10] = (0, 2)
        with self.assertRaisesRegex(ValueError, 'differs'): lm.model_case(bad)
        bad = fixture(a1=0, a2=1)
        with self.assertRaisesRegex(ValueError, 'outcome'): lm.model_case(bad)
        bad = fixture(False, 0, 0); bad['traces'][1] = trace([0]*10)
        with self.assertRaisesRegex(ValueError, 'extra'): lm.model_case(bad)


if __name__ == '__main__':
    unittest.main()
