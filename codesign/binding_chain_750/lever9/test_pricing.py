"""Regression checks for the physical-vs-modeled ownership accounting boundary."""
from dataclasses import replace
import unittest
from types import SimpleNamespace

from .price_schedule import alternative_report, heldout, memory, split_memory, split_front_policy, pi_metrics, TICKS_PER_MS


class PricingTest(unittest.TestCase):
    def test_inclusive_pi_window_does_not_become_busy_service(self):
        def span(event,start,end):
            return SimpleNamespace(event_id=event,start=start*TICKS_PER_MS,end=end*TICKS_PER_MS)
        result=pi_metrics([span('t0.load00.shared',0,10),
                           span('t0.load00.expert_allowed',40,40),
                           span('t0.load00.expert',40,45)])
        row=result['per_token'][0]
        self.assertEqual(row['pi_service_ms'],15)
        self.assertEqual(row['shared_to_expert_residence_ms'],45)
        self.assertEqual(row['rear_eligibility_wait_ms'],30)
        self.assertEqual(row['expert_issue_after_eligible_ms'],0)

    def test_failed_historical_variant_blocks_timing_trust(self):
        physical={'lever7_split_ring':{'physical_abba':{'observed_delta_ms':120.6228235},
                  'frozen_prediction_ms':2.793899,'re_predicted_delta_ms':49.1723093,
                  're_prediction_error_ms':-71.4505142}}
        models={'baseline_3x3':{'mean_last_three_cadence_ms':794.6918613},
                'failed_4x2':{'mean_last_three_cadence_ms':843.8641707}}
        result=heldout(physical,models)
        self.assertFalse(result['gate_passed'])
        self.assertGreater(result['absolute_error_ms'],70)
        self.assertFalse(result['gate_is_sufficient_for_certification'])

    def test_four_fronts_three_rears_require_real_reclamation(self):
        result=memory(4,3)
        self.assertEqual(result['hard_margin_bytes'],-105684)
        self.assertFalse(result['feasible_without_more_reclamation'])
        self.assertFalse(result['measured_variant_peak'])
        self.assertTrue(memory(4,3,105684)['feasible_without_more_reclamation'])

    def test_split_budget_and_prefix_hold_are_accounted_separately(self):
        result=split_memory()
        self.assertEqual(result['ring_delta_bytes'],685184)
        self.assertEqual(result['projected_peak_bytes'],8264768)
        self.assertEqual(result['hard_margin_bytes'],92460)
        def span(event,start,end):
            return SimpleNamespace(event_id=event,start=start*TICKS_PER_MS,end=end*TICKS_PER_MS)
        metric=pi_metrics([span('t0.load00.prefix',0,3),span('t0.load00.tail',13,23),
                           span('t0.load00.shared',23,23),span('t0.load00.expert_allowed',30,30),
                           span('t0.load00.expert',30,35)])['per_token'][0]
        self.assertEqual(metric['pi_service_ms'],18)
        self.assertEqual(metric['prefix_to_tail_dispatch_ms'],10)
        self.assertEqual(metric['rear_eligibility_wait_ms'],7)
        self.assertEqual(metric['shared_to_expert_residence_ms'],35)


    def test_prefix_reuse_keeps_later_output_weight_lease(self):
        from codesign.tick_e2e.event_ir import Event, Graph, Lease
        from codesign.tick_e2e.inventory import Quantity
        def event(name,deps=(),reads=(),writes=(),dma=False):
            return Event(name,'pi_weight' if dma else 'fence',deps,('pi',) if dma else (),
                         'fixture',name if dma else None,
                         Quantity(883328,'byte','FIXTURE','fixture') if dma else None,reads,writes)
        events=(event('t0.load00.shared',writes=('ring0.shared@0',),dma=True),
                event('t0.p02.q.complete',('t0.load00.shared',),reads=('ring0.shared@0',)),
                event('t0.p02.rope_kv',('t0.p02.q.complete',)),
                event('t0.p02.o.execute',('t0.p02.rope_kv',),reads=('ring0.shared@0',)),
                event('t0.p02.shared_retired',('t0.p02.o.execute',)),
                event('t0.load03.shared',writes=('ring3.shared@0',),dma=True),
                event('t0.p07.q.complete',('t0.load03.shared',),reads=('ring3.shared@0',)),
                event('t0.p07.rope_kv',('t0.p07.q.complete',)),
                event('t0.p07.shared_retired',('t0.p07.rope_kv',)))
        graph=Graph(events,(Lease('ring0.shared',0,'t0.load00.shared','t0.p02.shared_retired'),
                            Lease('ring3.shared',0,'t0.load03.shared','t0.p07.shared_retired')))
        split=split_front_policy(graph)
        by_id={e.id:e for e in split.events}
        self.assertIn('t0.p02.prefix_release_poll',by_id['t0.load03.prefix'].prerequisites)
        self.assertEqual(by_id['t0.p02.o.execute'].reads,('ring0.tail@0',))
        # A plausible bad patch that calls the whole front free after Q is rejected.
        bad=tuple(replace(e,reads=('ring0.prefix@0',)) if e.id=='t0.p02.o.execute' else e
                  for e in split.events)
        with self.assertRaisesRegex(ValueError,'access outside lease lifetime'):
            Graph(bad,split.leases)
        # The three-slot wrap cannot be issued without the old Q reader fence.
        bad=tuple(replace(e,prerequisites=()) if e.id=='t0.load03.prefix' else e
                  for e in split.events)
        with self.assertRaisesRegex(ValueError,'region reused before prior release'):
            Graph(bad,split.leases)


    def test_slower_full_ring_stops_more_complex_candidate(self):
        selected={'scenarios':{'candidate_prefix3_tail4_expert3':{
            'extra_unpriced_release_polls_per_token':10,'mean_last_three_cadence_ms':775.7314987},
            'baseline_3x3':{'mean_last_three_cadence_ms':794.6918613}}}
        result=alternative_report({'mean_last_three_cadence_ms':797.485760},selected)
        self.assertFalse(result['followup_warranted'])
        self.assertLess(result['conditional_gain_over_selected_ms'],0)
        self.assertTrue(result['not_a_hardware_bound'])
        self.assertFalse(result['certified'])


if __name__=='__main__':unittest.main()
