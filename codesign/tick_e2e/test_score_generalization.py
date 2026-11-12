"""Scratch regression: no unsupported cases counted as <3% heldout PASS."""
import json
from pathlib import Path
import os
import unittest

class GeneralizationScoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d=Path(os.environ.get('TICK_STUDY_OUTPUT',
               '/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-tick-heldout-turn3-20261111'))
        cls.d=d
        cls.score=json.loads((d/'HELDOUT_SCORES.json').read_text())
        cls.pred=json.loads((d/'BLIND_PREDICTIONS.json').read_text())
        cls.ring=json.loads((d/'RING_PREDICTIONS.json').read_text())
        cls.by_id={r['id']:r for r in cls.score['rows']}
    def test_ordered_scoring_and_no_target_fitting(self):
        self.assertTrue(self.score['scored_after_prediction'])
        self.assertEqual(len(self.pred['scenarios']),5)
        self.assertEqual(len(self.ring['scenarios']),4)
        self.assertEqual(self.pred['pi_fits']['dom1_ctrl_5_5_15_1'],['54.429','3.162714'])
        for s in self.pred['scenarios']+self.ring['scenarios']:
            self.assertNotIn('reference_ms_per_token',s)
    def test_same_fast_target_within_three_does_not_prove_variation(self):
        self.assertTrue(self.score['within_3pct_same_fast_geometry_all'])
        self.assertEqual(self.score['eligible_same_fast_geometry_count'],7)
        self.assertFalse(self.score['independent_configuration_diversity_proven'])
        self.assertFalse(self.score['ring_topology_fit_proven'])
    def test_no_target_runtime_calibration_or_prospective_claim(self):
        self.assertFalse(self.score['prospectively_blind_configuration_validation'])
        for r in self.score['rows']:
            self.assertFalse(r['runtime_token_wall_used_to_fit_any_service_price'])
            self.assertFalse(r['prospectively_preregistered_unseen_holdout'])
            self.assertTrue(r['physical_result_known_to_study_before_scoring'])
    def test_three_distinct_trace_costs_cannot_be_one_parameter(self):
        self.assertEqual(self.by_id['full_event_ABBA_instrumented']['applicability'],'unsupported')
        self.assertEqual(self.by_id['full_event_ABBA_plain']['applicability'],
                         'eligible_same_fast_three_slot_geometry')

    def test_ring_and_slow_pi_generalization_fail(self):
        for k in ('split_ring_3shared_2expert','ring_two_full_slots'):
            r=self.by_id[k]
            self.assertEqual(r['applicability'],'opt_in_ring_structural_only_not_layout')
            self.assertGreater(abs(r['numerical_comparisons']['ring_upper_structural']['relative_error_percent']),3)
        s=self.by_id['trained_slow_dom1']
        self.assertGreater(s['numerical_comparisons']['control_pi_upper_sensitivity']['relative_error_percent'],3)
    def test_instrumented_alignment_tokenizer_unmodeled(self):
        for k in ('tick_bound_instrumented','real_schedule_A1','alignment4096_1',
                  'cart_tokenizer_t64_tok_sc64_128_a1','dense_G5x2xR2_separate_model'):
            r=self.by_id[k]
            self.assertEqual(r['applicability'],'unsupported')
            self.assertIsNone(r['predicted_ms'])
            self.assertIsNone(r['relative_error_percent'])
            self.assertIn('INVALID_reuse_default_upper_error_percent',r)
    def test_distinct_dense_event_sim_is_not_tick(self):
        r=self.by_id['dense_G5x2xR2_separate_model']
        self.assertEqual(r['other_model_prediction_ms'],836.201)
        self.assertEqual(r['observed_ms'],835.497)
    def test_exact_model_isolated_from_physical_receipts(self):
        p=Path(__file__).parent
        for name in ('predict_generalization.py','predict_ring_holdouts.py'):
            txt=(p/name).read_text()
            for forbidden in ('777.092','778.213','928.643','894.050','1109.288',
                              't64_gate_guest_fast_profile_counter_final'):
                self.assertNotIn(forbidden,txt)

if __name__=='__main__':
    unittest.main()
