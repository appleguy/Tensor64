"""Pure preregistration/ABBA check, with no console or hardware dependency."""
import unittest

from .heldout_preregister import evaluate_one, preregister


class PreregistrationTest(unittest.TestCase):
    def setUp(self):
        self.l3 = {'rungs': {'a_vsum': {
            'delta_tick_ms': -0.8, 'off_tick_ms': 781, 'on_tick_ms': 780.2,
            'physical_anchor_conditional_ms': 783.0}},
            'physical_baseline_ms': 783.8,
            'v_cpu_work_removed_if_exposed_ms': 5.2,
            'unpriced_events_zero_diagnostic': 61000,
            'uncertainty': 'unpriced'}
        self.l6 = {'scenarios': [{'long_gap_recovered_fraction': 0,
                                 'new_unhidden_cpu_ms': 0, 'projected_wall_ms': 783.8}],
                   'tick_four_slot_cadence_gain_ms': 0.0,
                   'observed_trace_stable_mean': {'ring_nontransfer_ms': 78.3}}

    def test_pinned_predictions_do_not_turn_unobserved_gap_into_savings(self):
        result = preregister(self.l3, self.l6)
        self.assertEqual(-0.8, result['lever3_vsum']['predicted_delta_on_minus_off_ms'])
        self.assertIsNone(result['lever6_route_wakeup']['predicted_delta_on_minus_off_ms'])
        self.assertTrue(result['lever6_route_wakeup']['observed_nontransfer_is_NOT_PI_idle'])
        self.assertIsNone(result['lever3_vsum']['uncertainty_interval_ms'])

    def test_abba_delta_and_conditional_model_residual(self):
        pred = preregister(self.l3, self.l6)['lever3_vsum']
        arms = [{'arm': arm, 'tokens': 128, 'crc_parity': True, 'token_ms': ms}
                for arm, ms in zip('ABBA', (783, 782, 782, 783))]
        output = evaluate_one(pred, arms)
        self.assertEqual(-1.0, output['observed_delta_on_minus_off_ms'])
        self.assertAlmostEqual(-0.2, output['model_residual_ms'])
        self.assertIsNone(output['confidence_interval_ms'])

    def test_rejects_order_and_parity_violations(self):
        pred = preregister(self.l3, self.l6)['lever3_vsum']
        arms = [{'arm': arm, 'tokens': 128, 'crc_parity': True, 'token_ms': 783.8}
                for arm in 'ABBA']
        with self.assertRaisesRegex(ValueError, 'A-B-B-A'):
            evaluate_one(pred, arms[::-1][1:] + arms[:1])
        arms[1]['crc_parity'] = False
        with self.assertRaisesRegex(ValueError, 'parity'):
            evaluate_one(pred, arms)


if __name__ == '__main__':
    unittest.main()
