"""Conservation and sensitivity checks; no console or training."""
import unittest
from fractions import Fraction

from codesign.tick_e2e.analyze_path_2toks import (
    COMPONENTS, FREE_BYTES, PI_SETUP, PI_SLOPE, Scenario, ceil,
    encoded_phase_bytes, make_context, run_scenario, scenario_prices,
    scenarios, tensor_bytes, traffic_plan,
)


class TrafficPlanTest(unittest.TestCase):
    def test_original_inventory_and_quant_metadata(self):
        base = traffic_plan(Scenario('base', 'test'))
        self.assertEqual(base['transferred_bytes'], 13786880)
        self.assertEqual(base['actual_requests'], 20)
        self.assertEqual(base['phase_encoded_bytes'], {'shared': 883328, 'expert': 495360})
        for name in ('attention', 'shared_ffn', 'selected_expert'):
            original = COMPONENTS[name]
            self.assertEqual(tensor_bytes(original, 4), original)
            tiles = original // 258
            self.assertEqual(tensor_bytes(original, 3), tiles * (192 + 2))
            self.assertEqual(tensor_bytes(original, 2), tiles * (128 + 2))
            self.assertGreater(tensor_bytes(original, 3), original * Fraction(3, 4))
        q3 = encoded_phase_bytes(Scenario('q3', 'test', attention_bits=3, shared_bits=3, expert_bits=3))
        matrix_sum = sum(tensor_bytes(COMPONENTS[k], 3) for k in
                         ('attention', 'shared_ffn', 'selected_expert'))
        self.assertEqual(sum(q3.values()), matrix_sum + COMPONENTS['norm_step'])

    def test_shape_a_traffic_only_exact_receipt_geometry(self):
        s = Scenario('shape', 'test', shape_a_traffic_only=True)
        self.assertEqual(traffic_plan(s)['transferred_bytes'], 9824000)
        with self.assertRaises(ValueError):
            traffic_plan(Scenario('bad', 'test', shape_a_traffic_only=True, expert_bits=3))

    def test_cache_counts_encoded_bytes_once_and_respects_budget(self):
        s = Scenario('cache', 'test', traffic_factor='2/3', encoded_ring=True,
                     resident_budget_bytes=524288, decode_scratch_bytes=8192)
        p = traffic_plan(s)
        self.assertEqual(p['encoded_before_cache_bytes'] - p['transferred_bytes'], p['cached_bytes'])
        self.assertLessEqual(p['cached_bytes'], s.resident_budget_bytes)
        self.assertEqual(p['ring_freed_bytes'],
                         3 * (sum(COMPONENTS.values()) - sum(p['phase_encoded_bytes'].values())))
        self.assertEqual(p['rdram_available_for_cache_bytes'],
                         FREE_BYTES + p['ring_freed_bytes'] - s.decode_scratch_bytes)
        with self.assertRaises(ValueError):
            traffic_plan(Scenario('bad', 'test', resident_budget_bytes=FREE_BYTES+1))
        # Compression without encoded-ring storage grants no extra memory.
        with self.assertRaises(ValueError):
            traffic_plan(Scenario('bad', 'test', traffic_factor='1/2', resident_budget_bytes=524288))

    def test_cache_never_assumes_expert_hit(self):
        for policy in ('distributed', 'early'):
            s = Scenario(policy, 'test', resident_budget_bytes=19600, resident_policy=policy)
            p = traffic_plan(s)
            experts = [v for k, v in p['transfer_bytes'].items() if k.endswith('.expert')]
            self.assertEqual(experts, [495360] * 10)
            self.assertLessEqual(p['cached_bytes'], 19600)

    def test_variable_encoded_trace_uses_common_ring_maxima(self):
        values = {f'load{i:02d}.{phase}': size - 64*i for i in range(10)
                  for phase, size in (('shared', 750016), ('expert', 430016))}
        s = Scenario('variable', 'test', encoded_transfer_bytes=tuple(values.items()),
                     encoded_ring=True, resident_budget_bytes=524288, decode_scratch_bytes=8192)
        p = traffic_plan(s)
        self.assertEqual(p['encoded_before_cache_bytes'], sum(values.values()))
        self.assertEqual(p['ring_freed_bytes'], 3*(1378688-750016-430016))
        self.assertEqual(p['transferred_bytes']+p['cached_bytes'], sum(values.values()))
        for key, value in values.items():
            if key.endswith('.expert'):
                self.assertEqual(p['transfer_bytes'][key], value)
        with self.assertRaises(ValueError):
            traffic_plan(Scenario('bad', 'test', encoded_transfer_bytes=tuple(values.items()), traffic_factor='1/2'))
        with self.assertRaises(ValueError):
            traffic_plan(Scenario('bad', 'test', encoded_transfer_bytes=tuple(values.items())[:-1]))

    def test_all_default_scenarios_have_valid_memory_and_bytes(self):
        for name, s in scenarios().items():
            with self.subTest(name=name):
                p = traffic_plan(s)
                self.assertGreaterEqual(p['transferred_bytes'], 0)
                self.assertLessEqual(p['transferred_bytes'], p['original_logical_bytes'])
                self.assertLessEqual(p['cached_bytes'], p['rdram_available_for_cache_bytes'])


class ReplaySensitivityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = make_context()

    def test_baseline_prices_equal_catalog_without_mutation(self):
        c = self.context
        original = dict(c.prices)
        prices, plan = scenario_prices(c, Scenario('base', 'test'))
        self.assertEqual({k:v.value for k,v in prices.items()},
                         {k:v.value for k,v in original.items()})
        self.assertEqual(c.prices, original)
        self.assertFalse(c.graph.complete)
        self.assertTrue(c.graph.omissions)

    def test_fast_pi_keeps_setup_and_every_decoded_service(self):
        c = self.context
        fast, plan = scenario_prices(c, Scenario('fast', 'test', pi_slope='5/6'))
        for e in c.graph.events:
            if e.service_ref is None:
                continue
            if e.operation == 'pi_weight':
                self.assertEqual(fast[e.id].value,
                                 ceil(PI_SETUP + PI_SLOPE * Fraction(5, 6) * e.size.value))
            else:
                self.assertEqual(fast[e.id].value, c.prices[e.id].value)

    def test_compression_never_reduces_decoded_sp_or_compute(self):
        c = self.context
        changed, _ = scenario_prices(c, Scenario('q2', 'test', attention_bits=2,
                                                shared_bits=2, expert_bits=2))
        for e in c.graph.events:
            if e.service_ref is not None and e.operation != 'pi_weight':
                self.assertEqual(changed[e.id].value, c.prices[e.id].value)
        self.assertEqual(sum(v.value == 0 for v in changed.values()),
                         sum(v.value == 0 for v in c.prices.values()))

    def test_decode_penalty_only_streamed_groups_and_unknowns_retained(self):
        c = self.context
        changed, _ = scenario_prices(c, Scenario('decode', 'test', decode_extra_group_ticks=64))
        for e in c.graph.events:
            if e.service_ref is None:
                continue
            local = e.id.split('.', 1)[1]
            expected = c.prices[e.id].value
            if e.operation == 'rsp_scaled_i4_group' and local.startswith('p'):
                expected += 64
            self.assertEqual(changed[e.id].value, expected)

    def test_replay_baseline_anchor_and_pi_counterfactual(self):
        c = self.context
        base = run_scenario(c, Scenario('baseline', 'test'))
        fast = run_scenario(c, Scenario('fast', 'test', pi_slope='5/6'))
        zero = run_scenario(c, Scenario('zero', 'test', pi_zero=True))
        # a04f3a41 prices the remaining G3 services (softmax, activation_quant,
        # rope, input_pi), lengthening the priced-only replay: 774.559509 -> 803.202112.
        self.assertAlmostEqual(base['cadence_ms'], 803.202112, places=5)
        # Same a04f3a41 repricing moves the zero-PI anchor 459.871509 -> 655.783531.
        self.assertAlmostEqual(zero['cadence_ms'], 655.783531, places=5)
        self.assertGreater(base['cadence_ms'], fast['cadence_ms'])
        self.assertGreater(fast['cadence_ms'], zero['cadence_ms'])
        self.assertEqual(base['traffic']['original_logical_bytes'],
                         zero['traffic']['original_logical_bytes'])
        for value in base['interval_utilization_percent'].values():
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 100)


class DecodeFrontierTest(unittest.TestCase):
    def test_closed_form_limit_and_neighbor(self):
        from codesign.tick_e2e.analyze_path_2toks_frontier import integer_decode_limit
        result = integer_decode_limit(lambda n: 450 + 2*n)
        self.assertEqual(result['max_passing_ticks'], (500-450)//2)
        self.assertEqual(result['first_failing_ticks'], (500-450)//2+1)
        self.assertLessEqual(result['observed'][result['max_passing_ticks']], 500)
        self.assertGreater(result['observed'][result['first_failing_ticks']], 500)

    def test_no_feasible_zero_cost(self):
        from codesign.tick_e2e.analyze_path_2toks_frontier import integer_decode_limit
        result = integer_decode_limit(lambda n: 501+n)
        self.assertIsNone(result['max_passing_ticks'])
        self.assertEqual(result['first_failing_ticks'], 0)

    def test_sampled_nonmonotonicity_rejected(self):
        from codesign.tick_e2e.analyze_path_2toks_frontier import integer_decode_limit
        with self.assertRaisesRegex(ValueError, 'nonmonotone'):
            integer_decode_limit(lambda n: 499-n)


if __name__ == '__main__':
    unittest.main()
