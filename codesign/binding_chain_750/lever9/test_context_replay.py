"""Unit tests for lever9 128-token context-indexed Tick replay and late-tail discriminator."""
from __future__ import annotations

from dataclasses import replace
import unittest

from codesign.tick_e2e.event_ir import Event, Graph, Lease
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.replay import Span

from .context_replay import (
    DEFAULT_TOKENS,
    UNEXPLAINED_RESIDUAL_MS,
    active_kv_geometry,
    analyze_context_dependent_shape,
    compare_model_vs_physical_windows,
    descriptor_irq_sensitivity,
    evaluate_discriminators,
    load_physical_abba,
    missing_service_coverage,
    next_discriminating_action,
    precompute_kernel_subdags,
    replay_schedule_128,
    validate_128_token_ring_leases,
    verify_max_one_pi_in_flight,
    verify_six_token_reproduction,
    window_means,
)
from .price_schedule import HARD_LIMIT, STRICT_LIMIT, split_front_policy


class ContextReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernel_db = precompute_kernel_subdags()
        cls.physical_abba = load_physical_abba()
        cls.schedules = {
            'baseline_3x3': replay_schedule_128(
                'baseline_3x3', 3, 3, DEFAULT_TOKENS, split=False, kernel_db=cls.kernel_db
            ),
            'selected_3Q_4T_3E': replay_schedule_128(
                'selected_3Q_4T_3E',
                4,
                3,
                DEFAULT_TOKENS,
                split=True,
                tail_gate_at_tail=False,
                kernel_db=cls.kernel_db,
            ),
            'retimed_tail_3Q_4T_3E': replay_schedule_128(
                'retimed_tail_3Q_4T_3E',
                4,
                3,
                DEFAULT_TOKENS,
                split=True,
                tail_gate_at_tail=True,
                kernel_db=cls.kernel_db,
            ),
            'full4shared_3x3': replay_schedule_128(
                'full4shared_3x3', 4, 3, 6, split=False, kernel_db=cls.kernel_db
            ),
            'failed_4x2': replay_schedule_128(
                'failed_4x2', 4, 2, 6, split=False, kernel_db=cls.kernel_db
            ),
        }

    def test_token_indexing_and_window_boundaries(self) -> None:
        g0 = active_kv_geometry(0)
        g95 = active_kv_geometry(95)
        g96 = active_kv_geometry(96)
        g127 = active_kv_geometry(127)
        self.assertEqual(
            (g0['context_pos'], g0['kv_positions'], g0['active_key_banks_per_head'], g0['active_value_banks_per_head']),
            (127, 128, 16, 8),
        )
        self.assertEqual(g0['kv_half1_active_positions'], 0)
        self.assertEqual(
            (g95['context_pos'], g95['kv_positions'], g95['active_key_banks_per_head'], g95['active_value_banks_per_head']),
            (222, 223, 28, 14),
        )
        self.assertEqual(
            (g96['context_pos'], g96['kv_positions'], g96['active_key_banks_per_head'], g96['active_value_banks_per_head']),
            (223, 224, 28, 14),
        )
        self.assertEqual(
            (g127['context_pos'], g127['kv_positions'], g127['active_key_banks_per_head'], g127['active_value_banks_per_head']),
            (254, 255, 32, 16),
        )
        self.assertEqual(g127['rsp_padded_key_banks_per_head'], 32)
        self.assertEqual(g127['rsp_padded_value_banks_per_head'], 16)

        series = [float(i) for i in range(128)]
        wm = window_means(series)
        self.assertEqual(wm['0-15'], 7.5)
        self.assertEqual(wm['96-127'], 111.5)
        self.assertEqual(wm['0-47'], 23.5)
        self.assertEqual(wm['0-95'], 47.5)
        self.assertEqual(wm['0-127'], 63.5)

        phys = self.physical_abba
        self.assertEqual(phys['token_count'], 128)
        self.assertEqual(phys['first_negative_token_index'], 94)
        self.assertAlmostEqual(phys['windows']['0-127']['saved_A_minus_B_mean_ms'], 11.601029, places=5)
        self.assertAlmostEqual(phys['windows']['0-47']['saved_A_minus_B_mean_ms'], 22.084198, places=5)
        self.assertAlmostEqual(phys['windows']['0-95']['saved_A_minus_B_mean_ms'], 15.781472, places=5)
        self.assertAlmostEqual(phys['windows']['96-127']['saved_A_minus_B_mean_ms'], -0.940301, places=5)
        self.assertFalse(phys['tail_nonregression'])

    def test_six_token_reproduction_and_128_token_ring_leases(self) -> None:
        repro = verify_six_token_reproduction(self.schedules)
        self.assertTrue(repro['all_matched'])
        self.assertAlmostEqual(self.schedules['baseline_3x3']['steady_cadence_ms'], 794.6918613, places=6)
        self.assertAlmostEqual(self.schedules['selected_3Q_4T_3E']['steady_cadence_ms'], 775.7314987, places=6)
        self.assertAlmostEqual(self.schedules['retimed_tail_3Q_4T_3E']['steady_cadence_ms'], 775.7314987, places=6)
        self.assertAlmostEqual(self.schedules['failed_4x2']['steady_cadence_ms'], 843.8641707, places=6)

        ring_base = self.schedules['baseline_3x3']['graph_ownership_validated_128token_ring']
        ring_split = self.schedules['selected_3Q_4T_3E']['graph_ownership_validated_128token_ring']
        self.assertTrue(ring_base['validated'])
        self.assertEqual(ring_base['total_loads'], 1280)
        self.assertEqual(ring_base['ring_lease_count'], 2560)
        self.assertTrue(ring_split['validated'])
        self.assertEqual(ring_split['total_loads'], 1280)
        self.assertEqual(ring_split['ring_lease_count'], 3840)

    def test_invalid_pi_overlap_and_invalid_ownership_rejected(self) -> None:
        for sched in self.schedules.values():
            self.assertTrue(sched['single_pi_invariant']['single_pi_invariant_passed'])
            self.assertEqual(sched['single_pi_invariant']['max_pi_in_flight'], 1)

        overlapping_spans = (
            Span('t0.load00.prefix', 100, 500, ('pi',), 100, None),
            Span('t0.load00.tail', 450, 900, ('pi',), 450, None),
        )
        with self.assertRaisesRegex(ValueError, 'PI DMA overlap detected'):
            verify_max_one_pi_in_flight(overlapping_spans)

        # Build a 5-load fixture covering both the 3-slot prefix wrap (load03)
        # and the 4-slot tail wrap (load04).
        def _ev(name: str, deps=(), reads=(), writes=(), dma: bool = False) -> Event:
            return Event(
                name,
                'pi_weight' if dma else 'fence',
                deps,
                ('pi',) if dma else (),
                'fixture',
                name if dma else None,
                Quantity(883328, 'byte', 'FIXTURE', 'fixture') if dma else None,
                reads,
                writes,
            )

        events = []
        leases = []
        for ld in range(5):
            p_idx = 4 * (ld // 2) + 2 + ld % 2
            reg = f'ring{ld % 4}.shared@{ld // 4}'
            sh = f't0.load{ld:02d}.shared'
            q_done = f't0.p{p_idx:02d}.q.complete'
            rope = f't0.p{p_idx:02d}.rope_kv'
            o_exec = f't0.p{p_idx:02d}.o.execute'
            sr = f't0.p{p_idx:02d}.shared_retired'
            deps = ()
            if ld > 0:
                prev_p = 4 * ((ld - 1) // 2) + 2 + (ld - 1) % 2
                deps += (f't0.p{prev_p:02d}.shared_retired',)
            events.extend(
                (
                    _ev(sh, deps=deps, writes=(reg,), dma=True),
                    _ev(q_done, deps=(sh,), reads=(reg,)),
                    _ev(rope, deps=(q_done,)),
                    _ev(o_exec, deps=(rope,), reads=(reg,)),
                    _ev(sr, deps=(o_exec,)),
                )
            )
            leases.append(Lease(f'ring{ld % 4}.shared', ld // 4, sh, sr))

        base_graph = Graph(tuple(events), tuple(leases))
        split_default = split_front_policy(base_graph)
        split_retimed = split_front_policy(base_graph, tail_gate_at_tail=True)

        by_id_def = {e.id: e for e in split_default.events}
        by_id_ret = {e.id: e for e in split_retimed.events}
        self.assertIn('t0.p02.shared_retired', by_id_def['t0.load04.prefix'].prerequisites)
        self.assertNotIn('t0.p02.shared_retired', by_id_ret['t0.load04.prefix'].prerequisites)
        self.assertIn('t0.p02.shared_retired', by_id_ret['t0.load04.tail'].prerequisites)

        # Dropping the 4-slot tail retirement fence from load04.tail in retimed policy must fail lease validation.
        bad_retimed = tuple(
            replace(e, prerequisites=('t0.load04.extra_descriptor',))
            if e.id == 't0.load04.tail'
            else e
            for e in split_retimed.events
        )
        with self.assertRaisesRegex(ValueError, 'region reused before prior release'):
            Graph(bad_retimed, split_retimed.leases)

    def test_missing_source_propagation_and_no_residual_fitting(self) -> None:
        cov = missing_service_coverage(self.kernel_db)
        self.assertEqual(cov['unpriced_events_per_token_split'], 21762)
        self.assertEqual(cov['unpriced_by_operation']['lever9_extra_descriptor'], 10)
        self.assertEqual(cov['unpriced_by_operation']['lever9_release_poll'], 10)
        self.assertGreater(cov['by_category']['cache_maintenance']['unpriced_events_per_token'], 0)
        self.assertGreater(cov['by_category']['sp_dma_and_rsp']['unpriced_events_per_token'], 0)

        withheld_classes = {
            g['class'] for g in cov['measured_cpu_overlay']['withheld_mixed_site_groups']
        }
        self.assertIn('rsp_submit_cpu', withheld_classes)
        self.assertIn('cache_cpu', withheld_classes)

        sens = descriptor_irq_sensitivity(
            self.kernel_db, self.schedules['baseline_3x3']['steady_cadence_ms']
        )
        self.assertFalse(sens['measured_in_hardware'])
        self.assertFalse(sens['fitted_to_7_359334_ms_residual'])
        self.assertFalse(sens['other_ticks_treated_as_pi_or_irq'])
        self.assertEqual(len(sens['sweep']), 6)
        self.assertEqual(
            self.physical_abba['missing_physical_chronology'][
                'legacy_steady_state_vs_physical_mean_comparison_ms'
            ],
            UNEXPLAINED_RESIDUAL_MS,
        )
        self.assertFalse(
            self.physical_abba['missing_physical_chronology']['unexplained_residual_fitted_to_service']
        )

    def test_context_dependent_shape_and_schedule_discriminators(self) -> None:
        ctx = analyze_context_dependent_shape(
            self.physical_abba,
            self.kernel_db,
            self.schedules['baseline_3x3'],
            self.schedules['selected_3Q_4T_3E'],
        )
        self.assertTrue(ctx['t0_cloning_limitation']['existing_price_schedule_clones_t0'])
        self.assertIn(
            'token.initial_router',
            ctx['startup_router_t0_vs_t1_127']['events_only_in_first_token_true'],
        )
        self.assertFalse(
            ctx['input_row_and_cache_shape']['cross_token_prefetch_with_input_rows_supported']
        )
        self.assertIn(
            'cross-token prefetch does not yet model input/SD handoff',
            ctx['input_row_and_cache_shape']['cross_token_prefetch_input_rows_error'],
        )
        self.assertGreater(
            ctx['input_row_and_cache_shape']['two_chunk_minus_one_chunk_events'], 0
        )
        self.assertGreater(
            ctx['input_row_and_cache_shape']['boundary_rom_base_0x1000f990_two_chunk_tokens'], 0
        )
        self.assertFalse(
            ctx['kv_context_position_scaling']['explains_physical_96_127_negative_tail']
        )

        disc = evaluate_discriminators(self.schedules, self.physical_abba)
        self.assertFalse(disc['retimed_tail_3Q_4T_3E']['accepted'])
        self.assertEqual(
            disc['retimed_tail_3Q_4T_3E']['conditional_mean_0_127_gain_over_selected_ms'], 0.0
        )
        self.assertEqual(
            disc['retimed_tail_3Q_4T_3E']['conditional_tail_96_127_gain_over_selected_ms'], 0.0
        )
        self.assertEqual(disc['retimed_tail_3Q_4T_3E']['reducible_legal_wait_ms'], 0.0)

        self.assertFalse(disc['full4shared_3x3']['accepted'])
        self.assertFalse(disc['full4shared_3x3']['hard_cap_passed'])
        self.assertGreater(disc['full4shared_3x3']['projected_peak_bytes'], HARD_LIMIT)
        self.assertLess(disc['full4shared_3x3']['conditional_steady_gain_over_selected_ms'], 0.0)

        self.assertFalse(disc['failed_4x2']['accepted'])
        self.assertFalse(disc['selected_3Q_4T_3E']['accepted_for_unconditional_default_promotion'])
        self.assertTrue(disc['selected_3Q_4T_3E']['hard_cap_passed'])
        self.assertTrue(disc['selected_3Q_4T_3E']['strict_cap_exceeded_optin'])
        self.assertGreater(disc['selected_3Q_4T_3E']['projected_peak_bytes'], STRICT_LIMIT)

    def test_explanatory_numeric_bases_and_action_limits(self) -> None:
        ctx = analyze_context_dependent_shape(
            self.physical_abba,
            self.kernel_db,
            self.schedules['baseline_3x3'],
            self.schedules['selected_3Q_4T_3E'],
        )['kv_context_position_scaling']
        anchors = ctx['anchors']
        base_start = anchors['baseline_3x3'][0]['steady_cadence_ms']
        base_end = anchors['baseline_3x3'][127]['steady_cadence_ms']
        selected_start = anchors['selected_3Q_4T_3E'][0]['steady_cadence_ms']
        selected_end = anchors['selected_3Q_4T_3E'][127]['steady_cadence_ms']
        self.assertAlmostEqual(base_start, 788.016405, places=6)
        self.assertAlmostEqual(base_end, 801.367317, places=6)
        self.assertAlmostEqual(selected_start, 767.952512, places=6)
        self.assertAlmostEqual(selected_end, 781.086571, places=6)
        self.assertAlmostEqual(base_end - base_start, 13.350912, places=6)
        self.assertAlmostEqual(selected_end - selected_start, 13.134059, places=6)
        base_windows = ctx['baseline_3x3_kv_scaled_windows_ms']
        selected_windows = ctx['selected_3Q_4T_3E_kv_scaled_windows_ms']
        saved_windows = ctx['saved_A_minus_B_kv_scaled_windows_ms']
        self.assertAlmostEqual(saved_windows['96-127'], 19.994901, places=6)
        self.assertAlmostEqual(
            saved_windows['96-127'], base_windows['96-127'] - selected_windows['96-127'], places=10
        )
        self.assertAlmostEqual(
            ctx['last32_modeled_saved_A_minus_B_ms'], saved_windows['96-127'], places=10
        )
        self.assertAlmostEqual(
            self.physical_abba['windows']['96-127']['saved_A_minus_B_mean_ms'], -0.940301, places=6
        )

        comparisons = compare_model_vs_physical_windows(self.schedules, self.physical_abba)
        full = comparisons['0-127']
        self.assertAlmostEqual(full['modeled_saved_A_minus_B_ms'], 18.783913, places=6)
        self.assertAlmostEqual(full['physical_saved_A_minus_B_ms'], 11.601029, places=6)
        self.assertAlmostEqual(full['model_minus_physical_saved_error_ms'], 7.182884, places=6)
        self.assertAlmostEqual(
            full['model_minus_physical_saved_error_ms'],
            full['modeled_saved_A_minus_B_ms'] - full['physical_saved_A_minus_B_ms'],
            places=10,
        )
        chronology = self.physical_abba['missing_physical_chronology']
        self.assertEqual(chronology['legacy_steady_state_vs_physical_mean_comparison_ms'], 7.359334)
        self.assertAlmostEqual(
            chronology['legacy_steady_state_vs_physical_mean_comparison_ms'],
            UNEXPLAINED_RESIDUAL_MS,
            places=10,
        )
        self.assertNotAlmostEqual(
            chronology['legacy_steady_state_vs_physical_mean_comparison_ms'],
            full['model_minus_physical_saved_error_ms'],
            places=3,
        )

        _, scope = next_discriminating_action()
        self.assertEqual(scope['status'], 'proposed_not_implemented_or_run')
        self.assertEqual(
            set(scope['timestamp_trace_can_distinguish']), {'software_dispatch_waits', 'ownership_waits'}
        )
        self.assertEqual(
            set(scope['timestamp_trace_cannot_alone_isolate']), {'cache_stalls', 'PI_RDRAM_arbitration'}
        )
        self.assertEqual(
            set(scope['causal_exclusive_attribution_requires']),
            {'separate_status_or_counter_probes', 'controlled_interventions'},
        )
        self.assertIn('null_overhead_comparison', scope['controls'])
        self.assertEqual(scope['windows'], ['A/B tokens 16-19', 'A/B tokens 112-115'])


if __name__ == '__main__':
    unittest.main()
