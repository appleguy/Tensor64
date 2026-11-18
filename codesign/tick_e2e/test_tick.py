import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codesign.tick_e2e import tick
from codesign.tick_e2e.spec import ArchitectureError, Spec, UnpricedService

SPEC = Path(__file__).parent / 'g3_reference_arch.json'


class TickEntryPointTest(unittest.TestCase):
    def test_g3_reference_report_is_uncertified_and_matches_triage_replay(self):
        report, spans = tick.run(Spec.parse(SPEC.read_text()))
        self.assertFalse(report['certified'])
        self.assertAlmostEqual(report['priced_only_replay_ms'], 823.480128, places=3)
        summary = json.loads((SPEC.parent / 'LEVER8_CERTIFICATION_SUMMARY.json').read_text())
        self.assertEqual(report['heldout_console_ms'], summary['physical_uninstrumented_reference_ms'])
        self.assertGreater(len(spans), 0)
        self.assertEqual(report['evidence_status'], 'EXTRAPOLATED')
        self.assertEqual(report['heldout_prediction_scope'], 'PRICED_ONLY')
        self.assertIsNotNone(report['heldout_predicted_ms'])
        self.assertAlmostEqual(report['heldout_error_percent'],
                               (report['heldout_predicted_ms'] / report['heldout_console_ms'] - 1) * 100)
        with self.assertRaises(tick.ValidationError):
            tick.run(Spec.parse(SPEC.read_text()), require_validated=True)

    def test_unsupported_architecture_fails_closed(self):
        doc = json.loads(SPEC.read_text())
        doc['model']['vocab_size'] = 123
        with self.assertRaises((UnpricedService, ArchitectureError)):
            tick.run(Spec.from_dict(doc))

    def test_cli_writes_report_and_perfetto(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            argv = sys.argv
            sys.argv = ['tick', '--spec', str(SPEC), '--out', tmp]
            try:
                tick.main()
            finally:
                sys.argv = argv
            self.assertIn('traceEvents', json.loads((Path(tmp) / 'timeline.perfetto.json').read_text()))
            self.assertFalse(json.loads((Path(tmp) / 'report.json').read_text())['certified'])

    def test_cli_emits_all_declared_outputs(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            argv = sys.argv
            sys.argv = ['tick', '--spec', str(SPEC), '--out', tmp]
            try:
                tick.main()
            finally:
                sys.argv = argv
            out_p = Path(tmp)
            self.assertTrue((out_p / 'report.json').exists())
            self.assertTrue((out_p / 'timeline.perfetto.json').exists())
            self.assertTrue((out_p / 'schedule.json').exists())
            self.assertTrue((out_p / 'placement.json').exists())
            self.assertTrue((out_p / 'certificate.json').exists())
            
            cert = json.loads((out_p / 'certificate.json').read_text())
            self.assertFalse(cert['schedule_verified'])
            self.assertFalse(cert['placement_verified'])
            self.assertIsNone(cert['optimality_gap'])
            self.assertIsNone(cert['priced_domain_optimality_gap'])
            self.assertFalse(cert['certified'])
            self.assertEqual(cert['evidence_status'], 'EXTRAPOLATED')

    def test_cli_compares_two_architecture_specs(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            argv = sys.argv
            sys.argv = ['tick', '--spec', str(SPEC), '--compare', str(SPEC), '--out', tmp]
            try:
                tick.main()
            finally:
                sys.argv = argv
            out_p = Path(tmp)
            self.assertTrue((out_p / 'comparison.json').exists())
            cmp_data = json.loads((out_p / 'comparison.json').read_text())
            self.assertIn('comparison', cmp_data)
            self.assertAlmostEqual(cmp_data['comparison']['delta_ms'], 0.0, places=2)

    def test_compare_cli_rejects_unvalidated_second_architecture(self):
        import sys
        from contextlib import redirect_stdout
        from io import StringIO

        baseline_hash = tick.canonical_spec_hash(Spec.parse(SPEC.read_text()))
        report = {
            'certified': False, 'evidence_status': 'VALIDATED', 'events': 0,
            'priced_events': 0, 'unpriced_events': 0, 'priced_only_replay_ms': 1.0,
            'certification_reason': 'test',
        }
        calls = []

        def gated_run(spec, **kwargs):
            calls.append(kwargs.get('require_validated', False))
            if tick.canonical_spec_hash(spec) != baseline_hash and kwargs.get('require_validated'):
                raise tick.ValidationError('Unvalidated physical prediction: status: EXTRAPOLATED')
            return dict(report), []

        with tempfile.TemporaryDirectory() as tmp:
            variant_doc = json.loads(SPEC.read_text())
            variant_doc['hardware']['profile_id'] = 'unvalidated-variant'
            variant = Path(tmp) / 'variant.json'
            variant.write_text(json.dumps(variant_doc))
            argv = sys.argv
            sys.argv = ['tick', '--spec', str(SPEC), '--compare', str(variant),
                        '--require-validated', '--out', str(Path(tmp) / 'out')]
            try:
                with patch.object(tick, 'run', side_effect=gated_run), redirect_stdout(StringIO()):
                    with self.assertRaises(tick.ValidationError):
                        tick.main()
            finally:
                sys.argv = argv
        self.assertEqual(calls, [True, True])

    def test_perturbed_spec_is_extrapolated_and_rejected_under_require_validated(self):
        """A perturbed spec is EXTRAPOLATED and rejected under --require-validated."""
        spec = Spec.parse(SPEC.read_text())
        doc = json.loads(spec._json)
        # 1. Perturb architecture hardware profile (compilable, but unvalidated)
        doc['hardware']['profile_id'] = 'perturbed_profile'
        perturbed_hw = Spec.from_dict(doc)

        report, _ = tick.run(perturbed_hw)
        self.assertEqual(report['evidence_status'], 'EXTRAPOLATED')
        self.assertIsNone(report['heldout_benchmark'])
        self.assertIsNone(report['heldout_error_percent'])

        with self.assertRaises(tick.ValidationError):
            tick.run(perturbed_hw, require_validated=True)

        # 2. Perturb layer geometry (e.g. wider layer) fails closed under require_validated
        doc_geom = json.loads(spec._json)
        doc_geom['layers'][0]['dimensions']['expert_ffn'] = 704
        perturbed_geom = Spec.from_dict(doc_geom)
        with self.assertRaises(tick.ValidationError):
            tick.run(perturbed_geom, require_validated=True)

    def test_incomplete_graph_is_never_certified(self):
        """certified=false whenever graph_complete is false or any event is unpriced."""
        spec = Spec.parse(SPEC.read_text())
        # Even with certify=True, standard G3 has unpriced events and graph_complete=False
        report, _ = tick.run(spec, certify=True)
        self.assertFalse(report['certified'])
        self.assertIn('uncertified', report['certification_reason'])

    def test_heldout_with_error_exceeding_3pct_is_extrapolated(self):
        """A held-out whose computed error exceeds 3% is EXTRAPOLATED and fails validation."""
        spec = Spec.parse(SPEC.read_text())
        with patch.dict('codesign.tick_e2e.tick.REGISTERED_HOLDOUTS', {
            (tick.G3_REFERENCE_CANONICAL_SHA, tick.SFT_A_PHYS1_ROM_SHA): {
                'benchmark': 'sft_a_phys1',
                'console_ms': 700.0,
                'profile': 'pi_idle_lower',
                'rom_sha': 'e79a90fa',
            }
        }):
            report, _ = tick.run(spec)
            self.assertEqual(report['evidence_status'], 'EXTRAPOLATED')
            self.assertGreater(abs(report['heldout_error_percent']), 3.0)

            with self.assertRaises(tick.ValidationError):
                tick.run(spec, require_validated=True)

    def test_validation_requires_complete_graph_and_no_unpriced_services(self):
        from codesign.tick_e2e.event_ir import Event, Graph

        spec = Spec.parse(SPEC.read_text())
        e = Event('e', 'work', (), ('cpu',), 'test', 'e')
        holdout = dict(tick.find_matching_heldout(spec))
        for complete, missing in ((False, 0), (True, 1), (True, 0)):
            with self.subTest(complete=complete, missing=missing):
                graph = (Graph((e,), complete=True) if complete else
                         Graph((e,), omissions=('missing operation',)))
                diagnostic = dict(graph_complete=complete, unpriced_events=missing,
                                  priced_only_replay_ms=holdout['console_ms'])
                with patch.object(tick, 'compile_token_graph', return_value=graph), \
                        patch.object(tick, 'diagnose', return_value=diagnostic):
                    report, _ = tick.run(spec)
                    if complete and missing == 0:
                        self.assertEqual(report['heldout_prediction_scope'], 'FULL_TOKEN')
                        self.assertEqual(report['evidence_status'], 'VALIDATED')
                        self.assertFalse(tick.run(spec, require_validated=True)[0]['certified'])
                    else:
                        self.assertEqual(report['heldout_prediction_scope'], 'PRICED_ONLY')
                        self.assertEqual(report['evidence_status'], 'EXTRAPOLATED')
                        with self.assertRaisesRegex(tick.ValidationError, 'held-out replay is priced-only'):
                            tick.run(spec, require_validated=True)

    def test_compare_two_specs_labels_each_separately(self):
        """The compare of two specs labels each spec separately."""
        spec_a = Spec.parse(SPEC.read_text())
        doc_b = json.loads(spec_a._json)
        doc_b['hardware']['profile_id'] = 'variant_b'
        spec_b = Spec.from_dict(doc_b)

        heldout = dict(tick.find_matching_heldout(spec_a),
                       console_ms=tick.run(spec_a)[0]['heldout_predicted_ms'])
        with patch.dict(tick.REGISTERED_HOLDOUTS, {
                (tick.G3_REFERENCE_CANONICAL_SHA, tick.SFT_A_PHYS1_ROM_SHA): heldout}):
            cmp_data = tick.compare_specs(spec_a, spec_b, name_a='standard_g3', name_b='variant_b')
            self.assertAlmostEqual(cmp_data['spec_a']['heldout_error_percent'], 0.0)
            with self.assertRaisesRegex(tick.ValidationError, 'held-out replay is priced-only'):
                tick.run(spec_a, require_validated=True)

        self.assertEqual(cmp_data['spec_a']['name'], 'standard_g3')
        self.assertEqual(cmp_data['spec_a']['evidence_status'], 'EXTRAPOLATED')
        self.assertFalse(cmp_data['spec_a']['certified'])
        
        self.assertEqual(cmp_data['spec_b']['name'], 'variant_b')
        self.assertEqual(cmp_data['spec_b']['evidence_status'], 'EXTRAPOLATED')
        self.assertFalse(cmp_data['spec_b']['certified'])
        
        self.assertNotEqual(cmp_data['spec_a']['canonical_spec_hash'], cmp_data['spec_b']['canonical_spec_hash'])


if __name__ == '__main__':
    unittest.main()
