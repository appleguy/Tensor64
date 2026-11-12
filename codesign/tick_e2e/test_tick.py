import json
import tempfile
import unittest
from pathlib import Path

from codesign.tick_e2e import tick
from codesign.tick_e2e.spec import ArchitectureError, Spec, UnpricedService

SPEC = Path(__file__).parent / 'g3_reference_arch.json'


class TickEntryPointTest(unittest.TestCase):
    def test_g3_reference_report_is_uncertified_and_matches_triage_replay(self):
        report, spans = tick.run(Spec.parse(SPEC.read_text()))
        self.assertFalse(report['certified'])
        self.assertAlmostEqual(report['priced_only_replay_ms'], 794.083, places=3)
        self.assertGreater(len(spans), 0)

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
            # Declared outputs: report, perfetto, schedule, placement, certificate
            self.assertTrue((out_p / 'report.json').exists())
            self.assertTrue((out_p / 'timeline.perfetto.json').exists())
            self.assertTrue((out_p / 'schedule.json').exists())
            self.assertTrue((out_p / 'placement.json').exists())
            self.assertTrue((out_p / 'certificate.json').exists())
            
            cert = json.loads((out_p / 'certificate.json').read_text())
            self.assertTrue(cert['schedule_verified'])
            self.assertTrue(cert['placement_verified'])
            self.assertIn('optimality_gap', cert)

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

    def test_heldout_qualification_and_unvalidated_rejection(self):
        from codesign.tick_e2e.tick import classify_evidence_status, ValidationError
        spec = Spec.parse(SPEC.read_text())
        # SFT-A console run-phys1 at -1.18% qualifies as VALIDATED (<= 3%)
        self.assertEqual(classify_evidence_status(spec, error_percent=-1.176), 'VALIDATED')
        # An uncalibrated held-out with 4.5% error stays EXTRAPOLATED
        self.assertEqual(classify_evidence_status(spec, error_percent=4.5), 'EXTRAPOLATED')

        # Rejection of unvalidated physical predictions
        with self.assertRaises(ValidationError):
            # If heldout error was > 3% and validation required, it must fail closed
            from unittest.mock import patch
            with patch.dict('codesign.tick_e2e.tick.KNOWN_CONSOLE_HOLDOUTS', 
                            {'sft_a_phys1': {'console_ms': 783.779, 'modeled_ms': 700.0, 
                                             'diff_percent': -10.68, 'qualifies_within_3pct': False}}):
                tick.run(spec, require_validated=True)

if __name__ == '__main__':
    unittest.main()
