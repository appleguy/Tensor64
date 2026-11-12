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


if __name__ == '__main__':
    unittest.main()
