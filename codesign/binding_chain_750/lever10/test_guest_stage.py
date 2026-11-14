import tempfile
import re
import unittest
from pathlib import Path

from codesign.binding_chain_750.lever10 import stage_guest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFERENCE = ROOT / 'codesign/binding_chain_750/build-phys/g5l2/source/benchmarks/n64/e2e_decoder_v1'

class GuestStageTest(unittest.TestCase):
    def test_shadow_commands_match_overlay_payload_size(self):
        # A short payload makes the RSP queue consume the next command's word.
        source = (HERE / 'guest_probe.c').read_text()
        overlay = (HERE / 'rsp_offloads.S').read_text()
        sizes = dict(re.findall(r'RSPQ_DefineCommand\s+(\w+),(\d+)', overlay))
        self.assertEqual(int(sizes['QuantSums_Run']), 12)
        for command in (1, 2):
            pattern = rf'rspq_write\(overlay,\s*{command},\s*PhysicalAddr\(input\),\s*PhysicalAddr\(output\),\s*0\s*\)'
            self.assertEqual(len(re.findall(pattern, source)), 1)

    def test_stage_and_repeat_rejected(self):
        if not (REFERENCE / 'main.c').is_file():
            self.skipTest('archived G3 staging reference unavailable')
        with tempfile.TemporaryDirectory(dir=HERE, prefix='guest-stage-test-') as d:
            target = Path(d)
            for name in ('main.c', 'e2e_core.c', 'Makefile'):
                (target / name).write_bytes((REFERENCE / name).read_bytes())
            stage_guest.stage(target)
            main = (target / 'main.c').read_text()
            self.assertIn('l10_guest_init()', main)
            self.assertIn('l10_guest_report();\n    for (unsigned j=0;j<128;j++)\n        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,', main)
            self.assertIn('l10_guest_quant_shadow(q->act, q->sums)', (target / 'e2e_core.c').read_text())
            self.assertIn('RSPQ_DefineCommand NoDma_Run,12', (target / 'rsp_l10_guest.S').read_text())
            before = {p.name: p.read_bytes() for p in target.iterdir()}
            with self.assertRaises(ValueError):
                stage_guest.stage(target)
            self.assertEqual(before, {p.name: p.read_bytes() for p in target.iterdir()})

    def test_refuses_outside_lever10(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                stage_guest.stage(d)

    def test_refuses_symlinked_inputs(self):
        with tempfile.TemporaryDirectory(dir=HERE, prefix='guest-stage-test-') as d:
            target = Path(d)
            (target / 'main.c').symlink_to(REFERENCE / 'main.c')
            with self.assertRaises(ValueError):
                stage_guest.stage(target)

if __name__ == '__main__':
    unittest.main()
