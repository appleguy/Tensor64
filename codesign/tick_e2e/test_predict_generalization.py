"""Scratch-only checks for held-out separation, timing controls and graph shape."""
import unittest
from pathlib import Path
from .predict_generalization import PI_FITS, check_independent_pi_document, pi_dma_ticks
from .service_catalog import pi_v2_ticks

class TimingDomainTest(unittest.TestCase):
    def test_matches_independent_pi_calibration_document(self):
        check_independent_pi_document()
    def test_control_is_slower_and_fast_is_catalog_identical(self):
        for n in (512,1024,65536,495360,883328,1048576):
            with self.subTest(n=n):
                self.assertEqual(pi_dma_ticks(n,'dom1_fast_5_4_15_0'),pi_v2_ticks(n))
                self.assertGreater(pi_dma_ticks(n,'dom1_ctrl_5_5_15_1'),
                                   pi_dma_ticks(n,'dom1_fast_5_4_15_0'))
    def test_reject_unknown_and_outside_calibration(self):
        with self.assertRaises(KeyError):
            pi_dma_ticks(65536,'unsupported')
        for v in (0,511,1048592,65537):
            with self.assertRaises(ValueError):
                pi_dma_ticks(v,'dom1_fast_5_4_15_0')
    def test_no_heldout_receipts_imported_in_predictor(self):
        txt=(Path(__file__).with_name('predict_generalization.py')).read_text()
        for banned in ('777.092','778.213','928.643','894.050','1109.288',
                       'heldout_registry.json','g3_real_schedule_capture.json',
                       't64_gate_guest_dev_physical_run2'):
            self.assertNotIn(banned,txt)
    def test_calibration_domains_only(self):
        self.assertEqual(set(PI_FITS),{'dom1_fast_5_4_15_0','dom1_ctrl_5_5_15_1'})

if __name__=='__main__':
    unittest.main()
