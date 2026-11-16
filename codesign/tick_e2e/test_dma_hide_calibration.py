import json
import unittest
from pathlib import Path

from codesign.tick_e2e import build_dma_hide_calibration as b

CAL = Path(__file__).with_name('dma_hide_calibration.json')


class DmaHideCalibration(unittest.TestCase):
    def test_json_matches_captures(self):
        self.assertEqual(json.loads(CAL.read_text()), json.loads(json.dumps(b.build())))

    def test_reproducible_across_weeks(self):
        for arm, row in json.loads(CAL.read_text())['ticks_per_tile'].items():
            self.assertLess(row['spread_pct'], 1.0, arm)

    def test_expected_physics(self):
        d = json.loads(CAL.read_text())['derived_ticks']
        self.assertAlmostEqual(d['dma_issue_path'], 33.3, delta=0.5)
        self.assertAlmostEqual(d['transfer_exposure_1kib'], 12.2, delta=0.5)
        self.assertGreater(d['production_arm'], d['output_dma_per_8_tiles'])


if __name__ == '__main__':
    unittest.main()
