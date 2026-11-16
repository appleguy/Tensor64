import json
import unittest
from pathlib import Path

from codesign.tick_e2e import build_rsp_stopwatch_calibration as b

CAL = Path(__file__).with_name('rsp_stopwatch_calibration.json')


class RspStopwatchCalibration(unittest.TestCase):
    def setUp(self):
        self.cal = json.loads(CAL.read_text())

    def test_json_matches_captures(self):
        self.assertEqual(self.cal, json.loads(json.dumps(b.build())))

    def test_reproducible_across_weeks(self):
        for probe, p in self.cal['probes'].items():
            for arm, row in p['ticks_per_tile'].items():
                self.assertLess(row['spread_pct'], 0.2, (probe, arm))

    def test_reorderings_do_not_help_physically(self):
        t = self.cal['probes']['rsp_stopwatch_probe']['ticks_per_tile']
        for arm in ('early', 'hoist'):
            self.assertAlmostEqual(t[arm]['mean'], t['baseline']['mean'], delta=0.2)

    def test_signature_arm_cost(self):
        t = self.cal['probes']['rsp_lane_sum_probe']['ticks_per_tile']
        self.assertAlmostEqual(t['sig']['mean'] - t['baseline']['mean'], 48.0, delta=0.5)
        self.assertAlmostEqual(t['merged']['mean'], t['baseline']['mean'], delta=0.2)


if __name__ == '__main__':
    unittest.main()
