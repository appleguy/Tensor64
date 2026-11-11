import json
import unittest
from pathlib import Path


class CycleBaseCalibrationTest(unittest.TestCase):
    def test_paired_count_streams_reproduce_parameter(self):
        p = Path(__file__).with_name('cycle_base_calibration.json')
        data = json.loads(p.read_text())
        short, long = data['short_stream_count_ticks'], data['long_stream_count_ticks']
        self.assertEqual(len(short), 11)
        self.assertEqual(len(short), len(long))
        ratios = [data['instruction_count_difference'] / (b-a) for a,b in zip(short,long)]
        self.assertEqual([min(ratios),max(ratios)], data['observed_paired_spread_cycles_per_count'])
        self.assertTrue(min(ratios) <= data['cycles_per_count_tick'] <= max(ratios))
        self.assertAlmostEqual(data['vi_count_ticks_120_fields'] * data['nominal_field_hz_assumed'] / 120,
                               data['count_hz_against_nominal_vi'])
