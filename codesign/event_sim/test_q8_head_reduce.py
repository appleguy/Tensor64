import unittest

from .q8_head_reduce import CONTRIBUTIONS, Reducer, compare


class HeadReducer(unittest.TestCase):
    def test_baseline_instruction_and_fpu_costs(self):
        baseline = Reducer(2, 32 * CONTRIBUTIONS)
        result = compare(baseline)
        self.assertEqual(baseline.issue_count_floor, 49152)
        self.assertEqual(baseline.blocking_fpu_count(), 64512)
        self.assertEqual(result["scenarios"]["issue_floor"]["resident_band_count"],
                         (86059, 87931))
        self.assertEqual(result["vector_quantize_count"], 8832)
        self.assertEqual(result["scenarios"]["fixture_pow2_first_mul"]["reduction_count"], 59904)

    def test_traffic_and_overlap(self):
        compact = compare(Reducer(2, 32 * CONTRIBUTIONS), bands=3)
        wide = compare(Reducer(4, 24 * CONTRIBUTIONS), bands=3)
        self.assertEqual((compact["band_bytes"], wide["band_bytes"]), (104448, 110592))
        self.assertEqual((compact["embedding_bytes"], wide["embedding_bytes"]), (6528, 6912))
        self.assertEqual(compact["pi_requests_per_band"], 3)
        self.assertEqual(compare(Reducer(2, 32 * CONTRIBUTIONS),
                                 separate_planes=False)["pi_requests_per_band"], 2)
        for scenario in wide["scenarios"].values():
            for serial, overlapped, resident in zip(scenario["serial_count"],
                                                    scenario["ideal_double_buffer_count"],
                                                    scenario["resident_band_count"]):
                self.assertEqual(serial - overlapped,
                                 2 * min(wide["pi_count_per_band"], resident))

    def test_vector_preparation_is_charged_once(self):
        arm = Reducer(2, 32 * CONTRIBUTIONS)
        default = compare(arm, bands=250)["scenarios"]["issue_floor"]
        linked = compare(arm, bands=250, activation_quantize=22272,
                         activation_writeback=198)["scenarios"]["issue_floor"]
        self.assertEqual(default["resident_band_count"], linked["resident_band_count"])
        for key in ("serial_count", "ideal_double_buffer_count"):
            self.assertEqual(tuple(b - a for a, b in zip(default[key], linked[key])),
                             (13638, 13638))

    def test_linked_conversion_sensitivity(self):
        reducer = Reducer(2, 57216)
        unpriced = compare(reducer)["scenarios"]
        self.assertNotIn("blocking_fpu_with_cvt", unpriced)
        priced = compare(reducer, adjacent_cvt_s_w=3072)["scenarios"]
        blocking = priced["blocking_fpu"]["reduction_count"]
        self.assertEqual(priced["blocking_fpu_with_cvt"]["reduction_count"], blocking + 6144)
        self.assertEqual(priced["blocking_fpu_with_cvt_interlock"]["reduction_count"], blocking + 7680)

    def test_linked_winner_is_charged_per_band(self):
        reducer = Reducer(2, 52608)
        baseline = compare(reducer, bands=3)["scenarios"]["issue_floor"]
        linked = compare(reducer, bands=3, winner_count=635)
        self.assertEqual(linked["winner_count"], 635)
        scenario = linked["scenarios"]["issue_floor"]
        self.assertEqual(scenario["resident_band_count"][0] - baseline["resident_band_count"][0], 64)
        self.assertEqual(scenario["serial_count"][0] - baseline["serial_count"][0], 3 * 64)
