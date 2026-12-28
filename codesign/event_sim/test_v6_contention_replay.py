import unittest

from .v6_contention_replay import gate_projection, local_clock
from .v6_pi_lookahead import SplitProbe


class ReplayTest(unittest.TestCase):
    def test_head_gate_prices_one_retry(self):
        self.assertEqual(gate_projection(0, (9273, 9429), 7994, 200, 3142)["net_saved"], 7994)
        result = gate_projection(0, (9273, 9429), 11408, 200, 3142)
        self.assertEqual(result["shifted_samples"], [-2057, 1085])
        self.assertEqual(result["net_saved"], 8266)

    def test_exact_visibility_threshold_and_multiple_retries(self):
        self.assertEqual(gate_projection(0, (9273, 9429), 9151, 200, 3142)["retry_count"], 0)
        self.assertEqual(gate_projection(0, (9273, 9429), 9152, 200, 3142)["retry_count"], 1)
        self.assertEqual(gate_projection(0, (9273, 9429), 12294, 200, 3142)["retry_count"], 2)

    def test_local_paid_join_and_busy_fallback(self):
        clock = SplitProbe(probe=283, low_to_len=38, low_lead=76, low_join=196, first_work=14858)
        inputs = ((0, 28144), 13033, (0, 11494), 492)
        result = local_clock(*inputs, clock)
        self.assertEqual(result["high_join"], 15633)
        self.assertEqual(result["low_join"], 29191)
        self.assertEqual(result["saved"], 10939)
        self.assertEqual(local_clock(inputs[0], 14859, *inputs[2:], clock),
                         {"sample": 14858, "hit": False, "saved": -283})


if __name__ == "__main__":
    unittest.main()
