import unittest
from sc64_openflow_preflight import inspect_conversion


class ConversionGuardTest(unittest.TestCase):
    def test_detects_both_known_broken_hierarchy_assignments(self):
        text = '''assign n64_pi_ad = n64_pi_inst.n64_pi_ad;
  assign n64_pi_ad = n64_top_inst.n64_pi_ad;'''
        self.assertEqual(inspect_conversion(text), 2)

    def test_does_not_confuse_other_nets(self):
        self.assertEqual(inspect_conversion('assign n64_pi_data = n64_top_inst.n64_pi_data;'), 0)
        self.assertEqual(inspect_conversion('tran (n64_pi_ad, n64_top_inst.n64_pi_ad);'), 0)


if __name__ == '__main__':
    unittest.main()
