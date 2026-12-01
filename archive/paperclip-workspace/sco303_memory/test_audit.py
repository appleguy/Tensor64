import unittest
from audit import STRICT, ROM_CAP, scenario, audit

class MemoryAudit(unittest.TestCase):
    def test_known_scenarios(self):
        self.assertEqual(scenario(128, False, False), 7_618_456)
        self.assertEqual(scenario(256, False, False), 7_966_616)
        self.assertEqual(scenario(256, True, True), 9_551_768)
    def test_closed_and_limits(self):
        e = dict.fromkeys(('linker_image','live_set','journal_overhead','ring_inventory'), True)
        self.assertTrue(audit(ROM_CAP, STRICT-5440, [136]*20, 1, True, e))
        self.assertFalse(audit(ROM_CAP+1, STRICT-5440, [136]*20, 1, True, e))
        self.assertFalse(audit(ROM_CAP, STRICT-5439, [136]*20, 1, True, e))
        self.assertFalse(audit(ROM_CAP, 0, [136]*20, 1, True, {}))
        self.assertFalse(audit(ROM_CAP, 0, [136]*20, 1, False, e))
        with self.assertRaises(ValueError): audit(ROM_CAP, 0, [], 1, True, e)
    def test_more_rings_are_charged(self):
        e = dict.fromkeys(('linker_image','live_set','journal_overhead','ring_inventory'), True)
        self.assertFalse(audit(ROM_CAP, STRICT-5440, [136]*21, 1, True, e))

if __name__ == '__main__': unittest.main()
