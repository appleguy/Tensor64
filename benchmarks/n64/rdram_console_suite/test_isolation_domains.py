"""Host-only tests for the selector timing-domain overlap guard."""
import unittest

import verify_isolation as isolation


class TimingDomainGuardTests(unittest.TestCase):
    def test_onboard_selectors_exclude_their_own_region(self):
        for selector, address in ((0, 0x1000), (2, 0x201000)):
            with self.subTest(selector=selector):
                isolation.TARGET = isolation.TARGETS[selector]
                with self.assertRaises(ValueError):
                    isolation.reject_overlap('executable', address, address + 64)

    def test_pak_selectors_exclude_both_coupled_ranges(self):
        for selector in (4, 6):
            isolation.TARGET = isolation.TARGETS[selector]
            for name, address in (('stack', 0x401000), ('DMA', 0x601000)):
                with self.subTest(selector=selector, name=name):
                    with self.assertRaises(ValueError):
                        isolation.reject_overlap(name, address, address + 64)
            isolation.reject_overlap('chip0', 0x1000, 0x1040)

    def test_boundary_overlap_is_rejected(self):
        isolation.TARGET = isolation.TARGETS[2]
        with self.assertRaises(ValueError):
            isolation.reject_overlap('crossing DMA', 0x1ffff0, 0x200010)
        isolation.reject_overlap('adjacent', 0x1ffff0, 0x200000)


if __name__ == '__main__':
    unittest.main()
