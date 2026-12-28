from types import SimpleNamespace
import unittest

from .v8_native_residency import Experts, PAGE, SECTOR, pin_map, prompt_admissions, split_pi


def callback(sector, sectors):
    return SimpleNamespace(file_sector=sector, sectors=sectors)


def band(expert, item="gate", number=0, layer=0, jobs=1, phase="prefill"):
    return SimpleNamespace(expert=expert, item=item, number=number, layer=layer, jobs=jobs, phase=phase)


class ResidencyTest(unittest.TestCase):
    def test_packed_source_splits_at_exact_page_end(self):
        self.assertEqual(split_pi(PAGE - SECTOR, 3*SECTOR), (SECTOR, 2*SECTOR))
        self.assertEqual(split_pi(PAGE, PAGE), (PAGE,))

    def test_contained_pin_fills_page_hole_without_overlap(self):
        plan = [callback(0, 157), callback(157, 157), callback(314, 99)]
        addresses, end = pin_map(plan, PAGE, 3*PAGE, contained=True)
        self.assertEqual(addresses[(314, 99)], PAGE + 157*SECTOR)
        self.assertEqual(addresses[(157, 157)], 2*PAGE)
        self.assertLessEqual(end, 3*PAGE)
        self.assertTrue(all(len(split_pi(addr, n*SECTOR)) == 1
                            for (_, n), addr in addresses.items()))

    def test_evict_and_reuse_only_at_next_gate(self):
        pool = Experts(PAGE, 1)
        self.assertEqual(pool.request(callback(50, 2), band(1)), (PAGE, False))
        self.assertEqual(pool.request(callback(52, 2), band(1, "down")), (PAGE+2*SECTOR, False))
        self.assertEqual(pool.request(callback(50, 2), band(1)), (PAGE, True))
        self.assertEqual(pool.request(callback(70, 2), band(2)), (PAGE, False))
        self.assertEqual(pool.evictions, 1)
        self.assertEqual(pool.request(callback(50, 2), band(1)), (PAGE, False))

    def test_prompt_choice_does_not_use_later_demands(self):
        work = dict(enumerate([band(1, jobs=2), band(2, jobs=3),
                               band(3, jobs=20, phase="decode1"), band(4, layer=1)]))
        self.assertEqual(prompt_admissions(work, 2, 2), {(0, 2), (1, 4)})
