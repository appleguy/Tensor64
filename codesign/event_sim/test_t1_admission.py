import unittest

from .t1_admission import LayerFloor


class LayerFloorTest(unittest.TestCase):
    def setUp(self):
        self.pool = LayerFloor([])
        self.pool.live = {(0, i): (i, i) for i in range(3)}
        self.pool.live[(1, 0)] = (3, 3)
        self.pool.visits.update({(0, 0): 10, (0, 1): 11, (0, 2): 12, (1, 0): 1})

    def test_under_floor_prefers_second_hit_to_surplus(self):
        self.assertEqual(self.pool.choose((1, 1), {(0, 0)}), (1, 1))
        self.assertIn((0, 0), self.pool.live)
        self.assertIn((1, 0), self.pool.live)

    def test_protected_wave_forces_bypass(self):
        self.assertIsNone(self.pool.choose((1, 1), {(0, 0), (0, 1), (0, 2)}))
        self.assertEqual(len(self.pool.live), 4)

    def test_surplus_candidate_still_uses_frequency(self):
        self.assertIsNone(self.pool.choose((0, 3), set()))
        self.pool.visits[(0, 3)] = 15
        self.assertEqual(self.pool.choose((0, 3), set()), (0, 0))
        self.assertIn((1, 0), self.pool.live)

    def test_can_update_own_two_residents(self):
        self.pool.live.pop((0, 2))
        self.pool.visits[(0, 3)] = 15
        self.assertEqual(self.pool.choose((0, 3), {(0, 0)}), (1, 1))
