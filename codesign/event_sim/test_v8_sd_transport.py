import unittest

from .v8_sd_transport import fold, read_pairs


class ReadPriceTest(unittest.TestCase):
    def setUp(self):
        self.physical = {"shapes": {str(n): {"pairs": [
            dict(n=n, off=i*256, direct=30, staged=30-delta, saved=delta)
            for i,delta in enumerate((1, 2, -1, 4) if n != 25 else (-2,-2,-2,-2))
        ]} for n in (25,158,204)}}

    def test_unknown_sizes_and_optional_regressing_arm(self):
        pairs = read_pairs(self.physical)
        rows = {(204,1): 2, (25,3): 1, (203,1): 3}
        large = fold(rows,pairs,(204,158),33)
        full = fold(rows,pairs,(204,158,25),33)
        self.assertEqual(large["deferred_calls"],4)
        self.assertEqual(full["deferred_sectors"],609)
        self.assertEqual(full["mean_count"]["saved"],1)
        self.assertEqual(large["paired_edge_saved_count"],[-2,8])
        self.assertEqual(large["phase_matches_by_model_base_mod256"][32],[2,408])
        self.assertEqual(full["phase_matches_by_model_base_mod256"][30],[1,25])

    def test_pair_difference_closes(self):
        self.physical["shapes"]["204"]["pairs"][0]["saved"] = 20
        with self.assertRaises(ValueError):
            read_pairs(self.physical)
