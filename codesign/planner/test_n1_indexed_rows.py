"""Indexed N1 sector bounds and the shared guest's padded PI subrange."""
import unittest

from codesign.planner.n1_full_host import plan_row, solve_wave


class IndexedRowTest(unittest.TestCase):
    model = {"schema": "tick-model-v1", "image": "fixture", "architecture": "n1",
             "layers": 1, "experts": 1, "top_k": 1}

    def plan(self, demand, extent=1024):
        return plan_row(self.model, 0, demand, extent, 9, (4096, 4608),
                        (1024, 2048), solve_wave)

    def test_nonzero_offset_and_padding_in_partial_final_sector(self):
        fields, actions, trace = self.plan((0, 8, 578, 66))
        self.assertEqual(fields, (0, 8, 1, 1, 4096, 66, 1024, 72, 66))
        self.assertEqual([action[1] for action in actions],
                         ["SD_ISSUE", "SD_READY", "PI_ISSUE", "PI_JOIN_RESTORE",
                          "USE", "RELEASE"])
        self.assertEqual(trace, ["SD,0,1,512,1,4096", "ROW_PI,0,4162,1024,72",
                                 "ROW_USE,0,578,66", "ROW_RELEASE,0,1024,72"])

    def test_reject_invalid_row_extents(self):
        cases = [((0, 8, 512, 66), 1024), ((0, 8, 578, 66), 1023),
                 ((0, 9, 644, 66), 1024), ((0, 0, 0, 0), 1024)]
        for demand, extent in cases:
            with self.subTest(demand=demand, extent=extent), self.assertRaises(ValueError):
                self.plan(demand, extent)


if __name__ == "__main__":
    unittest.main()
