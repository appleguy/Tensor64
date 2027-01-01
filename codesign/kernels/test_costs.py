import unittest

from costs import cost, table, transfers


class Costs(unittest.TestCase):
    def test_console_wins_and_event_is_named(self):
        self.assertTrue(cost("q4-24-pair")[1].startswith("console"))
        self.assertTrue(cost("q8 tile 8x256")[1].startswith("event"))

    def test_an_unknown_shape_stops(self):
        with self.assertRaises(KeyError):
            cost("q8 tile 8x512")

    def test_transfers_fit_inside_their_launch(self):
        for name, row in table().items():
            for start, length, kind, size in transfers(name):
                self.assertIn(kind, ("load", "store"))
                self.assertGreaterEqual(start, 0)
                self.assertLessEqual(start + length, row["event"]["us"] + 1)
                self.assertGreater(size, 0)


if __name__ == "__main__":
    unittest.main()
