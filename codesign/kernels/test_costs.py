import unittest

from costs import blocks, cost, table, transfers


class Costs(unittest.TestCase):
    def test_console_wins_and_event_is_named(self):
        self.assertTrue(cost("q4-24-pair")[1].startswith("console"))
        self.assertTrue(cost("q8 tile 8x128")[1].startswith("event"))

    def test_an_unknown_shape_stops(self):
        with self.assertRaises(KeyError):
            cost("q8 tile 8x512")

    def test_scan_and_attention_are_idle_bus_event_costs(self):
        names = ["scan first pass 256x512",
                 *(f"attention score 4 queries, {n} positions" for n in (8, 24, 64, 128))]
        for name in names:
            with self.subTest(name=name):
                self.assertNotIn("console", table()[name])
                self.assertEqual(table()[name]["event"]["bus"], "idle")
                self.assertGreater(table()[name]["event"]["output_words_exact"], 0)
                self.assertTrue(cost(name)[1].startswith("event"))

    def test_transfers_fit_inside_their_launch(self):
        for name, row in table().items():
            if "blocks" in row:
                continue
            for start, length, kind, size in transfers(name):
                self.assertIn(kind, ("load", "store"))
                self.assertGreaterEqual(start, 0)
                self.assertLessEqual(start + length, row["event"]["us"] + 1)
                self.assertGreater(size, 0)

    def test_blocks_fill_their_launch(self):
        for name, row in table().items():
            if "blocks" in row:
                self.assertAlmostEqual(sum(b[1] for b in blocks(name)), cost(name)[0], delta=0.1)
                with self.assertRaises(KeyError):
                    transfers(name)


if __name__ == "__main__":
    unittest.main()
