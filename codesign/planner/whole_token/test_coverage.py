import unittest

from coverage import coverage, lines


class Coverage(unittest.TestCase):
    def standing(self, work, settings, refills):
        return {row["part"]: row["standing"] for row in coverage(work, settings, None, refills)}

    def test_a_bare_description_admits_what_it_lacks(self):
        work = dict(stages=[dict(blocks=[dict(name="a", bytes=16)])])
        found = self.standing(work, {}, dict(standing="missing", why="no line tape of this program"))
        for part in ("CPU or RSP", "CPU caches", "prompt positions a launch", "cartridge memory rows"):
            self.assertEqual(found[part], "missing", part)

    def test_offered_choices_and_priced_refills_move_up(self):
        work = dict(stages=[dict(blocks=[], kind="norm", either=dict(CPU={}, RSP={}))], jobs=dict(q4={}))
        settings = {"norm": ("CPU", "RSP"), "q4: positions a launch": (2, 1)}
        found = self.standing(work, settings, dict(standing="priced", source="tape"))
        self.assertEqual((found["CPU or RSP"], found["prompt positions a launch"], found["CPU caches"]),
                         ("chosen", "chosen", "priced only"))

    def test_one_option_is_no_choice(self):
        found = self.standing(dict(stages=[], jobs=dict(q4={})), {"q4: positions a launch": (1,)}, dict(standing="missing", why="x"))
        self.assertEqual(found["prompt positions a launch"], "missing")

    def test_sizes_ruled_out_were_a_choice(self):
        found = self.standing(dict(stages=[], jobs=dict(q4=dict(most=16))), {"q4: positions a launch": (16,)}, dict(standing="missing", why="x"))
        self.assertEqual(found["prompt positions a launch"], "chosen")

    def test_headline_counts_what_is_not_chosen(self):
        self.assertIn("1 of 2", lines([dict(part="a", standing="chosen", why=""), dict(part="b", standing="missing", why="")])[0])
        self.assertEqual(lines([dict(part="a", standing="chosen", why="")])[0], "covers the whole machine")


if __name__ == "__main__":
    unittest.main()
