import unittest

from check_list import check

# Two landings in each memory, used in turn. Line order in the file is not the order of events.
GOOD = """token 0
card 0 0 1024 0x10100000 - -
card 1 2 1024 0x10100400 - -
card 2 4 1024 0x10100000 0 -
move 0 0x10100000 0x80100000 1024 0 - -
move 1 0x10100400 0x80100400 1024 1 - -
move 2 0x10100000 0x80100000 1024 2 0 -
move 3 0x10200000 0x80100400 1024 - 1 -
work 0 0x80100000 1024 10.000 100.000 0 q8:1024
work 1 0x80100400 1024 10.000 100.000 1 q8:1024
work 2 0x80100000 1024 10.000 100.000 2 q8:1024
step 3 5.000 0.000 norm
work 4 0x80100400 1024 10.000 100.000 3 q8:512,q8:512
work 5 0x80200000 1024 10.000 100.000 - q8:1024"""


class CheckList(unittest.TestCase):
    def refused(self, old, new, words):
        self.assertIn(old, GOOD)
        problems = check(GOOD.replace(old, new).splitlines(), {"q8"})
        self.assertTrue(any(words in line for line in problems), problems)

    def test_a_good_list_passes(self):
        self.assertEqual(check(GOOD.splitlines(), {"q8"}), [])

    def test_space_filled_again_before_its_last_reader(self):
        self.refused("0x10100000 0 -", "0x10100000 - -", "card 2: fills space that move 0 may still read")
        self.refused("1024 2 0 -", "1024 2 - -", "move 2: fills space that work 0 may still read")

    def test_an_indirect_wait_is_enough(self):
        # Work 1 comes after work 0, so waiting for it frees work 0's space too.
        self.assertEqual(check(GOOD.replace("1024 2 0 -", "1024 2 - 1").splitlines()), [])

    def test_a_home_is_never_filled_while_it_is_still_read(self):
        self.refused("0x80200000 1024", "0x80100000 1024", "may still read (its home)")

    def test_source_never_filled(self):
        self.refused("move 1 0x10100400", "move 1 0x10100800", "move 1: reads bytes that card 1 did not fill")
        self.refused("work 1 0x80100400", "work 1 0x80100600", "work 1: reads bytes that move 1 did not fill")

    def test_wrong_memory(self):
        self.refused("card 1 2 1024 0x10100400", "card 1 2 1024 0x80100400", "card 1: fills bytes outside the cartridge")

    def test_ring_of_waits(self):
        self.refused("1024 0 - -", "1024 0 2 -", "lines wait on each other")

    def test_wait_for_a_missing_line(self):
        self.refused("1024 - 1 -", "1024 - 9 -", "move 3: waits for work 9, which is not in the list")

    def test_unknown_kernel(self):
        self.refused("3 q8:512,q8:512", "3 q8:512,q5:512", "work 4: the guest has no kernel 'q5'")


if __name__ == "__main__":
    unittest.main()
