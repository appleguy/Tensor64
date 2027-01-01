import unittest

from event_run import Program, parse


class EventRun(unittest.TestCase):
    def test_tape_has_header_memories_and_rows(self):
        raw = Program("a", b"\1" * 8, b"", 4, [(16, b"abcd")], [("dmem", 32, b"efgh")]).tape()
        self.assertEqual(len(raw), 24 + 8192 + 12 + 16)
        self.assertEqual(raw[-4:], b"efgh")

    def test_part_words_and_large_programs_are_refused(self):
        for bad in (Program("a", b"", b"", 0, [(2, b"abcd")]), Program("a", b"\0" * 4100, b"")):
            with self.assertRaises(ValueError):
                bad.tape()

    def test_events_carry_times_and_rules(self):
        row = parse(["a"], "KERNEL,DMA,0,375,188,1,0,a00,100,64\nKERNEL,END,0,1875,4,0")["a"]
        self.assertEqual((row["us"], row["wrong"], row["transfers"][0]["start_us"]), (10., 0, 2.))
        self.assertTrue(row["transfers"][0]["to_rdram"])


if __name__ == "__main__":
    unittest.main()
