import unittest

from queue_events import CODES, decode


def log(words, at=0):
    return (f"TBDS,EVENTS,i=3,words={len(words)},drop=0,unit=4,hz=46875000,cost64=0\n"
            f"TBDS,EV,at={at}," + "".join(f"{w:04x}" for w in words) + "\n")


class Decode(unittest.TestCase):
    def test_times_and_values(self):
        code = {n: i << 11 for i, n in enumerate(CODES)}
        words = [code["OP"] | 5, 7,
                 code["PI_APPEND"] | 0x7ff, 0x900, 0x8000 | 256,
                 code["PAD"] | 0x7ff, 0xffff, code["BLOCK"] | 1, 1, 2, 3, 4, 5, 6]
        _, events = decode(log(words))
        self.assertEqual(events, [
            (20, "OP", [7]), (20 + 4 * 0x900, "PI_APPEND", [4096, 1]),
            (20 + 4 * (0x900 + 0xffff + 1), "BLOCK", [4, 8, 12, 16, 20, 24])])

    def test_a_cut_log_is_refused(self):
        with self.assertRaises(ValueError):
            decode(log([1 << 11, 0], at=4))
        with self.assertRaises(ValueError):
            decode("TBDS,END")


if __name__ == "__main__":
    unittest.main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
