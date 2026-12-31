"""Bad and repaired programs for the two copy rules, read from git history."""
from pathlib import Path
import subprocess
import unittest

from codesign.tick_e2e.sp_copy_check import arrays, check

REPO = Path(__file__).resolve().parents[2]
BAD, GOOD = 'ea367ec2f', 'd18ca2367'


def rules(commit, name):
    text = subprocess.run(['git', '-C', str(REPO), 'show', f'{commit}:benchmarks/n64/tinybrain_packed_kernels/{name}_words.inc'],
                          check=True, capture_output=True, text=True).stdout
    found = list(arrays(text))
    assert found
    return [sorted({rule for rule, _ in check(words).fails}) for _, words in found]


def mtc0(rt, rd):
    return 0x40800000 | rt << 16 | rd << 11


def ori(rt, value):
    return 0x34000000 | rt << 16 | value


def lqv(at):
    return 0xc8002000 | at // 16


# two copies queued: 288 bytes to 0, then 1664 to 0x240; wait for DMA_FULL; then the given words
HEAD = [ori(1, 287), mtc0(0, 0), mtc0(0, 1), mtc0(1, 2), ori(2, 0x240), ori(3, 1663),
        mtc0(2, 0), mtc0(0, 1), mtc0(3, 2), 0x40042800, 0, 0x1480fffd, 0]


class Rules(unittest.TestCase):
    def test_address_after_length(self):
        self.assertEqual(rules(BAD, 'q4_pair'), [[1]])
        self.assertEqual(rules(GOOD, 'q4_pair'), [[]])

    def test_last_bytes_after_full(self):
        self.assertEqual(rules(BAD, 'q6s'), [[2]])
        self.assertEqual(rules(GOOD, 'q6s'), [[]])

    def test_address_in_a_delay_slot_target(self):
        words = [ori(1, 7), mtc0(0, 0), mtc0(0, 1), 0x10000002, mtc0(1, 2), 13, mtc0(0, 0), 13]
        self.assertEqual({k[0] for k in check(words).fails}, {1})

    def test_landing(self):
        self.assertTrue(check(HEAD + [lqv(272), 13]).fails)
        self.assertFalse(check(HEAD + [lqv(0), 13]).fails)
        self.assertTrue(check(HEAD + [0] * 20 + [lqv(272), 13]).fails)
        self.assertFalse(check(HEAD + [0] * 21 + [lqv(272), 13]).fails)

    def test_margins(self):
        early = check(HEAD + [lqv(272), 13]).early
        self.assertEqual(early['full', len(HEAD)], 5)
        self.assertEqual(check(HEAD + [0] * 6 + [lqv(272), 13]).early['full', len(HEAD) + 6], 11)
        self.assertTrue(check(HEAD[:9] + [lqv(272), 13]).open)

    def test_place_in_the_queued_copy(self):
        def wait(limit):                            # mfc0 $4, DMA_SPADDR; sltiu; bnez back; nop
            return HEAD[:9] + [0x40040000, 0x2c840000 | limit, 0x1480fffd, 0, lqv(272), 13]
        good = check(wait(0x2c0))
        self.assertFalse(good.fails or good.unproven or good.open)
        self.assertEqual(good.early['place', 13], 21)
        self.assertTrue(check(wait(0x100)).unproven)

    def test_unproven_is_said(self):
        self.assertTrue(check([mtc0(5, 2), mtc0(5, 2)] + HEAD[9:] + [lqv(0), 13]).unproven)


if __name__ == '__main__':
    unittest.main()

# Author: t64-sim, Claude Opus 5.6, session 2a9e64f1
