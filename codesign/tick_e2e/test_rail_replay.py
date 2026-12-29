import unittest
from dataclasses import replace

from codesign.tick_e2e.rail_replay import Transfer, replay


class Replay(unittest.TestCase):
    def setUp(self):
        self.load = Transfer(0, 6, 256, 400, 256, True)
        self.hit = Transfer(1, 7, 384, 1024, 128, False)
        self.rows = [('sd', 0, 6, 256, 256), ('pi', 1, 256, 400, 256),
                     ('pi', 4, 384, 1024, 128)]
        self.plan = [self.load, self.hit]

    def check(self, plan, rows, **kwargs):
        return replay(plan, rows, [0, 4, 8], 128, **kwargs)

    def test_hit_in_a_subrange(self):
        self.assertEqual(self.check(self.plan, self.rows)[1], dict(pi_calls=1, pi_bytes=128))

    def test_mutations_keep_byte_totals(self):
        for kwargs in (dict(lba=8), dict(ram=0), dict(phase=0), dict(cart=256)):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "outside the plan"):
                self.check([self.load, replace(self.hit, **kwargs)], self.rows)

    def test_incomplete_or_duplicate(self):
        for rows in (self.rows[:-1], self.rows + self.rows[-1:]):
            with self.assertRaises(ValueError):
                self.check(self.plan, rows)

    def test_partial_overwrite_before_pi(self):
        overwriter = Transfer(0, 3, 384, 0, 128, True)
        with self.assertRaisesRegex(ValueError, 'overwritten'):
            self.check([self.load, overwriter], [self.rows[0], ('sd', 1, 3, 384, 128),
                                               ('pi', 2, 384, 0, 128), ('pi', 3, 256, 400, 256)])

    def test_per_rail_clock_requires_producer_first(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.check(self.plan, [self.rows[1], self.rows[0], self.rows[2]], rail_clocks=True)
        with self.assertRaisesRegex(ValueError, 'outside ordered'):
            self.check(self.plan, [self.rows[0], self.rows[2], self.rows[1]], rail_clocks=True)
        with self.assertRaisesRegex(ValueError, 'outside ordered'):
            self.check(self.plan, self.rows[:2] + [('pi', 0, 384, 1024, 128)], rail_clocks=True)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
