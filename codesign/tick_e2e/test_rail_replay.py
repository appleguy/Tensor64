import unittest
from dataclasses import replace

from codesign.tick_e2e.rail_replay import Transfer, dma_overlap_bounds, overlap, pi_windows, replay


class OccupancyTest(unittest.TestCase):
    @staticmethod
    def bounds(packets, busy):
        return dma_overlap_bounds(packets, busy, unit_bytes=8, ticks_per_unit=3)

    def test_half_open_union(self):
        self.assertEqual(overlap([(9, 10), (1, 6), (4, 8)], [(8, 9)]), 0)
        self.assertEqual(overlap([(0, 3), (5, 10)], [(2, 6), (3, 9)]), 5)
        self.assertEqual(overlap([], [(2, 3)]), 0)

    def test_slack_in_each_packet(self):
        # Each packet needs six transfer ticks. Only the second is forced into PI.
        self.assertEqual(self.bounds([(0, 12, 16), (12, 20, 16)], [(10, 17)]), (3, 7))
        self.assertEqual(self.bounds([(0, 6, 16)], [(0, 2), (5, 6)]), (3, 3))

    def test_reject_double_count_and_impossible_span(self):
        for windows in ([(1, 8, 8), (7, 11, 8)], [(0, 2, 8)], [(0, 6, 9)]):
            with self.assertRaises(ValueError):
                self.bounds(windows, [(0, 10)])

    def test_other_bus(self):
        self.assertEqual(dma_overlap_bounds([(1, 8, 48)], [(0, 6)],
                                            unit_bytes=16, ticks_per_unit=2), (4, 5))
        with self.assertRaises(ValueError):
            dma_overlap_bounds([], [], unit_bytes=0, ticks_per_unit=2)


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


class PiWindows(unittest.TestCase):
    def setUp(self):
        self.issues = [('sd', 0, 3, 256, 256), ('pi', 2, 256, 400, 256),
                       ('sd', 4, 6, 512, 128), ('sd', 6, 7, 128, 128),
                       ('sd', 8, 8, 384, 128), ('pi', 9, 384, 400, 128)]
        self.ends = [('finish', 5, 400, 256), ('idle', 8, 400, 256),
                     ('finish', 10, 400, 128), ('idle', 11, 400, 128)]

    def test_disjoint_posts_and_immediate_reuse(self):
        windows = pi_windows(self.issues, self.ends, [0, 8, 12])
        self.assertEqual(windows[0], dict(joins=1, joined_bytes=256, issue_to_finish=3,
                                          finish_to_idle=3, sd_starts_during_dma=1,
                                          sd_starts_before_idle=1))
        self.assertEqual(windows[1]['joined_bytes'], 128)

    def test_partial_alias_before_finish_and_before_idle(self):
        for index in (2, 3):
            rows = self.issues.copy()
            rows[index] = ('sd', rows[index][1], 6, 384, 128)
            with self.assertRaisesRegex(ValueError, 'overwrites'):
                pi_windows(rows, self.ends, [0, 12])

    def test_engine_busy_or_unobserved_completion(self):
        with self.assertRaisesRegex(ValueError, 'issue after idle'):
            pi_windows(self.issues[:2] + [('pi', 7, 512, 400, 128)], self.ends, [0, 12])
        for events in (self.ends[:-1], self.ends + self.ends, self.ends[::-1],
                       [('finish', 5, 416, 256)] + self.ends[1:],
                       [('finish', 5, 400, 128)] + self.ends[1:],
                       [('finish', 1, 400, 256)] + self.ends[1:]):
            with self.assertRaises(ValueError):
                pi_windows(self.issues, events, [0, 12])
        with self.assertRaisesRegex(ValueError, 'phase mismatch'):
            pi_windows(self.issues, self.ends, [0, 7, 12])


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
