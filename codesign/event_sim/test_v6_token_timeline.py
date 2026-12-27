"""Regression checks for the trace adapter, independent of the route corpus."""
import unittest

from .v6_token_timeline import phase, sector, validate


class TokenTimelineTest(unittest.TestCase):
    def test_phase_uses_earlier_positions_and_resets_only_at_fold(self):
        rows = [[0,1]]
        tail = 0
        for step in (1,2):
            layers = []
            for layer in range(12):
                depths = [3,2,2,2] if layer%2 else [0,0,0,0]
                layers.append([*depths,(tail+8)%64])
                tail += 48-sum(depths)
            rows.append([2,step,*layers])
        starts,end = phase(rows,2,2)
        self.assertEqual(starts[0],522)
        self.assertEqual(starts[1],570)
        self.assertEqual(end,1044)
        rows[-1][-1][-1] ^= 1
        with self.assertRaisesRegex(ValueError,"ring phase"):
            phase(rows,2,2)

    def test_sector_offsets_are_expert_and_layer_relative(self):
        self.assertEqual(sector(0,0,256),256)
        self.assertEqual(sector(1,0)-sector(0,23),2448)
        self.assertEqual(sector(3,4,9)-sector(3,4),9)

    def test_head_must_wait_for_join_but_can_start_at_join(self):
        events = [dict(kind="sync_pi",start=0,end=5,additive=True),
                  dict(kind="pi",start=0,end=5),
                  dict(kind="demand_head",start=5,end=6,additive=True)]
        run = dict(events=events,layers=[],wall=6)
        validate(run)
        events[0]["end"] = events[-1]["start"] = 4
        with self.assertRaisesRegex(ValueError,"during PI"):
            validate(run)


# Author · tensor64-sim · Codex GPT-6.2 Sol · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-dlq.12.45.3.1
