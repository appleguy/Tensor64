"""Regression checks for the trace adapter, independent of the route corpus."""
import unittest
from dataclasses import replace
import json

from .test_v6_event_cost import synthetic_clock
from .test_v6_search_adapter import model
from .v6_token_timeline import (WAIT_FIELDS, Trace, _wait_polls, demand, head_waits,
                                phase, sector, validate)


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

    def test_repeated_waits_use_absolute_descriptor_and_the_same_owner(self):
        s = model().services["resident1"]
        s = replace(s, dat=(36000, *s.dat[1:]))
        t = Trace()
        t.now = origin = 1000.5
        keys = [9, 2, 4, 18]
        first = 63
        _, run = demand(t, 2, keys, (0,)*4, first, 0, [{} for _ in keys], s, synthetic_clock())
        idle = [e for e in t.events if e["kind"] == "demand_idle"]
        polls = {e["start"]:e for e in t.events if e["kind"] == "demand_head"}
        jobs = {e["job"]:e for e in t.events if e["kind"] == "sd_service"}
        by_band = {p["band"]:p["need"] for p in run["pi"]}
        self.assertEqual(len(idle), run["stats"]["idle"])
        self.assertEqual(sum(e["released"] for e in idle), len(run["wait_groups"]))
        self.assertEqual(t.now, origin+run["ticks"])
        self.assertGreater(idle[0]["attempts"], 1)
        self.assertEqual((idle[0]["job"], idle[0]["head_required"]), (63, 64))
        self.assertEqual(jobs[63]["ring_slot"], 63)
        self.assertEqual(jobs[64]["ring_slot"], 0)
        for e in idle:
            self.assertEqual(e["head_required"], first+by_band[e["band"]])
            self.assertEqual(e["raw_end"], jobs[e["job"]]["end"])
            self.assertEqual(e["visible_by"], e["raw_end"]+s.visibility)
            self.assertEqual(e["key"], keys[e["rank"]])
            self.assertEqual(e["released"], e["attempt"] == e["attempts"])
            self.assertLess(e["head_before"], e["head_required"])
            self.assertEqual(e["released"], e["head"] >= e["head_required"])
            poll = polls[e["end"]]
            self.assertEqual((poll["sample"], poll["end"], poll["head"]),
                             (e["sample"], e["poll_end"], e["head"]))
            self.assertLessEqual(e["visible_by"], e["release_sample"])
            self.assertLess(e["release_sample"], e["release_end"])

    def test_midpoint_tie_and_skipped_head_do_not_relabel_blocker(self):
        # The first poll advances without releasing. The second samples
        # exactly at the fence and reports one extra completed job.
        run = dict(wait_groups=[dict(band=29, need=2, first_read=0, stop_read=2,
                                     raw_end=19, visible_by=20)],
                   reads=[(10, 12, 1), (17, 24, 3)])
        a, b = _wait_polls(run, [9, 2, 4, 18], 510, 100.5)
        self.assertFalse(a["released"])
        self.assertEqual((b["rank"], b["local_band"], b["job"], b["head"]), (1, 1, 511, 513))
        self.assertEqual(a["release_sample"], b["visible_by"])
        self.assertEqual(b["release_end"], 124.5)
        run["wait_groups"][0]["visible_by"] += 1
        with self.assertRaisesRegex(ValueError, "visibility"):
            list(_wait_polls(run, [9, 2, 4, 18], 510, 100.5))

    def test_sidecar_permits_only_extra_wait_metadata(self):
        e = dict(kind="demand_idle", layer=0, start=1, end=8, **dict.fromkeys(WAIT_FIELDS, 0))
        e.update(head_required=1, raw_end=3, visible_by=6)
        job = dict(kind="sd_service", layer=0, rank=0, key=0, job=0, end=3, visible_by=6)
        trace = dict(clock_hz=46875000, capture={}, runs={"a":dict(events=[job, e], wall=10)})
        old = json.loads(json.dumps(trace))
        for k in WAIT_FIELDS:
            old["runs"]["a"]["events"][1].pop(k)
        self.assertEqual(head_waits(trace, old)["runs"]["a"][0]["job"], 0)
        self.assertEqual(e["visible_by"], 6)
        old["runs"]["a"]["wall"] += 1
        with self.assertRaisesRegex(ValueError, "differs"):
            head_waits(trace, old)
        job["end"] += 1
        with self.assertRaisesRegex(ValueError, "descriptor"):
            head_waits(trace, old)


# Author · tensor64-sim · Codex GPT-6.2 Sol · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-dlq.12.45.3.1
