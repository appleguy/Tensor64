"""Prediction-zero join, returned HEAD and interval conservation."""
import unittest

from . import test_v6_readout_fill as fixture, v6_first_readout_trace as trace
from .v6_stream_price import PINS, signed_stream
from .v6_tied import project


class FirstReadoutTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.test_v6_head_signed_stream import TARGET, receipt, runner
        panel = dict(signed_stream(runner.logs.verify(TARGET, receipt())),
                     rom_zhash=PINS[TARGET], evidence="MEASURED-PHYS")
        setup = dict(rom_zhash=PINS["v6-head-dual"], evidence="MEASURED-PHYS", init=dict(setup=500))
        # Stretch only the synthetic consumer so a list fits in sixteen full bands.
        for row in panel["details"]["b"]["cases"]:
            row["work"] += 1040000
            row["total"] += 1040000
        cls.head = project(panel, "strips", emit=True, setup_panel=setup)

    def record(self, mode):
        state = fixture.ReadoutFill()
        state.setUp()
        plan = state.plan("none" if mode == "phase" else mode, 1590)
        price = trace.fill.charge(plan, fixture.ENDPOINTS, fixture.SERVICE, self.head)
        return dict(price, mode=mode, start=1590, keys=plan.keys, jobs=plan.jobs)

    def expand(self, record):
        return trace.calendar(self.head, record, fixture.SERVICE, fixture.ENDPOINTS)

    def test_phase_preserves_emitted_clock_and_opening_wait(self):
        t = self.expand(self.record("phase"))
        self.assertEqual([s for s in t["spans"] if s[2] != ["pi_owner"]], self.head["spans"])
        self.assertEqual(t["ticks"], self.head["count"])
        self.assertEqual((t["cursor"], t["groups"], t["jobs"], t["last_head_return"]), (1590, [], [], None))
        self.assertEqual(t["empty_resources"], ["rsp", "sd", "sd_window"])
        self.assertEqual(len(t["bands"]), 308)
        self.assertEqual((t["bands"][-1]["row0"], t["bands"][-1]["bytes"]), (31928, 45360))
        first, second = t["bands"][:2]
        wait, = t["waits"]
        self.assertEqual((wait["start"], wait["release"]), (first["pi_start"], first["pi_end"]))
        self.assertEqual(second["pi_start"], first["work_start"])

    def test_fee_placement_partial_list_and_return_fence(self):
        r = self.record("all")
        t = self.expand(r)
        self.assertEqual(t["ticks"], self.head["count"] + 58292)
        self.assertEqual((len(t["jobs"]), t["cursor"], t["groups"][-1]["jobs"]), (107, 1697, 3))
        self.assertEqual(sum("Wrap SD" in s[3] for s in t["spans"]), 2)
        self.assertEqual(t["bands"][0]["join_end"]+3408, t["groups"][0]["publish_start"])
        for g, ref in zip(t["groups"], r["groups"], strict=True):
            self.assertEqual({k:g[k] for k in ref}, ref)
            jobs = [j for j in t["jobs"] if j["group"] == g["group"]]
            self.assertEqual(jobs[0]["start"], g["posted"])
            self.assertEqual(jobs[-1]["end"], g["end"])
            self.assertEqual(jobs[-1]["head"], g["full_head"])
            self.assertEqual({j["observed"] for j in jobs}, {g["observed"]})
            self.assertEqual(g["poll_sample"] + 175, g["observed"])
            self.assertLessEqual(g["visible"], g["poll_sample"])
            self.assertEqual(g["observed"] + 128*len(jobs), g["updates_end"])
        self.assertLess(t["last_head_return"], t["ticks"])
        self.assertEqual(sum(j["end"]-j["start"] for j in t["jobs"]), r["raw"])
        self.assertEqual(t["joint_pi"], r["joint_pi"])

    def test_reject_moved_group_and_uncharged_placement(self):
        for field in ("end", "visible", "observed", "posted", "full_head"):
            r = self.record("all")
            r["groups"][0][field] -= 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.expand(r)
        with self.assertRaises(ValueError):
            self.expand(dict(self.record("phase"), count=1))


if __name__ == "__main__":
    unittest.main()

# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.186
