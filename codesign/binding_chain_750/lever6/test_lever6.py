"""Reconstruction, stage-only probes, and guarded source anchors."""
import json
from pathlib import Path
import tempfile
import unittest

from . import pi_timeline, stage_pi

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working")
MAIN = ROOT / "benchmarks/n64/heldout_x5_v6/x5v6_main.c"
EDGE = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h"
LOG = PRIVATE / "b-7bk-edge-stamps-run2/guest_usb.log"


class Lever6(unittest.TestCase):
    def test_probe_staging_no_unintended_edits(self):
        raw = EDGE.read_bytes()
        staged = stage_pi.probe_header(raw)
        self.assertNotEqual(raw, staged)
        self.assertIn(b"event==EV_PI_ISSUE || event==EV_PI_COMPLETE", staged)
        self.assertIn(b"event==90", staged)
        self.assertIn(b"g3_edge_main[1600]", staged)
        self.assertEqual(raw.count(b"static g3_edge g3_edge_main[640]"), 1)
        with self.assertRaises(ValueError):
            stage_pi.probe_header(staged)
        main = MAIN.read_text()
        staged_main = stage_pi.probe_main(main)
        self.assertIn("g3_edge_event(90", staged_main)
        self.assertIn("g3_edge_event(91,next_pos,0)", staged_main)
        self.assertNotIn("g3_edge_event(90", main)
        with self.assertRaises(ValueError):
            stage_pi.probe_main(staged_main)

    def test_route_wakeup_is_post_publish(self):
        source = MAIN.read_text()
        patched = stage_pi.route_wakeup(source)
        self.assertIn("if (p5_active && policy_irq(s->policy) && !chain.sd_hold)", patched)
        self.assertEqual(patched.count("chain_poll_guarded();"),
                         source.count("chain_poll_guarded();") + 1)
        with self.assertRaises(ValueError):
            stage_pi.route_wakeup(patched)

    def test_true_ring_trace_has_no_event_loss_and_covers_128(self):
        if not LOG.exists():
            self.skipTest("private physical receipt not mounted")
        tokens = pi_timeline.parse(LOG)
        self.assertEqual(len(tokens), 128)
        self.assertTrue(all(t.lost == 0 for t in tokens))
        rows, missing = pi_timeline.reconstruct(tokens)
        d = pi_timeline.summarize(tokens, rows, missing)
        self.assertEqual(d["stable_tokens"], 126)
        self.assertEqual(missing["completion_without_issue"], 1)
        for t in tokens:
            self.assertEqual(
                sum(x["duration_ticks"] for x in rows if x["token"] == t.index),
                t.end - t.start)
        self.assertGreater(d["stable_mean"]["ring_nontransfer_ms"], 40)
        self.assertLess(d["stable_mean"]["ring_nontransfer_ms"], 100)

    def test_probe_reason_gap(self):
        from . import probe_cause
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "log"
            lines = ["T64EDGE,META,timer=0,main=7,irq=1,lost_main=0,lost_irq=0"]
            for tick, event, id_, detail in [
                (10, 83, 126, 0), (20, 1, 1262, 0),
                (40, 67, 1262, 0), (50, 69, 1263, 5),
                (70, 82, 1260, 0), (80, 1, 1263, 0),
                (90, 67, 1263, 0), (100, 84, 126, 0)]:
                lines.append(f"T64EDGE,EVENT,tick={tick},event={event},id={id_},detail={detail},irq=0")
            log.write_text("\n".join(lines)+"\n")
            gaps, summary = probe_cause.analyze(log)
            self.assertEqual(len(gaps), 1)
            self.assertEqual(gaps[0]["primary"], "ring_ownership_confirmed_at_sample")
            self.assertIn("ring_slot_occupied", gaps[0]["tags"])
            self.assertEqual(summary["gap_count"], 1)

    def test_tick_wrap_unwrap(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "capture.log"
            path.write_text(
                "T64EDGE,TOKEN_BOUNDARY,index=0,start=4294967280,elapsed=100,main=2,irq=0,lost_main=0,lost_irq=0\n"
                "T64EDGE,EVENT,tick=4294967290,event=1,id=3,detail=0,irq=0\n"
                "T64EDGE,EVENT,tick=20,event=67,id=3,detail=0,irq=0\n"
                "T64EDGE,TOKEN_BOUNDARY,index=1,start=180,elapsed=100,main=2,irq=0,lost_main=0,lost_irq=0\n"
                "T64EDGE,EVENT,tick=190,event=66,id=3,detail=0,irq=0\n"
                "T64EDGE,EVENT,tick=220,event=68,id=3,detail=0,irq=0\n")
            tokens = pi_timeline.parse(path)
            self.assertEqual(tokens[1].start - tokens[0].start, 196)
            rows, missing = pi_timeline.reconstruct(tokens)
            self.assertFalse(missing)
            self.assertEqual(sum(r["duration_ticks"] for r in rows if r["token"] == 0), 100)
            self.assertEqual(sum(r["duration_ticks"] for r in rows if r["token"] == 1), 100)


if __name__ == "__main__":
    unittest.main()
