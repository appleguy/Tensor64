#!/usr/bin/env python3
"""Acceptance tests for g2b_staged_integrated_rebind_v1 (issue SCO-302).

Covers the G2-B re-binding of the SCO-632 two-arm ordering scheduler on
synthetic and hand-crafted pools only (no real data):
  * profile integrals: both arms integrate exactly to the G2-B endpoint,
    meet exactly at the 0.85 boundary, decay segments identical;
  * validation rejections (unknown format, nonpositive positions, both
    label fields set, negative count, labels on general, empty pool);
  * synthetic pool exact endpoint shares and determinism;
  * manifest: identical (format, positions) multiset in every arm/seed
    block, span-level shares within +/-0.5 pp, whole-run arm equality to
    1e-12, cumulative at 0.85 within the stable-end tolerance;
  * same seed byte-identical manifest; different seed changes order but
    not the multiset;
  * milestone mechanics on a hand-crafted pool with overlapping explicit
    labels (global dedup, save boundary on stride, overshoot, exposures,
    unreachable milestone rejected by name and never reached);
  * infeasible pools raise clear errors (off endpoint mix; milestone
    shortfall named);
  * verify_manifest round-trip and CLI dry-run receipt contents.

Evidence class: HOST/ANALYTIC (deterministic CPU accounting; no GPU, no N64).
Run: /Volumes/NVM/AI_Coding_Projects/Tensor64/.venv/bin/python -m pytest \
    test_g2b_staged_integrated_rebind_v1.py -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import g2b_staged_integrated_rebind_v1 as g2b

TOL = g2b.SPAN_TOL


def span_shares(entries, total, a, b):
    """Realized (general, chat) shares within running-fraction [a, b)."""
    g = 0.0
    c = 0.0
    cum = 0
    for e in entries:
        lo = max(cum / total, a)
        hi = min((cum + e["positions"]) / total, b)
        if hi > lo:
            if e["format"] == "general":
                g += hi - lo
            else:
                c += hi - lo
        cum += e["positions"]
    span_len = b - a
    return {"general": g / span_len, "chat": c / span_len}


class _ManifestCache:
    """Build each (pool, seeds, milestone, stride) manifest once per process."""

    store = {}

    @classmethod
    def get(cls, seeds=(1996, 1997), milestone=1000, stride=1000):
        key = (seeds, milestone, stride)
        if key not in cls.store:
            pool = g2b.build_synthetic_pool_g2b()
            cls.store[key] = (pool, g2b.build_manifest(pool, seeds, milestone, stride))
        return cls.store[key]


class ProfileTests(unittest.TestCase):
    def test_both_arms_integrate_to_endpoint(self):
        for prof in (g2b.control_profile(), g2b.challenger_profile()):
            got = g2b.profile_integrated_endpoint(prof)
            self.assertAlmostEqual(got[0], g2b.ENDPOINT[0], delta=1e-12)
            self.assertAlmostEqual(got[1], g2b.ENDPOINT[1], delta=1e-12)

    def test_both_arms_meet_at_stable_boundary(self):
        for prof in (g2b.control_profile(), g2b.challenger_profile()):
            got = prof.cumulative(g2b.BOUNDARY)
            self.assertAlmostEqual(got[0], g2b.STABLE_END[0], delta=1e-12)
            self.assertAlmostEqual(got[1], g2b.STABLE_END[1], delta=1e-12)

    def test_challenger_midpoint_cumulative(self):
        got = g2b.challenger_profile().cumulative(0.425)
        self.assertAlmostEqual(got[0], 0.414375, delta=1e-12)
        self.assertAlmostEqual(got[1], 0.010625, delta=1e-12)

    def test_decay_segments_identical(self):
        cp = g2b.control_profile()
        ch = g2b.challenger_profile()
        self.assertEqual(ch.points[-1].shares, cp.points[-1].shares)

    def test_stable_end_is_cumulative_not_a_mix(self):
        # sanity: 0.8075 + 0.0425 = 0.85 (positions consumed by the boundary)
        self.assertAlmostEqual(sum(g2b.STABLE_END), g2b.BOUNDARY, delta=1e-12)


class ValidationTests(unittest.TestCase):
    def _ok(self):
        return [
            g2b.Example(idx=0, format="general", positions=100),
            g2b.Example(idx=1, format="chat", positions=50, unique_label_count=10),
        ]

    def test_rejects_unknown_format(self):
        ex = self._ok()[0]
        ex.format = "poetry"  # type: ignore[misc]
        with self.assertRaises(ValueError):
            g2b.validate_example(ex)

    def test_rejects_nonpositive_positions(self):
        ex = self._ok()[0]
        ex.positions = 0  # type: ignore[misc]
        with self.assertRaises(ValueError):
            g2b.validate_example(ex)

    def test_rejects_both_label_fields(self):
        ex = g2b.Example(idx=1, format="chat", positions=50,
                         labels=frozenset({"a"}), unique_label_count=3)
        with self.assertRaises(ValueError):
            g2b.validate_example(ex)

    def test_rejects_negative_label_count(self):
        ex = g2b.Example(idx=1, format="chat", positions=50, unique_label_count=-1)
        with self.assertRaises(ValueError):
            g2b.validate_example(ex)

    def test_rejects_labels_on_general(self):
        ex = g2b.Example(idx=0, format="general", positions=100,
                         unique_label_count=5)
        with self.assertRaises(ValueError):
            g2b.validate_example(ex)

    def test_rejects_empty_pool(self):
        with self.assertRaises(ValueError):
            g2b.pool_actual_mix([])


class SyntheticPoolTests(unittest.TestCase):
    def test_exact_endpoint_shares(self):
        pool = g2b.build_synthetic_pool_g2b()
        g, c = g2b.pool_actual_mix(pool)
        self.assertAlmostEqual(g, g2b.ENDPOINT[0], delta=1e-12)
        self.assertAlmostEqual(c, g2b.ENDPOINT[1], delta=1e-12)

    def test_deterministic(self):
        a = json.dumps([vars(e) for e in g2b.build_synthetic_pool_g2b()], sort_keys=True)
        b = json.dumps([vars(e) for e in g2b.build_synthetic_pool_g2b()], sort_keys=True)
        self.assertEqual(a, b)

    def test_chat_label_counts_in_prereg_range(self):
        pool = g2b.build_synthetic_pool_g2b()
        for e in pool:
            if e.format == "chat":
                self.assertIsNotNone(e.unique_label_count)
                self.assertGreaterEqual(e.unique_label_count, 24)
                self.assertLessEqual(e.unique_label_count, 64)


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool, cls.manifest = _ManifestCache.get()
        cls.pool_multiset = sorted((e.format, e.positions) for e in cls.pool)

    def _blocks(self):
        return list(self.manifest["arms"].items())

    def test_every_block_covers_same_multiset_and_total(self):
        for key, blk in self._blocks():
            got = sorted((e["format"], e["positions"]) for e in blk["entries"])
            self.assertEqual(got, self.pool_multiset, key)
            self.assertEqual(sum(e["positions"] for e in blk["entries"]),
                             self.manifest["total_positions"], key)

    def test_control_spans_within_half_point(self):
        for key, blk in self._blocks():
            if not key.startswith("control"):
                continue
            total = self.manifest["total_positions"]
            st = span_shares(blk["entries"], total, 0.0, 0.85)
            de = span_shares(blk["entries"], total, 0.85, 1.0)
            self.assertLessEqual(abs(st["general"] - 0.95), TOL, f"{key} stable")
            self.assertLessEqual(abs(st["chat"] - 0.05), TOL, f"{key} stable")
            self.assertLessEqual(abs(de["general"] - 0.775), TOL, f"{key} decay")
            self.assertLessEqual(abs(de["chat"] - 0.225), TOL, f"{key} decay")

    def test_challenger_spans_within_half_point(self):
        for key, blk in self._blocks():
            if not key.startswith("challenger"):
                continue
            total = self.manifest["total_positions"]
            p1 = span_shares(blk["entries"], total, 0.0, 0.425)
            p2 = span_shares(blk["entries"], total, 0.425, 0.85)
            de = span_shares(blk["entries"], total, 0.85, 1.0)
            self.assertLessEqual(abs(p1["general"] - 0.975), TOL, f"{key} phase1")
            self.assertLessEqual(abs(p1["chat"] - 0.025), TOL, f"{key} phase1")
            self.assertLessEqual(abs(p2["general"] - 0.925), TOL, f"{key} phase2")
            self.assertLessEqual(abs(p2["chat"] - 0.075), TOL, f"{key} phase2")
            self.assertLessEqual(abs(de["general"] - 0.775), TOL, f"{key} decay")
            self.assertLessEqual(abs(de["chat"] - 0.225), TOL, f"{key} decay")

    def test_whole_run_arms_equal_to_endpoint(self):
        finals = {}
        for key, blk in self._blocks():
            arm = key.split(":")[0]
            finals[arm] = blk["final_running"]
        for f in ("general", "chat"):
            self.assertAlmostEqual(finals["control"][f], finals["challenger"][f],
                                   delta=1e-12)
            self.assertLessEqual(abs(finals["control"][f]
                                     - self.manifest["endpoint"][f]), TOL)

    def test_cumulative_at_boundary_within_stable_end(self):
        for key, blk in self._blocks():
            total = self.manifest["total_positions"]
            got = span_shares(blk["entries"], total, 0.0, 0.85)
            self.assertLessEqual(abs(got["general"] - 0.8075 / 0.85),
                                 TOL / 0.85, f"{key} boundary general")
            self.assertLessEqual(abs(got["chat"] - 0.0425 / 0.85),
                                 TOL / 0.85, f"{key} boundary chat")

    def test_same_seed_byte_identical(self):
        pool = self.pool
        again = g2b.build_manifest(pool, (1996, 1997), 1000, 1000)
        self.assertEqual(g2b.manifest_bytes(self.manifest),
                         g2b.manifest_bytes(again))
        self.assertEqual(g2b.manifest_sha256(self.manifest),
                         g2b.manifest_sha256(again))

    def test_different_seed_changes_order_not_multiset(self):
        # Arm keys embed the seed ("{arm}:seed{seed}"), so pair blocks by
        # arm and seed position rather than comparing raw keys.
        _, other = _ManifestCache.get((2996, 2997))
        self.assertEqual(len(other["arms"]), len(self.manifest["arms"]))
        changed = 0
        for arm in ("control", "challenger"):
            for s1, s2 in ((1996, 2996), (1997, 2997)):
                b1 = self.manifest["arms"][f"{arm}:seed{s1}"]
                b2 = other["arms"][f"{arm}:seed{s2}"]
                # multiset invariant per arm, independent of seed
                self.assertEqual(
                    sorted((e["format"], e["positions"]) for e in b2["entries"]),
                    self.pool_multiset, f"{arm}:seed{s2}")
                o1 = [e["example_idx"] for e in b1["entries"]]
                o2 = [e["example_idx"] for e in b2["entries"]]
                if o1 != o2:
                    changed += 1
        self.assertGreaterEqual(
            changed, 1,
            "different init seeds should change at least one arm ordering")

    def test_verify_manifest_round_trip(self):
        self.assertEqual(g2b.verify_manifest(self.manifest), [])


class MilestoneMechanicsTests(unittest.TestCase):
    """Hand-crafted pool with overlapping explicit chat labels.

    Total 1,000,000 positions: one general example (923,750) plus two chat
    examples (40,000 / 36,250) whose label sets overlap on {c, d}:
    distinct total is 6 (a,b,c,d,e,f), not 8.
    """

    def _pool(self):
        return [
            g2b.Example(idx=0, format="general", positions=923750),
            g2b.Example(idx=1, format="chat", positions=40000,
                        labels=frozenset("abcd")),
            g2b.Example(idx=2, format="chat", positions=36250,
                        labels=frozenset("cdef")),
        ]

    def test_global_dedup_upper_bound(self):
        self.assertEqual(g2b.distinct_label_upper_bound(self._pool()), 6)

    def test_milestone_reached_with_dedup(self):
        mf = g2b.build_manifest(self._pool(), (1996, 1997), milestone=5, stride=1000)
        for key, blk in mf["arms"].items():
            ms = blk["milestone"]
            self.assertTrue(ms["reached"], key)
            self.assertEqual(ms["distinct_at_save"], 6, key)
            self.assertEqual(ms["overshoot"], 1, key)
            self.assertIsNotNone(ms["save_boundary"], key)
            self.assertEqual(ms["save_boundary"] % 1000, 0, key)
            self.assertGreaterEqual(ms["save_boundary"],
                                    ms["cumulative_positions_at_crossing"], key)
            self.assertLessEqual(ms["cumulative_positions_at_crossing"], 1_000_000, key)
            # exposures count new labels: 4 (abcd) + 2 (ef) = 6 up to the save
            self.assertEqual(ms["total_chat_exposures_at_save"], 6, key)

    def test_milestone_not_reached(self):
        # bound 6 < 7: build_manifest refuses an unreachable milestone by name
        with self.assertRaises(ValueError) as ctx:
            g2b.build_manifest(self._pool(), (1996, 1997), milestone=7, stride=1000)
        self.assertIn("milestone 7", str(ctx.exception))

        # direct milestone_state: distinct tops out at 6, so 7 is never reached
        entries = [
            g2b.ScheduleEntry(seq=1, example_idx=0, format="general",
                              positions=923750, arm="control", seed=1996,
                              running_general=0.92375, running_chat=0.0),
            g2b.ScheduleEntry(seq=2, example_idx=1, format="chat",
                              positions=40000, arm="control", seed=1996,
                              running_general=0.96375, running_chat=0.04,
                              accepted_labels=4, distinct_labels_running=4),
            g2b.ScheduleEntry(seq=3, example_idx=2, format="chat",
                              positions=36250, arm="control", seed=1996,
                              running_general=0.96375, running_chat=0.07625,
                              accepted_labels=2, distinct_labels_running=6),
        ]
        ms = g2b.milestone_state(entries, 7, 1000)
        self.assertFalse(ms["reached"])
        self.assertIsNone(ms["save_boundary"])

        # sanity: a chats-first order crosses 5 at cum 76,250, saved on the
        # next stride boundary 77,000 (distinct 6, overshoot 1)
        entries_cf = [
            g2b.ScheduleEntry(seq=1, example_idx=1, format="chat",
                              positions=40000, arm="control", seed=1996,
                              running_general=0.0, running_chat=0.04,
                              accepted_labels=4, distinct_labels_running=4),
            g2b.ScheduleEntry(seq=2, example_idx=2, format="chat",
                              positions=36250, arm="control", seed=1996,
                              running_general=0.0, running_chat=0.07625,
                              accepted_labels=2, distinct_labels_running=6),
            g2b.ScheduleEntry(seq=3, example_idx=0, format="general",
                              positions=923750, arm="control", seed=1996,
                              running_general=0.92375, running_chat=0.07625),
        ]
        ms5 = g2b.milestone_state(entries_cf, 5, 1000)
        self.assertTrue(ms5["reached"])
        self.assertEqual(ms5["distinct_at_save"], 6)
        self.assertEqual(ms5["overshoot"], 1)
        self.assertEqual(ms5["cumulative_positions_at_crossing"], 76250)
        self.assertEqual(ms5["save_boundary"], 77000)
        self.assertEqual(ms5["total_chat_exposures_at_save"], 6)


class InfeasiblePoolTests(unittest.TestCase):
    def _off_mix_pool(self):
        # chat ~15% instead of 7.625% -> endpoint mix off by ~7.4 pp
        return [
            g2b.Example(idx=0, format="general", positions=850000),
            g2b.Example(idx=1, format="chat", positions=150000,
                        unique_label_count=10),
        ]

    def _label_short_pool(self):
        # endpoint mix exact, but only 10 distinct labels available
        return [
            g2b.Example(idx=0, format="general", positions=923750),
            g2b.Example(idx=1, format="chat", positions=76250,
                        unique_label_count=10),
        ]

    def test_off_endpoint_mix_raises_named(self):
        with self.assertRaises(ValueError) as ctx:
            g2b.build_manifest(self._off_mix_pool(), (1996, 1997),
                               milestone=10, stride=1000)
        self.assertIn("endpoint mix", str(ctx.exception))

    def test_milestone_shortfall_raises_named(self):
        with self.assertRaises(ValueError) as ctx:
            g2b.build_manifest(self._label_short_pool(), (1996, 1997),
                               milestone=100, stride=1000)
        msg = str(ctx.exception)
        self.assertIn("milestone 100", msg)
        self.assertIn("10", msg)

    def test_feasibility_report_shape(self):
        feas = g2b.check_feasibility(self._label_short_pool(), 100, 1000)
        self.assertTrue(feas["endpoint_within_tolerance"])
        self.assertFalse(feas["milestone_reachable"])
        self.assertFalse(feas["feasible"])


class DryRunReceiptTests(unittest.TestCase):
    def test_cli_dry_run_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "receipt.json"
            rc = g2b.main(["--dry-run", "--out", str(out)])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text())
            receipt = data["receipt"]
            manifest = data["manifest"]
            self.assertTrue(receipt["nothing_launched"])
            self.assertEqual(receipt["label"], "UNCLEAN")
            self.assertEqual(receipt["kind"], "ANALYTIC/HOST")
            self.assertEqual(receipt["date"], "2026-11-06")
            self.assertEqual(receipt["milestone_default"], g2b.DEFAULT_MILESTONE)
            self.assertLessEqual(receipt["milestone_used"],
                                 receipt["feasibility"]["distinct_label_upper_bound"])
            self.assertTrue(receipt["feasibility"]["feasible"])
            self.assertEqual(receipt["manifest_sha256"],
                             g2b.manifest_sha256(manifest))
            self.assertEqual(g2b.verify_manifest(manifest), [])
            for key, blk in manifest["arms"].items():
                self.assertTrue(blk["milestone"]["reached"], key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
