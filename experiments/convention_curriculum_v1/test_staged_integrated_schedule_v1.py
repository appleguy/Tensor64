#!/usr/bin/env python3
"""Acceptance tests for staged_integrated_schedule_v1 (issue SCO-632).

Covers SCO-302 acceptance item 1 on a synthetic pool only (no real data):
  * both arms contain exactly the same example multiset and the same total
    supervised positions;
  * challenger phase shares and control 10% window shares are within
    +/-0.5 pp, measured in supervised positions;
  * same seed gives a byte-identical manifest; different seed changes the
    order but not the multiset;
  * paired seeds are recorded so arm A seed k and arm B seed k share
    initialization metadata, and recorded orderings re-derive;
  * infeasible pools raise a clear error instead of silently drifting.

Evidence class: HOST/ANALYTIC (deterministic CPU accounting; no GPU, no N64).
Run: /Volumes/NVM/AI_Coding_Projects/Tensor64/.venv/bin/python -m pytest \
    test_staged_integrated_schedule_v1.py -v
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import staged_integrated_schedule_v1 as sis

POOL_N = 4800
POOL_SEED = 20261109
TOL = sis.TOLERANCE


def make_pool():
    return sis.build_synthetic_pool(POOL_N, POOL_SEED)


def make_off_mixture_pool(persona_share=0.01):
    """10 examples per format with exact custom position totals.

    Default: 49.5% prose / 49.5% dialogue / 1% persona (total 30000).
    """
    total = 30000
    n_persona = int(round(persona_share * total))
    n_other = (total - n_persona) // 2
    rows = []
    per_fmt = {"prose": [n_other // 10] * 10,
               "dialogue": [n_other // 10] * 10,
               "persona": [n_persona // 10] * 10}
    for f in sis.FORMATS:
        rem = ({"prose": n_other, "dialogue": n_other,
                "persona": n_persona}[f]) - sum(per_fmt[f])
        for i in range(abs(rem)):
            per_fmt[f][i % 10] += 1 if rem > 0 else -1
        for i, s in enumerate(per_fmt[f]):
            rows.append({"id": f"off-{f}-{i:02d}", "format": f,
                         "supervised_positions": s})
    return rows


class _ManifestCache:
    """Build each (pool, seeds) manifest once per test process."""
    store = {}

    @classmethod
    def get(cls, seeds=(1, 2)):
        if seeds not in cls.store:
            pool = make_pool()
            cls.store[seeds] = (pool, sis.build_manifest(pool, seeds))
        return cls.store[seeds]


class ValidationTests(unittest.TestCase):
    def test_rejects_unknown_format(self):
        pool = make_pool()[:5]
        pool[0]["format"] = "poetry"
        with self.assertRaises(ValueError):
            sis.validate_examples(pool)

    def test_rejects_nonpositive_positions(self):
        pool = make_pool()[:5]
        pool[0]["supervised_positions"] = 0
        with self.assertRaises(ValueError):
            sis.validate_examples(pool)

    def test_rejects_duplicate_ids(self):
        pool = make_pool()[:5]
        pool[1]["id"] = pool[0]["id"]
        with self.assertRaises(ValueError):
            sis.validate_examples(pool)

    def test_rejects_empty_pool(self):
        with self.assertRaises(ValueError):
            sis.validate_examples([])


class SyntheticPoolTests(unittest.TestCase):
    def test_size_and_varied_lengths(self):
        pool = make_pool()
        self.assertGreaterEqual(len(pool), 3000)
        sizes = [e["supervised_positions"] for e in pool]
        self.assertEqual(min(sizes), 20)
        self.assertGreaterEqual(max(sizes), 1000, "lengths should vary widely")
        self.assertGreater(len(set(sizes)), 100)

    def test_exact_45_45_10_position_shares(self):
        pool = make_pool()
        _, per = sis.pool_totals(examples=pool)
        tot = sum(per.values())
        for f, tgt in sis.CONTROL_TARGETS.items():
            # integer-position rounding only (analytic)
            self.assertAlmostEqual(per[f] / tot, tgt, delta=1e-5)

    def test_deterministic(self):
        a = json.dumps(make_pool(), sort_keys=True)
        b = json.dumps(make_pool(), sort_keys=True)
        self.assertEqual(a, b)


class MultisetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool, cls.manifest = _ManifestCache.get((1, 2))
        cls.by_id = sis.validate_examples(cls.pool)

    def test_arms_same_multiset_and_total(self):
        ids = sorted(self.by_id)
        totals = {}
        for pair in self.manifest["seed_pairs"]:
            for arm in ("control", "challenger"):
                ordering = pair["arms"][arm]["ordering"]
                self.assertEqual(sorted(ordering), ids,
                                 f"{arm} pair {pair['pair_index']}")
                tot = sum(self.by_id[e][1] for e in ordering)
                totals[(pair["pair_index"], arm)] = tot
        self.assertEqual(len(set(totals.values())), 1,
                         "every arm must cover the same total positions")
        self.assertEqual(next(iter(totals.values())),
                         self.manifest["pool"]["total_supervised_positions"])

    def test_same_seed_byte_identical(self):
        again = sis.build_manifest(self.pool, (1, 2))
        b1 = sis.render_manifest_bytes(self.manifest)
        b2 = sis.render_manifest_bytes(again)
        self.assertEqual(b1, b2)
        self.assertEqual(
            self.manifest["manifest_sha256"],
            hashlib.sha256(b1).hexdigest())
        with tempfile.TemporaryDirectory() as td:
            p1, p2 = Path(td) / "m1.json", Path(td) / "m2.json"
            p1.write_bytes(b1 + b"")  # file bytes = canonical bytes
            p2.write_bytes(sis.render_manifest_bytes(again))
            self.assertEqual(
                hashlib.sha256(p1.read_bytes()).hexdigest(),
                hashlib.sha256(p2.read_bytes()).hexdigest())

    def test_different_seed_changes_order_not_multiset(self):
        _, other = _ManifestCache.get((7, 8))
        self.assertEqual(other["pool"]["fingerprint_sha256"],
                         self.manifest["pool"]["fingerprint_sha256"])
        self.assertEqual(other["multiset"]["sorted_ids_sha256"],
                         self.manifest["multiset"]["sorted_ids_sha256"])
        same = 0
        for p1, p2 in zip(self.manifest["seed_pairs"],
                          other["seed_pairs"]):
            for arm in ("control", "challenger"):
                if p1["arms"][arm]["ordering"] == p2["arms"][arm]["ordering"]:
                    same += 1
        self.assertLess(same, 4,
                        "different init seeds should change at least most "
                        "orderings")


class ToleranceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool, cls.manifest = _ManifestCache.get((1, 2))
        cls.by_id = sis.validate_examples(cls.pool)

    def test_control_windows_within_half_point(self):
        for pair in self.manifest["seed_pairs"]:
            blk = pair["arms"]["control"]
            shares = sis.realized_span_shares(
                self.by_id, blk["ordering"], sis.control_spans())
            for name, s in shares.items():
                for f in sis.FORMATS:
                    self.assertLessEqual(
                        abs(s[f] - 0.45 if f != "persona" else
                            abs(s[f] - 0.10)), TOL,
                        f"control {name} {f}={s[f]:.4f}")

    def test_challenger_phases_within_half_point(self):
        for pair in self.manifest["seed_pairs"]:
            blk = pair["arms"]["challenger"]
            shares = sis.realized_span_shares(
                self.by_id, blk["ordering"], sis.challenger_spans())
            for ph in sis.CHALLENGER_PHASES:
                for f in sis.FORMATS:
                    self.assertLessEqual(
                        abs(shares[ph["name"]][f] - ph["targets"][f]), TOL,
                        f"{ph['name']} {f}="
                        f"{shares[ph['name']][f]:.4f}")

    def test_cumulative_final_identical_to_control(self):
        whole = [("run", 0.0, 1.0)]
        finals = {}
        for arm in ("control", "challenger"):
            blk = self.manifest["seed_pairs"][0]["arms"][arm]
            s = sis.realized_span_shares(self.by_id, blk["ordering"], whole)
            finals[arm] = s["run"]
        for f in sis.FORMATS:
            self.assertAlmostEqual(finals["control"][f],
                                   finals["challenger"][f], delta=1e-12)
            self.assertLessEqual(abs(finals[arm][f]
                                      - sis.CONTROL_TARGETS[f]), TOL)

    def test_challenger_cumulative_at_boundaries(self):
        blk = self.manifest["seed_pairs"][0]["arms"]["challenger"]
        marks = blk["cumulative_at_phase_boundaries"]
        exp_20 = {"prose": 0.70, "dialogue": 0.25, "persona": 0.05}
        exp_80 = {"prose": 0.41 / 0.8, "dialogue": 0.32 / 0.8,
                  "persona": 0.07 / 0.8}
        for mark, exp in (("after_phase1_20pct", exp_20),
                          ("after_phase2_80pct", exp_80)):
            got = marks[mark]["cumulative_share_by_format"]
            for f in sis.FORMATS:
                self.assertLessEqual(abs(got[f] - exp[f]), TOL,
                                     f"{mark} {f}={got[f]:.4f}")


class PairedSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool, cls.manifest = _ManifestCache.get((1, 2))

    def test_paired_seeds_recorded(self):
        pairs = {p["pair_index"]: p for p in self.manifest["seed_pairs"]}
        self.assertEqual(set(pairs), {1, 2})
        for k, p in pairs.items():
            self.assertEqual(p["init_seed"], k)
            self.assertTrue(p["shared_init"])
            for arm in ("control", "challenger"):
                self.assertEqual(
                    p["arms"][arm]["schedule_seed"],
                    sis.derive_schedule_seed(arm, k))

    def test_recorded_orderings_rederive_and_verify(self):
        self.assertTrue(sis.verify_manifest(self.manifest, self.pool))


class InfeasiblePoolTests(unittest.TestCase):
    def test_too_little_persona_raises_clear_error(self):
        pool = make_off_mixture_pool(persona_share=0.01)
        for arm in ("control", "challenger"):
            with self.assertRaises(sis.InfeasiblePoolError) as ctx:
                sis.check_feasibility(pool, arm)
            msg = str(ctx.exception)
            self.assertIn("persona", msg, arm)
            if arm == "challenger":
                # the specific phase-level shortfall must be named
                self.assertIn("final phase", msg, arm)

    def test_off_mixture_pool_raises(self):
        pool = make_off_mixture_pool(persona_share=0.01)
        with self.assertRaises(sis.InfeasiblePoolError) as ctx:
            sis.check_feasibility(pool, "control")
        self.assertIn("mixture", str(ctx.exception))

    def test_schedule_arm_also_refuses_infeasible_pool(self):
        pool = make_off_mixture_pool(persona_share=0.01)
        with self.assertRaises(sis.InfeasiblePoolError):
            sis.schedule_arm(pool, "challenger", 123)


if __name__ == "__main__":
    unittest.main(verbosity=2)
