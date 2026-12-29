"""Small controls for disjoint caller and scheduling coverage."""
import unittest
from unittest.mock import patch

from codesign.tick_e2e.coverage import traffic_partition
from decision_coverage import phase_rows


class ObservedTraffic(unittest.TestCase):
    def setUp(self):
        import json
        from planner_build import DEFAULT
        from plan_observation import OBSERVED_ROM, validate
        from test_plan_observation import sample
        self.doc = json.loads((DEFAULT.parent / "description_v8.json").read_text())
        self.result = validate(sample(), rom_zhash=OBSERVED_ROM)
        common = dict(status="complete", serial="test", readback_verified=True,
                      sram_before="fixture", sram_after="fixture")
        self.capture = dict(common, result=self.result, action="capture", rom_zhash=OBSERVED_ROM,
                            terminal=self.result["terminal"])
        self.idle = dict(common, result=dict(idle=True), action="restore",
                         terminal="SAVE_DMA_COMPLETE,DONE")

    def test_rolling_issue_cannot_be_relabeled(self):
        from decision_coverage import observed
        from plan_observation import LOOKAHEAD_ROM
        self.capture["rom_zhash"] = LOOKAHEAD_ROM
        with self.assertRaises(ValueError):
            observed(self.doc, self.capture, self.idle)
        self.result["rom_zhash"] = LOOKAHEAD_ROM
        with self.assertRaisesRegex(ValueError, "rolling PI"):
            observed(self.doc, self.capture, self.idle)

    def test_observed_fills_and_imem(self):
        from decision_coverage import observed
        report = observed(self.doc, self.capture, self.idle)
        self.assertFalse(report["addresses_observed"])
        self.assertEqual(report["whole"]["sd"]["chooser"]["split_schedule"],
                         dict(calls=1588, bytes=56029696))
        self.assertNotIn("split_schedule", report["decode"]["sd"]["chooser"])
        for p in report["phases"][1:]:
            self.assertGreater(p["imem_bytes"], 0)
            self.assertIsNone(p["sp_dma_bytes"])

    def test_observed_requires_matched_idle_and_joins(self):
        from decision_coverage import observed
        for update in (dict(sram_after="changed"), dict(serial="other"), dict(readback_verified=False)):
            with self.subTest(update=update), self.assertRaises(ValueError):
                observed(self.doc, self.capture, dict(self.idle, **update))
        self.result["phases"][1]["issued"]["dense"]["joined"] -= 1
        with self.assertRaisesRegex(ValueError, "split actions"):
            observed(self.doc, self.capture, self.idle)


class Traffic(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id='q', issuer='common', chooser='fixed', rail='pi', calls=1, bytes=512),
                     dict(id='k', issuer='common', chooser='dynamic', rail='pi', calls=1, bytes=1024)]
        self.total = {'pi': dict(calls=2, bytes=1536)}

    def test_issuer_does_not_imply_decision(self):
        report = traffic_partition(self.rows, self.total)['pi']
        self.assertEqual(report['issuer']['common'], self.total['pi'])
        self.assertEqual(report['chooser']['dynamic']['bytes'], 1024)

    def test_repeated_coverage_fails_even_for_equal_totals(self):
        self.rows[1]['id'] = 'q'
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            traffic_partition(self.rows, self.total)

    def test_no_rounding_or_missing_rail(self):
        for change in (dict(calls=0), dict(bytes=511), dict(rail='sd'), dict(bytes=512.0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                traffic_partition([dict(self.rows[0], **change), self.rows[1]], self.total)

    def test_bootstrap_charged_twice_on_distinct_rails(self):
        phase = dict(i=0, operators=dict(rest=dict(chunks=1, sectors=2)),
                     singleton=dict(calls=1, bytes=1024))
        rows = phase_rows({'sector_bytes': 512}, phase, [])
        self.assertEqual([(r['rail'], r['bytes'], r['chooser']) for r in rows],
                         [('sd', 1024, 'native_reader'), ('pi', 1024, 'native_reader')])

    @patch('decision_coverage.phase_totals', return_value=({'by_role': {'head': {
        'calls': 1, 'bytes': 512}}}, [], {}))
    def test_unknown_joint_issue_is_not_assumed_to_be_head(self, _):
        phase = dict(i=2, resident=dict(fills=0, hits=1, fill_bytes=0, hit_bytes=512),
                     joint=dict(pi=2, join=2, use=2, release=2, sd=0))
        with self.assertRaisesRegex(ValueError, 'head path'):
            phase_rows({'attention': [{}]}, phase, [])


if __name__ == '__main__':
    unittest.main()

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
