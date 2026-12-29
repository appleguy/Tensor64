"""Small controls for disjoint caller and scheduling coverage."""
import unittest
from unittest.mock import patch

from codesign.tick_e2e.coverage import traffic_partition
from decision_coverage import phase_rows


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
