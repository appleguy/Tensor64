import json
import math
from pathlib import Path
import re
import unittest
from codesign.numerics_v1 import float_alternatives as fa

CENSUS = Path(__file__).with_name('FLOAT32_CENSUS.md')
EXPECTED = ('router_gate', 'rms_norm', 'attention_softmax', 'q6_epilogue',
            'input_row_dequant', 'engram', 'sampler', 'rope_residual_swiglu_head')


def labels(x):
    if isinstance(x, dict):
        if 'label' in x:
            yield x['label']
        for v in x.values():
            yield from labels(v)
    elif isinstance(x, list):
        for v in x:
            yield from labels(v)


class FloatAlternativesTest(unittest.TestCase):
    def test_covers_every_census_class(self):
        census = CENSUS.read_text()
        n = len(re.findall(r'^\| (?!Class|---).*\|$', census.split('## CPU trainer')[0], re.M))
        ops = [r['op'] for r in fa.build()['rows']]
        self.assertEqual(n, 8)
        for e in EXPECTED:
            self.assertIn(e, ops)

    def test_labels_and_unmeasured_name_missing(self):
        t = fa.build()
        for r in t['rows']:
            for k in ('op', 'current_float_use', 'fixed_point_format', 'error_bound', 'measurement_source'):
                self.assertIn(k, r)
            for l in labels(r):
                self.assertIn(l, fa.LABELS)
            if r['error_bound']['label'] == fa.UNMEAS:
                self.assertTrue(r['error_bound']['missing_measurement'])
        self.assertNotRegex(json.dumps(t).replace('no SIM-TICK or MEASURED-PHYS numbers', ''), r'SIM-TICK|MEASURED-PHYS')

    def test_census_bounds(self):
        self.assertAlmostEqual(fa.gate_bound(), 0.00879842, places=7)
        self.assertAlmostEqual(fa.attention_bound(), 0.008309960, places=7)
        self.assertAlmostEqual(fa.sampler_bound(1/2048), 0.041259765625)

    def test_observed_within_bound(self):
        rows = {r['op']: r['error_bound'] for r in fa.build()['rows']}
        g = rows['router_gate']
        if g['label'] == fa.MEASURED:
            self.assertLessEqual(g['observed_max_gate_abs_error'], g['analytic_real_arithmetic_bound'])
        s = rows['sampler']
        if s['label'] == fa.MEASURED:
            self.assertLessEqual(s['observed_max_rank_abs_error'], s['analytic_bound'])
        q = rows['q6_epilogue']
        if q['label'] == fa.MEASURED:
            self.assertLessEqual(q['observed_isolated_max_error_head_b'], q['analytic_bound_at_max_observed_abs_dot_1386254'])

    def test_missing_private_degrades(self):
        old = fa.PRIVATE
        fa.PRIVATE = Path('/nonexistent/x')
        try:
            rows = fa.build()['rows']
        finally:
            fa.PRIVATE = old
        for r in rows:
            self.assertEqual(r['error_bound']['label'], fa.UNMEAS)

    def test_committed_json_matches(self):
        committed = json.loads(fa.OUT.read_text())
        self.assertEqual([r['op'] for r in committed['rows']], [r['op'] for r in fa.build()['rows']])


if __name__ == '__main__':
    unittest.main()
