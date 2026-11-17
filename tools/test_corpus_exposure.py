import json
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import corpus_exposure as ce

M = {'tokens_per_step': 100,
     'sources': {'retro': {'unique_tokens': 200}, 'gen': {'unique_tokens': 1000}},
     'phases': [{'until_step': 10, 'mix': {'retro': 0.5, 'gen': 0.5}},
                {'mix': {'retro': 0.1, 'gen': 0.9}}]}


class T(unittest.TestCase):
    def test_piecewise(self):
        e = ce.epochs(M, 2000)  # 1000 tokens at .5/.5, 1000 at .1/.9
        self.assertAlmostEqual(e['retro'], (500 + 100) / 200)
        self.assertAlmostEqual(e['gen'], (500 + 900) / 1000)

    def test_budget_inside_first_phase(self):
        self.assertAlmostEqual(ce.epochs(M, 400)['retro'], 1.0)

    def test_default_caps_and_fail(self):
        rows, ok = ce.check(M, 2000)
        self.assertTrue(ok)
        rows, ok = ce.check(M, 20000)  # retro 100*... far over 4
        self.assertFalse(ok)
        self.assertEqual([r[0] for r in rows if r[3]], ['retro', 'gen'])
        self.assertEqual(ce.cap_of(M, 'retro'), 4.0)
        self.assertEqual(ce.cap_of(M, 'gen'), 2.0)

    def test_bad_mix(self):
        bad = dict(M, phases=[{'mix': {'retro': 0.5, 'gen': 0.4}}])
        with self.assertRaises(ValueError):
            ce.epochs(bad, 10)

    def test_cli_exit_code(self):
        d = os.path.dirname(__file__)
        m = os.path.join(d, 'corpus_exposure_manifests', 'd640.json')
        s = os.path.join(d, 'corpus_exposure.py')
        self.assertEqual(subprocess.run([sys.executable, s, m, '--budget', '5e9'],
                                        stdout=subprocess.DEVNULL).returncode, 0)
        self.assertEqual(subprocess.run([sys.executable, s, m, '--budget', '6.5536e9'],
                                        stdout=subprocess.DEVNULL).returncode, 1)  # p2 2.046 > 2


if __name__ == '__main__':
    unittest.main()
