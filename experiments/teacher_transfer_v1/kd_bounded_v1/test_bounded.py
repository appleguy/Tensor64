import unittest
import numpy as np
from bounded import Trie, traverse, reduce_top32


class TestBounded(unittest.TestCase):
    def test_two_hop_and_budget(self):
        s = Trie([b'a', b'ab', b'b'])
        pieces = [b'a', b'b', None]
        def head(path):
            return [0.5, 0.5, 0.] if not path else [0., 1., 0.]
        one = traverse(s, pieces, head, 1)
        self.assertAlmostEqual(one['unresolved'], .5)
        self.assertAlmostEqual(one['lower'][2], .5)
        two = traverse(s, pieces, head, 2, numpy_check=True)
        self.assertEqual(two['queried'], [(), (0,)])
        self.assertAlmostEqual(two['lower'][1], .5)
        self.assertAlmostEqual(two['lower'][2], .5)
        self.assertEqual(two['unresolved'], 0.)
        reduce_top32(two, check=True)

    def test_healing_and_controls(self):
        s = Trie([b'a', b'b'])
        pieces = [b'xa', b'xb', b'y', None]
        out = traverse(s, pieces, lambda _: [.2, .2, .4, .2], 1, b'x')
        self.assertAlmostEqual(out['lower'][0], .5)
        self.assertAlmostEqual(out['lower'][1], .5)
        self.assertAlmostEqual(out['special_mass'][0], .2)
        self.assertAlmostEqual(out['rejected'], .4)

    def test_incomplete_healing_is_conservatively_bounded(self):
        s = Trie([b'a', b'b'])
        pieces = [b'x', b'xa', b'y', None]
        out = traverse(s, pieces, lambda _: [.25, .25, .25, .25], 1, b'x')
        self.assertAlmostEqual(out['lower'][0], .5)
        self.assertAlmostEqual(out['unresolved'], .5)
        self.assertAlmostEqual(out['upper'][0], 1.)

    def test_reject_partial_or_invalid_head(self):
        with self.assertRaises(ValueError):
            traverse(Trie([b'a']), [b'a', None], lambda _: [.1, .1], 1)


if __name__ == '__main__':
    unittest.main()

class TestPlanner(unittest.TestCase):
    def test_bos_split_and_heal(self):
        from planner import plan_window
        class Enc:
            ids = [0]
        class Teacher:
            def encode(self, text, add_special_tokens=False):
                class E: pass
                e = E(); e.ids = [0] if text == 'ab' else [1]
                return e
        # BOS, a, b, BOS, c; ab is one native teacher token.
        out = plan_window([0, 1, 2, 0], [1, 2, 0, 3],
                          [None, b'a', b'b', b'c'], Teacher(), [b'ab', b'c'], 7)
        self.assertEqual(out[0][:2], ((7,), b''))
        self.assertEqual(out[1][:2], ((7,), b'a'))
        self.assertIsNone(out[2])
        self.assertEqual(out[3][:2], ((7,), b''))

class TestReference(unittest.TestCase):
    def test_numpy_reference_on_multiple_heads(self):
        from reference import numpy_reference
        s = Trie([b'a', b'ab', b'abc', b'b', b'c', b'x'])
        p = [b'a', b'ab', b'b', b'c', b'x', None]
        def head(path):
            return ([.1,.15,.2,.25,.2,.1] if len(path)%2 else
                    [.3,.1,.1,.1,.2,.2])
        for heal in [b'',b'a',b'ab',b'z']:
            for budget in (1,2,4,8):
                a=traverse(s,p,head,budget,heal)
                b=numpy_reference(s,p,head,budget,heal)
                self.assertEqual(a['queried'],b['queried'])
                self.assertEqual(a['lower'].keys(),b['lower'].keys())
                for i in a['lower']: self.assertAlmostEqual(a['lower'][i],b['lower'][i])
                for name in ('unresolved','excluded','rejected'):
                    self.assertAlmostEqual(a[name],b[name])

    def test_special_mass_is_globally_conditioned(self):
        s=Trie([b'a',b'ab',b'b'])
        p=[b'a',b'b',None]
        def h(path):
            return [.5,.5,0.] if not path else [0.,.1,.9]
        out=traverse(s,p,h,2)
        self.assertAlmostEqual(out['lower'][1], .05/.55)
        self.assertAlmostEqual(out['lower'][2], .5/.55)
        self.assertAlmostEqual(out['excluded'], .45)
