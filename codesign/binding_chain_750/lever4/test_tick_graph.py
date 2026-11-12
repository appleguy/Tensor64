"""Exact G3 Tick dependency and independent buffer ownership checks."""
import unittest
from codesign.tick_e2e.g3_recipe import compile_g3_reference


class LookaheadTickGraph(unittest.TestCase):
    def test_default_depth_is_identical(self):
        self.assertEqual(compile_g3_reference(), compile_g3_reference(attention_depth=2))

    def test_head_lookahead_ownership(self):
        for depth in (2, 3, 4, 8):
            graph = compile_g3_reference(attention_depth=depth)
            events={e.id:e for e in graph.events}
            at='p00.attention.'
            first_wait=events[at+'key0.wait']
            self.assertIn(at+f'key{depth-1}.syncpoint', first_wait.prerequisites)
            for h in range(depth):
                self.assertLess(next(i for i,e in enumerate(graph.events) if e.id==at+f'key{h}.submit'),
                                next(i for i,e in enumerate(graph.events) if e.id==at+'key0.wait'))
            for h in range(8):
                key=events[at+f'key{h}.invalidate']
                self.assertEqual(key.size.value, 1024)
                self.assertEqual(key.reads, (at+f'key{h}.raw@0',))
                soft=events[at+f'softmax{h}']
                self.assertIn(at+f'key{h}.unpack',soft.prerequisites) if h+depth>=8 else self.assertIn(at+f'key{h+depth}.syncpoint',events[at+f'softmax{h}'].prerequisites)
                value=events[at+f'value{h}.half0']
                self.assertIn(at+f'weights{h}@0',value.reads)
            leases=[l.region for l in graph.leases if l.region.startswith(at)]
            self.assertEqual(len([x for x in leases if x.endswith('.raw')]),8)
            self.assertEqual(len([x for x in leases if '.weights' in x]),8)
            self.assertEqual(len([x for x in leases if '.value' in x]),16)

    def test_reject_unsupported_depth(self):
        for bad in (0, 1, 5, 9, True, 2.0):
            with self.assertRaises(ValueError):compile_g3_reference(attention_depth=bad)


if __name__=='__main__': unittest.main()
