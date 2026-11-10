import unittest

from .g3_recipe import compile_g3_reference


class AttentionTest(unittest.TestCase):
    def test_pipeline_order_and_key_lifetimes(self):
        graph = compile_g3_reference()
        events = {e.id: e for e in graph.events}
        p = 'p00.attention.'
        self.assertIn(p + 'key0.unpack', events[p + 'key2.submit'].prerequisites)
        self.assertIn(p + 'key2.syncpoint', events[p + 'softmax0'].prerequisites)
        self.assertIn(p + 'weights0.writeback', events[p + 'value0.submit'].prerequisites)
        self.assertIn(p + 'value7.execute', events[p + 'value.wait'].prerequisites)
        self.assertIn(p + 'value0.unpack_second', events[p + 'value0.reduce'].prerequisites)
        self.assertEqual(8, sum(l.region.startswith(p + 'key') for l in graph.leases))


if __name__ == '__main__':
    unittest.main()
