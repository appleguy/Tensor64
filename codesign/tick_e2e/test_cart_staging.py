import unittest

from .cart_staging import stage
from .codec import dumps, loads
from .event_ir import Event, Graph
from .g3_recipe import compile_g3_reference


class CartStagingTest(unittest.TestCase):
    def test_explicit_cart_head_and_buffer_lifetime(self):
        original = compile_g3_reference()
        g = stage(original, name='rank_b', consumers=('token.rank_b.execute',),
                  release='token.rank_b.execute', size=1056768,
                  source='benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:g3_setup')
        events = {e.id: e for e in g.events}
        self.assertIn('cart_stage.rank_b.invalidate', events['token.rank_b.execute'].prerequisites)
        self.assertIn('cart_stage.rank_b@0', events['token.rank_b.execute'].reads)
        self.assertEqual(1056768, events['cart_stage.rank_b.transfer'].size.value)
        self.assertEqual(g, loads(dumps(g)))
        self.assertFalse(g.complete)

    def test_invalid_release_and_duplicate(self):
        e = (Event('a', 'compute', (), (), 'src'), Event('b', 'compute', (), (), 'src'))
        g = Graph(e)
        with self.assertRaisesRegex(ValueError, 'release does not follow'):
            stage(g, name='x', consumers=('a',), release='b', size=8, source='src')
        s = stage(g, name='x', consumers=('a',), release='a', size=8, source='src')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            stage(s, name='x', consumers=('a',), release='a', size=8, source='src')
        with self.assertRaises(ValueError):
            stage(g, name='x', consumers=('a',), release='a', size=0, source='src')


if __name__ == '__main__':
    unittest.main()
