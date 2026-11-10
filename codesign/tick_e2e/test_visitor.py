import unittest

from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.visitor import attach_visitor


class VisitorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = compile_g3_reference()

    def test_prompt_output_and_redraw(self):
        graph = attach_visitor(self.graph, encode_prompt=True, eos=False, redraw=True)
        e = {x.id: x for x in graph.events}
        self.assertIn('visitor.prompt_encode', e['token.input_id'].prerequisites)
        self.assertIn('visitor.chain_quiesce', e['token.sample_t75'].prerequisites)
        self.assertIn('token.logits_and_argmax', e['visitor.chain_quiesce'].prerequisites)
        self.assertIn('token.bookkeeping_and_sync', e['visitor.piece_lookup'].prerequisites)
        self.assertIn('token.sample_t75', e['visitor.piece_lookup'].prerequisites)
        self.assertIn('visitor.sanitize_piece', e['visitor.draw'].prerequisites)
        self.assertIn('visitor.draw', e['visitor.done'].prerequisites)
        self.assertFalse(graph.complete)
        self.assertTrue(any('data-dependent' in item for item in graph.omissions))

    def test_eos_skips_piece_lookup(self):
        graph = attach_visitor(self.graph, encode_prompt=False, eos=True, redraw=False)
        e = {x.id: x for x in graph.events}
        self.assertNotIn('visitor.piece_lookup', e)
        self.assertEqual(e['visitor.done'].prerequisites, ('token.bookkeeping_and_sync',))
        with self.assertRaises(ValueError):
            attach_visitor(graph, encode_prompt=False, eos=True, redraw=False)
        with self.assertRaises(ValueError):
            attach_visitor(self.graph, encode_prompt=1, eos=False, redraw=False)


if __name__ == '__main__':
    unittest.main()
