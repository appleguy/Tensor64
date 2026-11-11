import unittest
from .codec import dumps, loads
from .g3_recipe import compile_g3_reference
from .input_row import chunks, expand_cache_miss
from .compiler import compile_token_graph
from .spec import Spec
from .test_compiler import supported


class InputRowTest(unittest.TestCase):
    def test_boundary_and_geometry(self):
        self.assertEqual((16, 256), chunks(0x1000fff0, 0))
        self.assertEqual((272,), chunks(0x1000fff0, 1))
        for base, token in ((0x10000001, 0), (0x10000000, -1), (0x10000000, 16384),
                            (0x13700000, 0), (True, 0)):
            with self.assertRaises(ValueError):
                chunks(base, token)

    def test_two_chunk_handoff_and_row_lease(self):
        graph = expand_cache_miss(compile_g3_reference(), rom_base=0x1000fff0, token=0)
        e = {x.id: x for x in graph.events}
        self.assertEqual(('token.input_chain_quiesce',), e['token.sd_usb'].prerequisites)
        self.assertEqual(16, e['token.input_pi_chunk0'].size.value)
        self.assertEqual(256, e['token.input_pi_chunk1'].size.value)
        self.assertEqual(('token.input_pi_chunk0',), e['token.input_pi_chunk1'].prerequisites)
        self.assertIn('input.row@0', e['token.input_decode'].reads)
        self.assertIn('token.input_chain_restore', e['load00.shared'].prerequisites)
        self.assertEqual(graph, loads(dumps(graph)))
        self.assertEqual(graph, compile_token_graph(Spec.from_dict(supported()), input_row=(0x1000fff0, 0)))
        with self.assertRaises(ValueError):
            expand_cache_miss(graph, rom_base=0x1000fff0, token=0)


if __name__ == '__main__':
    unittest.main()
