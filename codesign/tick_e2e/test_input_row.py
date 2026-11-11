import unittest
from .codec import dumps, loads
from .g3_recipe import compile_g3_reference
from .input_row import chunks, expand_cache_miss, expand_cache_hit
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
        self.assertEqual(('token.input_pi_chunk0',), e['token.input_reset_check0'].prerequisites)
        self.assertEqual(('token.input_reset_check0',), e['token.input_pi_chunk1'].prerequisites)
        self.assertEqual(('token.input_reset_check1',), e['token.input_pi'].prerequisites)
        self.assertEqual(('token.sd_usb',), e['token.input_reset_snapshot'].prerequisites)
        self.assertEqual(('token.input_reset_snapshot',), e['token.input_cache_prepare'].prerequisites)
        for key in ('token.input_cache_prepare', 'token.input_cache_invalidate'):
            self.assertEqual(320, e[key].size.value)
            self.assertEqual('byte', e[key].size.unit)
        self.assertIn('input.row@0', e['token.input_decode'].reads)
        self.assertIn('token.input_chain_restore', e['load00.shared'].prerequisites)
        self.assertEqual(graph, loads(dumps(graph)))
        self.assertEqual(graph, compile_token_graph(Spec.from_dict(supported()), input_row=(0x1000fff0, 0)))
        with self.assertRaises(ValueError):
            expand_cache_miss(graph, rom_base=0x1000fff0, token=0)

    def test_polled_idle_miss_with_deferred_sd(self):
        graph = compile_token_graph(Spec.from_dict(supported()), input_row=(0x1000fff0, 0),
                                    input_handoff='polled_idle', sd_job=True)
        e = {x.id: x for x in graph.events}
        self.assertEqual(('token.sd_compute_lbas',), e['token.input_polled_idle_check'].prerequisites)
        self.assertEqual(('token.input_polled_idle_check',), e['token.sd_job_begin'].prerequisites)
        self.assertIn('token.input_decode', e['load00.shared'].prerequisites)
        self.assertNotIn('token.input_chain_quiesce', e)
        self.assertNotIn('token.input_chain_restore', e)
        self.assertFalse(graph.complete)
        self.assertEqual(graph, loads(dumps(graph)))
        with self.assertRaises(ValueError):
            compile_token_graph(Spec.from_dict(supported()), input_handoff='polled_idle')
        with self.assertRaises(ValueError):
            expand_cache_miss(compile_g3_reference(), rom_base=0x10000000, token=0, handoff='polled_pending')

    def test_priority_hit_finishes_callback_before_load_and_sd_job(self):
        graph = compile_token_graph(Spec.from_dict(supported()), input_cache_hit=True,
                                    input_priority=True, sd_job=True)
        e = {x.id: x for x in graph.events}
        self.assertEqual(('token.input_decode',), e['token.input_priority_release'].prerequisites)
        self.assertIn('token.input_priority_release', e['load00.shared'].prerequisites)
        self.assertIn('token.input_priority_release', e['token.sd_job_begin'].prerequisites)
        self.assertEqual(graph, loads(dumps(graph)))
        with self.assertRaises(ValueError):
            compile_token_graph(Spec.from_dict(supported()), input_priority=True)
        with self.assertRaises(TypeError):
            expand_cache_hit(compile_g3_reference(), input_priority=1)

    def test_primary_cache_hit_does_not_drain_sd_or_use_pi(self):
        graph = expand_cache_hit(compile_g3_reference())
        e = {x.id: x for x in graph.events}
        self.assertEqual(('token.input_cached_row',), e['token.input_cache_prepare'].prerequisites)
        for key in ('token.input_cache_prepare', 'token.input_pi', 'token.input_cache_invalidate'):
            self.assertEqual('fence', e[key].operation)
            self.assertFalse(e[key].resources)
        self.assertIn('input.row@0', e['token.input_decode'].reads)
        self.assertIn('token.sd_usb', e['token.engram_cpu'].prerequisites)
        self.assertEqual(graph, loads(dumps(graph)))
        self.assertEqual(graph, compile_token_graph(Spec.from_dict(supported()), input_cache_hit=True))
        with self.assertRaises(ValueError):
            compile_token_graph(Spec.from_dict(supported()), input_cache_hit=True, input_row=(0x10000000, 0))
        with self.assertRaises(ValueError):
            expand_cache_hit(graph)

if __name__ == '__main__':
    unittest.main()
