import unittest
from .codec import dumps, loads
from .g3_recipe import compile_g3_reference
from .input_row import expand_cache_miss
from .sd_job import expand_sd_job
from .compiler import compile_token_graph
from .spec import Spec
from .test_compiler import supported


class SDJobTest(unittest.TestCase):
    def test_successful_job_and_input_handoff(self):
        base = expand_cache_miss(compile_g3_reference(), rom_base=0x1000fff0, token=0)
        graph = expand_sd_job(base)
        e = {x.id: x for x in graph.events}
        self.assertEqual(('token.input_chain_quiesce',), e['token.sd_read0'].prerequisites)
        for i in range(8):
            read = e[f'token.sd_read{i}']
            self.assertEqual(512, read.size.value)
            self.assertEqual((f'sd.row{i}@0',), read.writes)
            self.assertIn(f'sd.row{i}@0', e['token.engram_cpu'].reads)
            self.assertIn(f'sd.row{i}@0', e['token.engram_apply'].reads)
            self.assertIn(f'sd.row{i}@0', e['token.sd_cache_invalidate'].reads)
            self.assertIn((f'sd.row{i}', read.id, 'token.engram_apply'),
                          [(l.region, l.acquire, l.release) for l in graph.leases])
            self.assertEqual(('pi', 'sd_usb'), read.resources)
            if i:
                self.assertEqual((f'token.sd_read{i-1}',), read.prerequisites)
        self.assertEqual(('token.sd_read7',), e['token.sd_cache_invalidate'].prerequisites)
        self.assertEqual(('token.sd_cache_invalidate',), e['token.sd_usb'].prerequisites)
        self.assertFalse(graph.complete)
        self.assertEqual(graph, loads(dumps(graph)))
        self.assertEqual(graph, compile_token_graph(Spec.from_dict(supported()), input_row=(0x1000fff0, 0), sd_job=True))
        with self.assertRaises(TypeError):
            compile_token_graph(Spec.from_dict(supported()), sd_job=1)
        with self.assertRaises(ValueError):
            expand_sd_job(graph)
