import unittest
from dataclasses import replace
from .codec import dumps, loads
from .g3_recipe import compile_g3_reference
from .input_row import expand_cache_miss, expand_cache_hit
from .sd_job import expand_sd_job
from .compiler import compile_token_graph
from .spec import Spec
from .test_compiler import supported


class SDJobTest(unittest.TestCase):
    def test_successful_job_and_input_handoff(self):
        base = expand_cache_miss(compile_g3_reference(), rom_base=0x1000fff0, token=0)
        graph = expand_sd_job(base)
        e = {x.id: x for x in graph.events}
        self.assertEqual(('token.input_chain_quiesce',), e['token.sd_job_begin'].prerequisites)
        self.assertEqual(('token.sd_job_begin',), e['token.sd_read_prepare0'].prerequisites)
        self.assertEqual(('token.sd_read_prepare0',), e['token.sd_read0'].prerequisites)
        self.assertEqual(('token.sd_compute_lbas',), e['token.input_chain_quiesce'].prerequisites)
        self.assertEqual(('cpu',), e['token.sd_compute_lbas'].resources)
        for i in range(8):
            read = e[f'token.sd_read{i}']
            self.assertEqual(512, read.size.value)
            self.assertEqual((f'sd.row{i}@0',), read.writes)
            self.assertIn(f'sd.row{i}@0', e['token.engram_cpu'].reads)
            self.assertIn(f'sd.row{i}@0', e['token.engram_apply'].reads)
            self.assertIn(f'sd.row{i}@0', e['token.sd_cache_invalidate'].reads)
            self.assertIn((f'sd.row{i}', read.id, 'token.engram_apply'),
                          [(l.region, l.acquire, l.release) for l in graph.leases])
            self.assertEqual(('pi', 'sd_usb', 'cpu'), read.resources)
            if i:
                self.assertEqual((f'token.sd_read_finish{i-1}',), e[f'token.sd_read_prepare{i}'].prerequisites)
            self.assertEqual((f'token.sd_read_prepare{i}',), read.prerequisites)
            self.assertEqual((read.id,), e[f'token.sd_read_finish{i}'].prerequisites)
        self.assertEqual(('token.sd_read_finish7',), e['token.sd_cache_invalidate'].prerequisites)
        self.assertEqual(('token.sd_cache_invalidate',), e['token.sd_job_end'].prerequisites)
        self.assertEqual(('token.sd_job_end',), e['token.sd_release_poll'].prerequisites)
        self.assertEqual(('token.sd_release_poll',), e['token.sd_usb'].prerequisites)
        self.assertEqual(('cpu',), e['token.sd_release_poll'].resources)
        self.assertFalse(graph.complete)
        self.assertEqual(graph, loads(dumps(graph)))
        self.assertEqual(graph, compile_token_graph(Spec.from_dict(supported()), input_row=(0x1000fff0, 0), sd_job=True))
        with self.assertRaises(TypeError):
            compile_token_graph(Spec.from_dict(supported()), sd_job=1)
        with self.assertRaises(ValueError):
            expand_sd_job(graph)

    def test_reject_unexpected_sd_resource_contract(self):
        graph = compile_g3_reference()
        altered = tuple(replace(e, resources=('cpu',)) if e.id == 'token.sd_usb' else e
                        for e in graph.events)
        with self.assertRaisesRegex(ValueError, 'PI and SD ownership'):
            expand_sd_job(replace(graph, events=altered))

    def test_reject_wrong_expansion_order(self):
        graph = expand_sd_job(compile_g3_reference())
        with self.assertRaises(ValueError):
            expand_cache_miss(graph, rom_base=0x10000000, token=0)
        with self.assertRaises(ValueError):
            expand_cache_hit(graph)

    def test_cache_hit_follows_sd_address_calculation_not_sd_drain(self):
        graph = compile_token_graph(Spec.from_dict(supported()), input_cache_hit=True, sd_job=True)
        e = {x.id: x for x in graph.events}
        self.assertIn('token.sd_compute_lbas', e['token.input_cached_row'].prerequisites)
        self.assertEqual(('token.sd_compute_lbas', 'token.input_decode'), e['token.sd_job_begin'].prerequisites)
        self.assertEqual(('token.sd_job_begin',), e['token.sd_read_prepare0'].prerequisites)
        self.assertEqual(('token.sd_read_prepare0',), e['token.sd_read0'].prerequisites)
        self.assertNotIn('token.sd_usb', e['token.input_cached_row'].prerequisites)
        self.assertIn('token.sd_usb', e['token.engram_cpu'].prerequisites)
        self.assertEqual(graph, loads(dumps(graph)))
