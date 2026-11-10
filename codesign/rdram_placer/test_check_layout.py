import copy
import json
import unittest
from pathlib import Path
from check_layout import check

FIXTURES = Path(__file__).resolve().parents[1] / 'layout_v2_fixtures'

class LayoutTests(unittest.TestCase):
    def test_fixtures(self):
        for p in sorted(FIXTURES.glob('*.json')):
            with self.subTest(p=p.name):
                f = json.loads(p.read_text())
                result = check(f['layout'])
                self.assertEqual({e['code'] for e in result['errors']}, set(f['expected']['errors']))
                if 'rdram_high_water_bytes' in f['expected'] and 'tiers' in result:
                    self.assertEqual(result['tiers']['rdram']['peak_bytes'], f['expected']['rdram_high_water_bytes'])

    def test_alias_and_lifetime(self):
        f = json.loads((FIXTURES / 'good_l110.json').read_text())['layout']
        r = copy.deepcopy(f['regions'][0]); r['id'] = 'alias'; r['offset_bytes'] += 0xa0000000
        f['regions'].append(r)
        self.assertIn('E_LIVE_OVERLAP', {e['code'] for e in check(f)['errors']})

    def test_reference_lifetime_and_kv_faults(self):
        original = json.loads((FIXTURES / 'good_l110.json').read_text())['layout']
        def codes(layout): return {e['code'] for e in check(layout)['errors']}
        f = copy.deepcopy(original); f['transfers'][0]['source_ref'] = 'missing_source'
        self.assertIn('E_REFERENCE', codes(f))
        f = copy.deepcopy(original); f['rsp_commands'][0]['imem_region'] = 'dmem_in'
        self.assertIn('E_REFERENCE', codes(f))
        f = copy.deepcopy(original); f['transfers'][0]['live_phases'].append('idle')
        r = next(r for r in f['regions'] if r['id'] == 'rom_weights')
        r['lifetime'] = {'kind':'phases', 'phases':['decode_layer_0']}
        self.assertIn('E_LIFETIME', codes(f))
        f = copy.deepcopy(original); f['kv_cache']['committed_bytes'] += 8
        self.assertIn('E_KV_CACHE', codes(f))
        f = copy.deepcopy(original); f['stream_windows'][0]['staging_region'] = 'sd_stage'
        self.assertIn('E_REFERENCE', codes(f))
        f = copy.deepcopy(original); f['coverage'] = 'source_bound'
        self.assertIn('E_COVERAGE', codes(f))

    def test_icache_report_and_dma_alignment(self):
        original = json.loads((FIXTURES / 'good_l110.json').read_text())['layout']
        f = copy.deepcopy(original)
        f['icache'][0]['report']['functions']['alias'] = {'addr':'0x80014000', 'size':32, 'why':'root'}
        self.assertIn('E_ICACHE_REPORT', {e['code'] for e in check(f)['errors']})
        f = copy.deepcopy(original)
        next(t for t in f['tiers'] if t['id']=='rdram')['alignment_bytes'] = 2
        r = next(r for r in f['regions'] if r['id']=='pi_stage')
        r['alignment_bytes'] = 2; r['offset_bytes'] += 2
        self.assertIn('E_DMA_ALIGNMENT', {e['code'] for e in check(f)['errors']})

    def test_rsp_ownership_and_kv_alias(self):
        original = json.loads((FIXTURES / 'good_l110.json').read_text())['layout']
        def codes(layout): return {e['code'] for e in check(layout)['errors']}
        f = copy.deepcopy(original)
        f['rsp_commands'][0]['output_transfer_ids'] = ['upload_body']
        self.assertIn('E_REFERENCE', codes(f))
        f = copy.deepcopy(original)
        next(t for t in f['transfers'] if t['id'] == 'upload_body')['transfer_bytes'] = 8
        self.assertIn('E_DMA_SOURCE', codes(f))
        f = copy.deepcopy(original)
        k = f['kv_cache']; k['max_staged_steps'] = 1
        k['staged_bytes'] = k['undo_bytes'] = k['bytes_per_position']
        f['kv_regions'].extend([{'kind':'staged','region_id':'kv'}, {'kind':'undo','region_id':'kv'}])
        self.assertIn('E_KV_CACHE', codes(f))

    def test_sp_input_requires_entire_backing_payload(self):
        f = json.loads((FIXTURES / 'good_l110.json').read_text())['layout']
        transfer = next(t for t in f['transfers'] if t['id'] == 'sp_in')
        source = next(r for r in f['regions'] if r['id'] == transfer['source_region'])
        transfer['transfer_bytes'] = source['size_bytes'] + 1
        self.assertIn('E_DMA_SOURCE', {e['code'] for e in check(f)['errors']})
        transfer['transfer_bytes'] = source['size_bytes']
        self.assertNotIn('E_DMA_SOURCE', {e['code'] for e in check(f)['errors']})

    def test_cache_call_edge_pressure_is_reported_not_certified(self):
        f = json.loads((FIXTURES / 'good_l110.json').read_text())['layout']
        r = f['icache'][0]['report']
        conflict = {'a':'a','b':'b','shared_lines':1,'call_edge':True}
        r.update(hot_functions=2, hot_bytes=64, distinct_lines=1, footprint_bytes=32,
                 footprint_fraction=0.002, lines_with_conflict=1, conflicts=[conflict],
                 call_edge_conflicts=[conflict],
                 functions={'a':{'addr':'0x80010000','size':32,'why':'root'},
                            'b':{'addr':'0x80014000','size':32,'why':'callee of a'}})
        result = check(f)
        self.assertEqual(result['verdict'], 'PASS_PARTIAL')
        self.assertEqual(result['warnings'][0]['code'], 'W_ICACHE_CALL_EDGE')

    def test_overlay_binding_uniqueness_and_size(self):
        f = json.loads((FIXTURES / 'good_l110.json').read_text())['layout']
        binding = {'layout_id':'part', 'semantic_op_id':'op', 'tensor_id':'tensor',
                   'pack':{'format':'test','sha256':'0'*64}, 'byte_range':{'offset':0,'length':32768},
                   'quantization':{'representation':'int8','group_size':1},
                   'packing':{'slab_rows':1,'slab_count':1,'slab_bytes':32768,'code_bytes_per_slab':32768,'order':'row'}}
        f['layout_overlay'] = {'schema_version':1,'model_id':'m','model_revision':'v1','bindings':[binding]}
        f['regions'][0]['layout_binding_ids'] = ['part']
        self.assertEqual(check(f)['verdict'], 'PASS_PARTIAL')
        binding['byte_range']['length'] += 1
        self.assertIn('E_REFERENCE', {e['code'] for e in check(f)['errors']})
        binding['byte_range']['length'] -= 1
        f['layout_overlay']['bindings'].append(copy.deepcopy(binding))
        self.assertIn('E_REFERENCE', {e['code'] for e in check(f)['errors']})

if __name__ == '__main__': unittest.main()
