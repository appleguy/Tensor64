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

if __name__ == '__main__': unittest.main()
