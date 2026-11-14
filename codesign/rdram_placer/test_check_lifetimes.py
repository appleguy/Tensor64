import copy
import json
import unittest
from pathlib import Path

import check_lifetimes as cl

HERE = Path(__file__).resolve().parent
LEDGER = json.loads((HERE / 'visitor_layout_v2' / 'solved_ledger_v2.json').read_text())

SPEC = {
    'phases': ['boot', 'prefill', 'decode', 'debug'],
    'tiers': {'hardware': 8388608, 'policy': 7597480},
    'regions': [
        {'id': 'pi_ring', 'bytes': 1000000, 'class': 'dma', 'live': ['prefill', 'decode'], 'in_heap': True},
        {'id': 'framebuffer', 'bytes': 122880, 'class': 'graphics', 'live': 'all', 'in_heap': True},
        {'id': 'tokenizer_stage', 'bytes': 65536, 'class': 'tokenizer', 'live': ['boot'], 'in_heap': True},
        {'id': 'rsp_stage', 'bytes': 4096, 'class': 'rsp_cpu', 'live': ['decode'], 'in_heap': True},
        {'id': 'usb_log', 'bytes': 8192, 'class': 'debug', 'live': ['debug'], 'in_heap': True},
    ],
}


class LifetimeTests(unittest.TestCase):
    def spec(self):
        return copy.deepcopy(SPEC)

    def test_peak_tracks_phases(self):
        res = cl.lifetime_budget(LEDGER, self.spec())
        self.assertEqual(res['verdict'], 'PASS')
        base = res['static_bytes'] + res['unattributed_heap_bytes'] + 122880
        self.assertEqual(res['per_phase_bytes']['boot'], base + 65536)
        self.assertEqual(res['per_phase_bytes']['decode'], base + 1000000 + 4096)
        self.assertEqual(res['peak_phase'], 'decode')

    def test_all_arenas_live_matches_sampled_highwater(self):
        spec = self.spec()
        for r in spec['regions']:
            r['live'] = 'all'
        res = cl.lifetime_budget(LEDGER, spec)
        self.assertEqual(res['peak_bytes'], LEDGER['sampled_rdram_highwater_bytes'])

    def test_forced_overrun_rejected(self):
        spec = self.spec()
        spec['regions'].append({'id': 'forced', 'bytes': 2 << 20, 'class': 'debug', 'live': 'all', 'in_heap': False})
        res = cl.lifetime_budget(LEDGER, spec)
        self.assertEqual(res['verdict'], 'FAIL')
        self.assertTrue(any('exceeds' in e for e in res['errors']))
        self.assertFalse(res['tiers']['hardware']['fits'])

    def test_unenforced_tier_reports_but_does_not_fail(self):
        spec = self.spec()
        spec['tiers']['policy'] = {'limit': 1000, 'enforce': False}
        res = cl.lifetime_budget(LEDGER, spec)
        self.assertEqual(res['verdict'], 'PASS')
        self.assertFalse(res['tiers']['policy']['fits'])
        spec['tiers']['policy']['enforce'] = True
        self.assertEqual(cl.lifetime_budget(LEDGER, spec)['verdict'], 'FAIL')

    def test_unnamed_class_needs_stated_location(self):
        spec = self.spec()
        spec['regions'] = [r for r in spec['regions'] if r['class'] != 'graphics']
        spec['unnamed_classes'] = {'graphics': 'short'}
        self.assertEqual(cl.lifetime_budget(LEDGER, spec)['verdict'], 'FAIL')
        spec['unnamed_classes'] = {'graphics': 'display surfaces inside unattributed heap'}
        self.assertEqual(cl.lifetime_budget(LEDGER, spec)['verdict'], 'PASS')

    def test_missing_class_and_bad_phase_rejected(self):
        spec = self.spec()
        spec['regions'] = [r for r in spec['regions'] if r['class'] != 'tokenizer']
        self.assertEqual(cl.lifetime_budget(LEDGER, spec)['verdict'], 'FAIL')
        spec = self.spec()
        spec['regions'][0]['live'] = ['nonexistent']
        self.assertEqual(cl.lifetime_budget(LEDGER, spec)['verdict'], 'FAIL')

    def test_arenas_larger_than_heap_rejected(self):
        spec = self.spec()
        spec['regions'][0]['bytes'] = LEDGER['sampled_heap_used_bytes'] + 1
        self.assertEqual(cl.lifetime_budget(LEDGER, spec)['verdict'], 'FAIL')


class CartTests(unittest.TestCase):
    ASSETS = [{'name': 'x5_resident.bin', 'bytes': 5000}, {'name': 'visitor_tok.bin', 'bytes': 10000}]

    def test_placement_is_deterministic_aligned_and_checks(self):
        a = cl.place_cart(self.ASSETS)
        self.assertEqual(a, cl.place_cart(self.ASSETS))
        self.assertEqual([x['offset'] for x in a], [0, 8192])
        self.assertEqual(cl.check_cart(a), [])

    def test_overflow_overlap_and_missing_tokenizer_rejected(self):
        with self.assertRaises(ValueError):
            cl.place_cart(self.ASSETS, cart_bytes=9000)
        bad = [{'name': 'a', 'offset': 0, 'bytes': 8192}, {'name': 'visitor_tok.bin', 'offset': 4096, 'bytes': 10}]
        self.assertTrue(any('overlaps' in e for e in cl.check_cart(bad)))
        self.assertTrue(any('missing cart asset' in e for e in cl.check_cart([bad[0]])))
        with self.assertRaises(ValueError):
            cl.place_cart(self.ASSETS + self.ASSETS[:1])

    def test_manifest_layout_conversion(self):
        m = {'asset_layout': {'a.bin': {'bytes': 100, 'rom_offset': 64}, 'b.bin': {'bytes': 10, 'rom_offset': 192}}}
        lay = cl.layout_from_manifest(m)
        self.assertEqual(cl.check_cart(lay, align=16, required=('a.bin',)), [])
        m['asset_layout']['b.bin']['rom_offset'] = 100
        self.assertTrue(cl.check_cart(cl.layout_from_manifest(m), align=16))


if __name__ == '__main__':
    unittest.main()
