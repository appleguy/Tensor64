import copy
import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'benchmarks/n64/g3_champ16k_runtime_v1'))
import rdram_ledger
from check_ledger import check_ledger

V2 = Path(__file__).resolve().parent / 'visitor_layout_v2' / 'solved_ledger_v2.json'

class LedgerTests(unittest.TestCase):
    def v2(self):
        return json.loads(V2.read_text())

    def test_visitor_v2_passes_and_rejects_unjustified_rows(self):
        doc = self.v2()
        self.assertEqual(check_ledger(doc)['verdict'], 'PASS_LEDGER_V2_LIMITED')
        for field, value in (('criterion', None), ('criterion', 'bogus'),
                             ('criterion_reason', 'short'), ('touches_per_token', 'unknown')):
            bad = self.v2()
            bad['rows'][0][field] = value
            res = check_ledger(bad)
            self.assertEqual(res['verdict'], 'FAIL', field)
            self.assertTrue(any(bad['rows'][0]['name'] in e for e in res['errors']), field)

    def test_visitor_v2_requires_cart_tokenizer_asset(self):
        bad = self.v2()
        bad['tokenizer_cart_asset'] = None
        self.assertEqual(check_ledger(bad)['verdict'], 'FAIL')
        bad = self.v2()
        bad['tokenizer_location'] = 'rdram'
        self.assertEqual(check_ledger(bad)['verdict'], 'FAIL')

    def test_partition(self):
        alloc = [('.text', 0x80000000, 16)]
        part = [dict(name='.text', section='.text', start=0x80000000, end=0x80000010, source='test', map_line=1)]
        total = rdram_ledger.END - 65536 - 64 - 0x80000010
        rows = rdram_ledger.ledger(alloc, part, 42, total)
        doc = dict(rows=rows, total_bytes=8388608, sampled_heap_used_bytes=42, sampled_heap_free_bytes=total-42, unaccounted_bytes=0)
        self.assertEqual(check_ledger(doc)['verdict'], 'PASS_PARTITION_ONLY')
        sample = copy.deepcopy(doc); sample['sampled_rdram_highwater_bytes'] = 0
        self.assertEqual(check_ledger(sample)['verdict'], 'FAIL')
        sample = copy.deepcopy(doc); heap = next(r for r in sample['rows'] if r['name'] == 'HEAP')
        heap['sampled_used_bytes'] = sample['sampled_heap_used_bytes'] = -1
        heap['sampled_free_bytes'] = sample['sampled_heap_free_bytes'] = total + 1
        self.assertEqual(check_ledger(sample)['verdict'], 'FAIL')
        doc['rows'][0]['end'] += 1
        self.assertEqual(check_ledger(doc)['verdict'], 'FAIL')

if __name__ == '__main__': unittest.main()
