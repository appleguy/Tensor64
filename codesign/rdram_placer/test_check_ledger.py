import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'benchmarks/n64/g3_champ16k_runtime_v1'))
import rdram_ledger
from check_ledger import check_ledger

class LedgerTests(unittest.TestCase):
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
