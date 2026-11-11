import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'benchmarks/n64/g3_champ16k_runtime_v1'))
import rdram_ledger
from visitor_baseline import baseline

class VisitorBaselineTests(unittest.TestCase):
    def setUp(self):
        alloc = [('.text', 0x80000000, 16)]
        part = [dict(name='.text', section='.text', start=0x80000000, end=0x80000010, source='test', map_line=1)]
        total = rdram_ledger.END - 65536 - 64 - 0x80000010
        rows = rdram_ledger.ledger(alloc, part, 42, total)
        self.ledger = dict(elf_sha256='abc', rows=rows, total_bytes=8388608, sampled_heap_used_bytes=42,
                           sampled_heap_free_bytes=total-42, unaccounted_bytes=0,
                           sampled_rdram_highwater_bytes=16+42+64+65536)
        self.inputs = dict(elf='abc',rom='rom1')
        self.capture = dict(passed=True, rom_sha256='rom1', wall_ticks=1000, ticks_per_sec=1000,
                            tokens=2, rdram_highwater=16+42+64+65536)
    def test_known_regions_and_measured_wall(self):
        out = baseline(self.ledger, 'abc', self.inputs, self.capture)
        self.assertEqual(out['status'], 'PARTIAL_STATIC_ADDRESSES_MATCH')
        self.assertEqual(out['physical_demo_inclusive_ms_per_token'], 500)
        self.assertIsNone(out['predicted_ms_per_token'])
        self.assertEqual(out['known_fixed_placements'][-1]['offset_bytes'], 0x7f0000)
        self.assertNotIn('HEAP', [p['id'] for p in out['known_fixed_placements']])
    def test_framebuffer_hypothesis_is_not_a_captured_address(self):
        self.ledger['heap_arena_descriptors'] = [dict(name='framebuffer pixel plane',
            size_bytes=32, alignment_bytes=64, address=None, criterion='1')]
        out = baseline(self.ledger, 'abc', self.inputs, self.capture)
        placed = out['hypothetical_framebuffer_placement']
        self.assertEqual(placed['tier'], 'rdram')
        self.assertEqual(placed['size_bytes'], 32)
        self.assertEqual(placed['offset_bytes'] % 64, 0)
        self.assertIn('Hypothetical only', out['framebuffer_placement_note'])
        self.assertIsNone(self.ledger['heap_arena_descriptors'][0]['address'])
        self.ledger['heap_arena_descriptors'][0]['size_bytes'] = 43
        with self.assertRaises(ValueError): baseline(self.ledger, 'abc', self.inputs, self.capture)

    def test_mismatched_inputs_rejected(self):
        with self.assertRaises(ValueError): baseline(self.ledger, 'other', self.inputs, self.capture)
        cap = copy.deepcopy(self.capture); cap['rdram_highwater'] += 1
        with self.assertRaises(ValueError): baseline(self.ledger, 'abc', self.inputs, cap)
        cap = copy.deepcopy(self.capture); cap['rom_sha256'] = 'other'
        with self.assertRaises(ValueError): baseline(self.ledger, 'abc', self.inputs, cap)

if __name__ == '__main__': unittest.main()
