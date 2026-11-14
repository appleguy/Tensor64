import unittest
import rdram_ledger as l


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.sec = l.sections('''  [ 1] .intvectors PROGBITS 80000000 001000 000004 00 AX 0 0 1
  [ 2] .text PROGBITS 80000400 001400 000010 00 AX 0 0 4
  [ 3] .bss NOBITS 80000410 001410 000010 00 WA 0 0 4''')
        self.map = '''discarded
Linker script and memory map
 .intvectors 0x80000000 0x4 libdragon.a(inthandler.o)
 .text.foo
                0x80000400 0x8 obj/main.o
 *fill*         0x80000408 0x8
 .bss.state     0x80000410 0x10 obj/main.o
'''

    def test_partition_and_wrapped_map(self):
        parts = l.contributions(self.map, self.sec)
        total = l.END-65536-64-0x80000420
        rows = l.ledger(self.sec, parts, 42, total)
        self.assertEqual(sum(r['size_bytes'] for r in rows), 8388608)
        self.assertFalse(any(r['name'] == 'UNACCOUNTED' for r in rows))
        self.assertEqual(next(r for r in rows if r['name'] == '.text.foo')['size_bytes'], 8)
        self.assertEqual(next(r for r in rows if r['name'] == 'HEAP')['sampled_free_bytes'], total-42)

    def test_visitor_residency_decisions(self):
        names = ('.rodata.demo_merges', '.rodata.demo_byte_ids',
                 '.rodata.demo_token_offsets', '.rodata.demo_token_pool')
        rows = [dict(name=name, section='.rodata') for name in names]
        l.annotate_visitor(rows)
        self.assertTrue(all(r['criterion'] == 'MOVE:cart-sdram' and
                            r['criterion_reason'] and r['touches_per_token'] for r in rows))
        with self.assertRaises(ValueError): l.annotate_visitor([dict(name='unclassified')])
        with self.assertRaises(ValueError): l.annotate_visitor([dict(name='UNACCOUNTED')])

    def test_framebuffer_descriptors_and_comparison(self):
        result = l.framebuffer_comparison()
        self.assertEqual(result['baseline']['size_bytes'], 122880)
        self.assertEqual(result['candidate']['size_bytes'], 38400)
        self.assertEqual(result['freed_bytes'], 84480)
        for row in (result['baseline'], result['candidate']):
            self.assertEqual(row['criterion'], '1')
            self.assertEqual(row['alignment_bytes'], 64)
            self.assertIsNone(row['address'])
        with self.assertRaises(ValueError): l.framebuffer_descriptor(161, 120, 'invalid')

    def test_status_display_comparison(self):
        r = l.status_display_comparison()
        self.assertEqual(r['arms']['legacy_256x240']['total_bytes'], 122880)
        self.assertEqual(r['arms']['current_320x64']['plane']['size_bytes'], 40960)
        self.assertEqual(r['arms']['current_320x64']['total_bytes'], 40960 + 10240)
        self.assertEqual(r['arms']['small_160x32']['total_bytes'], 10240)
        self.assertEqual(r['freed_vs_legacy_bytes'], 112640)
        self.assertEqual(r['freed_vs_current_bytes'], 40960)

    def test_missing_and_overlap_fail_closed(self):
        parts = l.contributions(self.map, self.sec)
        total = l.END-65536-64-0x80000420
        rows = l.ledger(self.sec, parts[:-1], 42, total)
        self.assertEqual(sum(r['size_bytes'] for r in rows if r['name'] == 'UNACCOUNTED'), 16)
        with self.assertRaises(ValueError): l.ledger(self.sec, parts+[parts[0]], 42, total)
        with self.assertRaises(ValueError): l.ledger(self.sec, parts, 42, total+1)

if __name__ == '__main__': unittest.main()
