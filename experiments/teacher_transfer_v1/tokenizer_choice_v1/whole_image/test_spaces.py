import copy
import unittest
from pathlib import Path
from inventory import BASE
from rdram import elf_sections
from spaces import check, sd_windows, validate_cart_windows
from projections import DIAG, make

class SpaceTest(unittest.TestCase):
    def test_read_windows(self):
        sections = [dict(id='rows', size=64)]
        windows = [dict(asset='rows', offset=0, length=16, count=4, stride=16)]
        validate_cart_windows(sections, windows)
        for key, value in [('asset', 'missing'), ('count', 5), ('length', 0)]:
            w = copy.deepcopy(windows); w[0][key] = value
            with self.assertRaises(ValueError): validate_cart_windows(sections, w)
    def test_sd_extents(self):
        d = dict(rows_per_table=[15]*8, per_sector=15, stride=34, sector_bytes=512,
                 sectors_needed=8, sector_extents=[[10000,8]], last_lba=10007)
        self.assertEqual(len(sd_windows(d,4096,8192,20000)),8)
        for key,value in [('sector_extents',[[10000,4],[10002,4]]),('sectors_needed',7),('last_lba',10008)]:
            x=copy.deepcopy(d); x[key]=value
            with self.assertRaises(ValueError): sd_windows(x,4096,8192,20000)
        with self.assertRaises(ValueError): sd_windows(d,4096,8192,10006)
    def test_elf_rejects_bad(self):
        with self.assertRaises(ValueError): elf_sections(b'not elf')
    @unittest.skipUnless((BASE/'build-phys/g5l2/manifest.json').exists(), 'private fixture unavailable')
    def test_actual(self):
        j=check(BASE/'build-phys/g5l2',BASE/'resab-B1')
        self.assertEqual(j['rdram']['sampled_highwater_bytes'],7579584)
        self.assertEqual(j['rdram']['physical_capacity_bytes'],8388608)
        self.assertEqual(j['rdram']['hard_limit_bytes'],8357228)
        self.assertEqual(j['rdram']['sampled_hard_margin_bytes'],8357228-7579584)
        self.assertEqual(j['sd']['bank_bytes'],429504512)
        self.assertEqual(len(j['sd']['table_windows']),8)
        self.assertEqual(j['sd']['sample_tokens'],128)
        self.assertEqual(sum(j['rdram']['partition_summary_bytes'].values()),8388608)
    @unittest.skipUnless((DIAG/'qwen-mix-24576/tokenizer.json').exists(), 'diagnostic BPE unavailable')
    def test_projections(self):
        j=make()
        self.assertEqual(len(j['variants']),4)
        for x in j['variants']:
            self.assertEqual(sum(s['bytes'] for s in x['sections']),x['visitor_asset_bytes'])
            self.assertGreater(x['minimum_cart_bytes'],67108864)

if __name__ == '__main__': unittest.main()
