import json
import tempfile
from pathlib import Path
import unittest
import generate


class MemoryTest(unittest.TestCase):
    def test_kernels_and_values(self):
        for family in generate.families():
            for role in ('case','null'):
                asm,trace,value=generate.memory_kernel(family,16,role)
                self.assertFalse(any('mtc1' in s or 'lui $t0' in s for s in asm))
                self.assertTrue(all(0<=x['index']<len(asm) for x in trace))
                want=7 if role=='null' or 'storeload_same_' in family else 0x1234
                self.assertEqual(value,want)
    def test_manifest(self):
        before=generate.base.families
        with tempfile.TemporaryDirectory() as d:
            generate.generate(Path(d)); spec=json.loads((Path(d)/'case_list.json').read_bytes())
        self.assertIs(generate.base.families,before)
        self.assertEqual(len(spec['cases']),28)
        self.assertTrue(all(c['data']==('uncached' if c['family'].endswith('_uncached') else 'cached') for c in spec['cases']))
    def test_invalid(self):
        with self.assertRaises(ValueError): generate.memory_kernel('dcache_unknown',1,'case')


if __name__=='__main__': unittest.main()
