import json,tempfile,unittest
from pathlib import Path
import generate


class GenerateTest(unittest.TestCase):
    def test_sequences(self):
        for family in generate.families():
            case,_,a=generate.kernel(family,16,'case'); null,_,b=generate.kernel(family,16,'null')
            self.assertEqual(len(case),len(null));self.assertEqual((a,b),(7,7))
            self.assertEqual(sum(x.startswith('cache ') for x in case),16)
            self.assertFalse(any(x.startswith('cache ') for x in null))
            self.assertEqual(case.count('sw $t4,0($a1)'),16 if family.endswith('_dirty') else 0)
    def test_manifest(self):
        old=generate.base.families
        with tempfile.TemporaryDirectory() as d:
            generate.generate(Path(d));spec=json.loads((Path(d)/'case_list.json').read_text())
        self.assertIs(generate.base.families,old);self.assertEqual(len(spec['cases']),32)
        self.assertTrue(all(c['data']=='cached' for c in spec['cases']))
    def test_invalid(self):
        with self.assertRaises(ValueError):generate.kernel('cacheop_cde_dirty',1,'case')


if __name__=='__main__':unittest.main()
