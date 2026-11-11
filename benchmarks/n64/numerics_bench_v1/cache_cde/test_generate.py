import json,tempfile,unittest
from pathlib import Path
import generate


class GenerateTest(unittest.TestCase):
    def test_full_line(self):
        a,_,x=generate.kernel('cde_full_line',16,'case'); b,_,y=generate.kernel('cde_full_line',16,'null')
        self.assertEqual((x,y),(7,7));self.assertEqual(len(a),len(b));self.assertEqual(a.count('cache 0x0d,0($a1)'),16)
        for off in (0,4,8,12):self.assertEqual(a.count(f'sw $t4,{off}($a1)'),16)
        self.assertEqual(a.count('cache 0x15,0($a1)'),16);self.assertEqual(b.count('cache 0x15,0($a1)'),16)
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            generate.generate(Path(d));spec=json.loads((Path(d)/'case_list.json').read_text())
        self.assertEqual(len(spec['cases']),4);self.assertTrue(all(c['data']=='cached' for c in spec['cases']))
    def test_invalid(self):
        with self.assertRaises(ValueError): generate.kernel('cde_full_line',0,'case')


if __name__=='__main__':unittest.main()
