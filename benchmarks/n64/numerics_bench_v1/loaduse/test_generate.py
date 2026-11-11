import json,tempfile,unittest
from pathlib import Path
import generate


class GenerateTest(unittest.TestCase):
    def test_spacing_and_control(self):
        for gap in range(5):
            name=f'loaduse_gap{gap}_cached'
            a,_,value=generate.kernel(name,16,'case'); b,_,null=generate.kernel(name,16,'null')
            self.assertEqual(len(a),len(b));self.assertEqual(value,0x1234);self.assertEqual(null,7)
            self.assertEqual(a[1],'lw $t0,0($a1)');self.assertEqual(a[2+gap],'addu $v0,$t0,$zero')
            self.assertEqual(sum(x=='lw $t0,0($a1)' for x in a),16)
    def test_manifest(self):
        old=generate.base.families
        with tempfile.TemporaryDirectory() as d:
            generate.generate(Path(d));spec=json.loads((Path(d)/'case_list.json').read_text())
        self.assertIs(generate.base.families,old);self.assertEqual(len(spec['cases']),40)
        self.assertTrue(all(c['data']==('uncached' if c['family'].endswith('_uncached') else 'cached') for c in spec['cases']))
    def test_invalid(self):
        with self.assertRaises(ValueError): generate.kernel('loaduse_gap5_cached',1,'case')


if __name__=='__main__': unittest.main()
