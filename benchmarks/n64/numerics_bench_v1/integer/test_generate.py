import tempfile
from pathlib import Path
import unittest
import generate


class IntegerTest(unittest.TestCase):
    def test_seed_and_controls(self):
        for family in generate.families():
            for role in ('case','null'):
                asm,trace,expected=generate.integer_kernel(family,8,role)
                self.assertEqual(asm[0],'addu $t0,$a2,$zero')
                self.assertIn('addiu $t1,$zero,3',asm[:6])
                self.assertFalse(any('mtc1' in x or 'lui $t0' in x for x in asm))
                self.assertTrue(all(0<=x['index']<len(asm) for x in trace))
                if family.startswith(('mult_','dmult_')):
                    self.assertEqual(expected,7 if role=='null' else (21 if '_lo_' in family else 0))
                if family.startswith(('div_','ddiv_')):
                    self.assertEqual(expected,7 if role=='null' else (2 if '_lo_' in family else 1))
    def test_manifest_isolated(self):
        before=generate.base.families
        with tempfile.TemporaryDirectory() as d:
            generate.generate(Path(d))
            self.assertTrue((Path(d)/'case_list.json').exists())
        self.assertIs(generate.base.families,before)
    def test_reject_wrong_family(self):
        with self.assertRaises(ValueError): generate.integer_kernel('fpu_add_chain',1,'case')


if __name__=='__main__': unittest.main()
