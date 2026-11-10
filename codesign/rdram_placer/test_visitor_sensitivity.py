import unittest
from visitor_sensitivity import sweep

class SensitivityTests(unittest.TestCase):
    def test_sensitivity_and_elf_identity(self):
        ledger = {'elf_sha256':'abc', 'heap_arena_descriptors':[
            {'name':'z3_head.bin','address':None,'size_bytes':256},
            {'name':'g3_router.bin','address':None,'size_bytes':128}]}
        nm = '80000100 00000080 b state\n80000180 00000080 b model\n'
        out = sweep(ledger, 'abc', nm)
        cases = [{r['id']:r['tier'] for r in c['result']['placements']} for c in out['cases']]
        self.assertEqual(cases[0]['head'], 'rdram')
        self.assertEqual(cases[1]['router'], 'rdram')
        self.assertEqual(cases[1]['head'], 'cart_rom')
        self.assertEqual(cases[2]['head'], 'rdram')
        with self.assertRaises(ValueError): sweep(ledger, 'other', nm)

if __name__ == '__main__': unittest.main()
