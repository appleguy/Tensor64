import copy
import unittest
from inventory import BASE, LIMIT
from projections import DIAG
from whole_fit import make_report, sample_ram, validate_candidate

class WholeFitTest(unittest.TestCase):
    def test_physical_capacity_does_not_make_reserved_bytes_available(self):
        # A coherent sampled partition below 8 MiB whose counterfactual is
        # exactly one byte over the approved usable ceiling must fail placement.
        high = 8357228 + 1 + 50000 - (32768 + 256 + 8192)
        baseline = dict(
            rdram=dict(partition=[dict(name='runtime', size_bytes=4096),
                                  dict(name='HEAP', size_bytes=8388608-4096)],
                       sampled_heap_used_bytes=high-4096, sampled_highwater_bytes=high),
            cart=dict(sections=[dict(id='z3_head.bin', size=50000)]))
        report = sample_ram(baseline, 16384)
        self.assertLess(high, 8388608)
        self.assertEqual(report['sampled_counterfactual_bytes'], 8357229)
        self.assertEqual(report['hard_margin'], -1)
        self.assertEqual(report['layouts']['8357228']['status'], 'INFEASIBLE')

    def test_fail_closed(self):
        base = dict(size_bytes=16, sections=[dict(id='a',offset=0,size=8,alignment=8,cart_address='0x10000000'),
                     dict(id='b',offset=8,size=8,alignment=8,cart_address='0x10000008')])
        validate_candidate(base,['a','b'])
        for change in ('omitted','overlap','alignment','address','overflow'):
            x=copy.deepcopy(base)
            if change=='omitted': x['sections'].pop()
            elif change=='overlap': x['sections'][1]['offset']=0
            elif change=='alignment': x['sections'][1]['alignment']=16
            elif change=='address': x['sections'][1]['cart_address']='0x10000009'
            else: x['size_bytes']=LIMIT+1; x['sections'][1]['size']=LIMIT-7
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_candidate(x,['a','b'])
    @unittest.skipUnless((BASE/'build-phys/g5l2/manifest.json').exists() and (DIAG/'qwen-mix-24576/tokenizer.json').exists(), 'private fixture missing')
    def test_real_control_and_candidates(self):
        report=make_report()
        self.assertEqual(len(report['variants']),4)
        for v in report['variants']:
            self.assertEqual(v['cart']['status'],'OVERFLOW')
            self.assertEqual(v['rdram']['sampled_counterfactual_bytes'],{24576:6596544,32768:6662080}[v['vocab']])
            self.assertEqual(v['sd']['bank_bytes'],429504512)
            with self.assertRaises(ValueError): validate_candidate(v['cart'],v['cart']['required_sections'])
            validate_candidate(v['cart'],v['cart']['required_sections'],False)

if __name__ == '__main__': unittest.main()
