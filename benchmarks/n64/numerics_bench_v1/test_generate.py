import unittest
import gen_probe


class GenerateTest(unittest.TestCase):
    def test_cases_and_controls(self):
        spec = gen_probe.build_spec()
        self.assertEqual(len(spec['cases']), 64)
        for case in spec['cases']:
            target = spec['kernels'][case['case']]
            control = spec['kernels'][case['null']]
            op = case['family'].split('_')[1] + ('.d' if case['family'].endswith('_d') else '.s')
            self.assertEqual(sum(op in x for x in target['assembly']), case['n'] * 4)
            self.assertFalse(any(op in x for x in control['assembly']))
            self.assertEqual(len(target['assembly']), len(control['assembly']))
            for reg in (0, 2, 4, 6):
                self.assertTrue(any(f'$f{reg}' in line and line.startswith(('mfc1', 'dmfc1')) for line in target['assembly']))
            self.assertEqual(target['expected'], 0x3ff00000 if case['family'].endswith('_d') else 0x3f800000)
            self.assertEqual(control['expected'], target['expected'])

    def test_order_and_pair_direction(self):
        for rep in range(gen_probe.REPS):
            self.assertEqual(sorted(gen_probe.order(rep, 32)), list(range(32)))
            for ci in range(32):
                self.assertEqual(set(gen_probe.roles(rep, ci)), {'case', 'null'})


if __name__ == '__main__':
    unittest.main()
