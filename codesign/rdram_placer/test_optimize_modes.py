import copy
import unittest
import test_optimize
from optimize_modes import optimize_modes
from optimize import InfeasiblePlacement

class ModeTests(unittest.TestCase):
    def document(self):
        one = test_optimize.OptimizerTests().stage_spec()
        one['capacities']['rdram'] = 128
        two = copy.deepcopy(one)
        two['objects'][0]['size_bytes'] = 128
        two['stages'][0]['slot_count'] = 2
        two['stage_holds'][1]['slot'] = 1
        return {'modes':[{'id':'one', 'spec':one}, {'id':'two', 'spec':two}], 'baseline_mode':'one'}

    def test_two_slots_can_hide_pi(self):
        result = optimize_modes(self.document())
        self.assertEqual(result['selected_mode'], 'two')
        self.assertEqual(result['selected_peak_rdram_delta_bytes'], 64)
        self.assertLess(result['modes'][1]['result']['critical_path_ticks'], result['modes'][0]['result']['critical_path_ticks'])
        self.assertEqual(result, optimize_modes(self.document()))

    def test_infeasible_mode_not_selected(self):
        d = self.document()
        for mode in d['modes']: mode['spec']['capacities']['rdram'] = 64
        result = optimize_modes(d)
        self.assertEqual(result['selected_mode'], 'one')
        self.assertEqual(result['modes'][1]['status'], 'INFEASIBLE')
        for mode in d['modes']: mode['spec']['capacities']['rdram'] = 32
        with self.assertRaises(InfeasiblePlacement): optimize_modes(d)

    def test_mismatched_work_is_rejected(self):
        for mutation in ('bytes','compute','dependency','object'):
            d = self.document(); spec = d['modes'][1]['spec']
            if mutation == 'bytes': spec['events'][0]['bytes'] = 32
            if mutation == 'compute': spec['events'][1]['duration_ticks'] = 0
            if mutation == 'dependency': spec['events'][1]['after'] = []
            if mutation == 'object': spec['objects'][1]['size_bytes'] += 64
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): optimize_modes(d)

if __name__ == '__main__': unittest.main()
