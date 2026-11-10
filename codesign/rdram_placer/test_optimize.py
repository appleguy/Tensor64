import copy
import unittest
from optimize import solve

class OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.spec = {'phases':['decode','head'], 'capacities':{'rdram':128,'cart_rom':1024}, 'objects':[
            {'id':'pinned','size_bytes':64,'alignment_bytes':64,'live_phases':['decode','head'],'bytes_per_token':0,'requests_per_token':0,'access_evidence':'STATIC','pinned':True,'fixed_tier':'rdram','fixed_offset':0},
            {'id':'hot','size_bytes':64,'alignment_bytes':64,'live_phases':['decode'],'bytes_per_token':1000,'requests_per_token':2,'access_evidence':'ESTIMATED'},
            {'id':'cold','size_bytes':64,'alignment_bytes':64,'live_phases':['decode'],'bytes_per_token':100,'requests_per_token':1,'access_evidence':'ESTIMATED'},
            {'id':'overlay','size_bytes':64,'alignment_bytes':64,'live_phases':['head'],'bytes_per_token':1000,'requests_per_token':1,'access_evidence':'ESTIMATED'}]}
    def test_placement_and_alias(self):
        r=solve(self.spec); d={o['id']:o for o in r['placements']}
        self.assertEqual(d['pinned']['offset_bytes'], 0)
        self.assertEqual(d['hot']['tier'], 'rdram')
        self.assertEqual(d['cold']['tier'], 'cart_rom')
        self.assertEqual(d['overlay']['offset_bytes'], d['hot']['offset_bytes'])
        self.assertAlmostEqual(r['pi_ticks_per_token'], 57.967 + 2.407765*100)
        self.assertEqual(r, solve(self.spec))
    def test_fixed_overlap_rejected(self):
        self.spec['objects'][1].update(fixed_tier='rdram', fixed_offset=0)
        with self.assertRaises(ValueError): solve(self.spec)
    def test_cart_persistent(self):
        spec=copy.deepcopy(self.spec)
        for o in spec['objects'][1:]: o['fixed_tier']='cart_rom'
        r=solve(spec); cart=[o for o in r['placements'] if o['tier']=='cart_rom']
        self.assertEqual(len({o['offset_bytes'] for o in cart}),3)
    def test_bad_assumptions_rejected(self):
        self.spec['objects'][1]['access_evidence']='unknown'
        with self.assertRaises(ValueError): solve(self.spec)

if __name__ == '__main__': unittest.main()
