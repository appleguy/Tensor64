import copy, json, unittest
from pathlib import Path
from build import validate, STRICT, ROM_CAP

class FailClosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.r=json.loads((Path(__file__).parent/'receipt.json').read_text())
    def test_complete_synthetic_and_unqualified(self):
        c=validate(self.r); self.assertTrue(c['synthetic_layout_pass']); self.assertFalse(c['deployment_fit'])
    def test_missing_live_or_phase(self):
        r=copy.deepcopy(self.r); r['events']['8'][0]['live'].remove('expert_bank'); self.assertFalse(validate(r)['synthetic_layout_pass'])
        r=copy.deepcopy(self.r); r['events']['0'].pop(); self.assertFalse(validate(r)['synthetic_layout_pass'])
        r=copy.deepcopy(self.r); del r['sections']['.mem_heap']; self.assertFalse(validate(r)['synthetic_layout_pass'])
    def test_alias_and_missing_ring(self):
        r=copy.deepcopy(self.r); r['sections']['.mem_heap']['address']=r['sections']['.mem_stack']['address']; self.assertFalse(validate(r)['synthetic_layout_pass'])
        r=copy.deepcopy(self.r); r['rings'].pop(); self.assertFalse(validate(r)['synthetic_layout_pass'])
        r=copy.deepcopy(self.r); r['rings'][0]['bytes_per_row']=0; self.assertFalse(validate(r)['synthetic_layout_pass'])
    def test_caps_and_usb(self):
        r=copy.deepcopy(self.r); r['sections']['.mem_other_state']['address']=0x80000000+STRICT; self.assertFalse(validate(r)['synthetic_layout_pass'])
        r=copy.deepcopy(self.r); r['sections']['.cart_weights_post_usb']['address']=0x10000000+ROM_CAP; self.assertFalse(validate(r)['synthetic_layout_pass'])
        r=copy.deepcopy(self.r); r['sections']['.cart_weights_post_usb']['address']=r['rom']['usb_start']; self.assertFalse(validate(r)['synthetic_layout_pass'])
        r=copy.deepcopy(self.r); r['sd']['modeled_image_with_prefix_bytes']=536870913; self.assertFalse(validate(r)['synthetic_layout_pass'])
if __name__=='__main__': unittest.main()
