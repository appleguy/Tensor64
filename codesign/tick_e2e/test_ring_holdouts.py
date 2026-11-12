"""Independent scratch tests for topology controls and held-out separation."""
import unittest
from pathlib import Path
from .predict_ring_holdouts import VARIANTS, topology
from . import g3_recipe

class RingHeldoutTest(unittest.TestCase):
    def test_variant_metadata(self):
        self.assertEqual(VARIANTS[0],('split_shared3_expert2',3,2,False))
        self.assertEqual(VARIANTS[1],('two_full_slots_no_region_release',2,2,True))
    def test_invalid_profile_rejected_without_state_change(self):
        bad=('not_a_real_config',11,2,False)
        with self.assertRaises(ValueError):
            topology(bad)
        self.assertEqual(g3_recipe.RING_SLOTS,3)
    def test_no_physical_target_used_as_price(self):
        txt=(Path(__file__).with_name('predict_ring_holdouts.py')).read_text()
        for forbidden in ('894.050','1109.288','813.798','777.092','928.643'):
            self.assertNotIn(forbidden,txt)

if __name__=='__main__':
    unittest.main()
