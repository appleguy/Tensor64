"""Physical pair vetoes, lower-bound witness, and pinned profiler regression."""
import os
from pathlib import Path
import unittest

from codesign.rsp_superopt.verify import incumbent
from codesign.rsp_superopt.verify.tiles import tiles
from codesign.rsp_superopt.search.bound import lower_bound
from codesign.rsp_superopt.search.model import listing, pair_allowed, simulate, Profiler


class PairRules(unittest.TestCase):
    def pair(self,a,b,corrected=True):
        return pair_allowed(*listing([a,b]),corrected=corrected)

    def test_control_moves_never_earn_corrected_pairs(self):
        for move in ('ctc2 t0, COP2_CTRL_VCO','cfc2 t0, COP2_CTRL_VCO'):
            for a,b in ((move,'vmudh $v28, $v00, $v16.e0'),('vmudh $v28, $v00, $v16.e0',move)):
                self.assertFalse(self.pair(a,b))

    def test_vector_waw_both_directions(self):
        for load in ('mtc2 t0, $v28.e0','lqv $v28, 0, 0, t8'):
            for a,b in ((load,'vmudh $v28, $v00, $v16.e0'),('vmudh $v28, $v00, $v16.e0',load)):
                self.assertFalse(self.pair(a,b))

    def test_flags_and_same_unit_veto(self):
        self.assertFalse(self.pair('vaddc $v12, $v12, $v04','addiu t5, 32'))
        self.assertFalse(self.pair('vadd $v14, $v14, $v05','addiu t9, 32'))
        self.assertFalse(self.pair('vand $v00, $v03, $v24','vmudh $v28, $v04, $v16.e0'))

    def test_independent_address_math_pairs(self):
        self.assertTrue(self.pair('addiu t8, 256','vmadh $v28, $v00, $v16.e0'))
        self.assertTrue(self.pair('lqv $v03, 0, 0x40, t8','vmadh $v28, $v04, $v16.e0'))

    def test_lower_bound_witness(self):
        b = lower_bound(incumbent(),4)
        self.assertEqual(b['critical_path_cycles_per_group'],1+sum(e['weight'] for e in b['witness']))
        self.assertEqual(b['critical_path_cycles_per_tile'],795)
        self.assertEqual(b['VU_issue_bound'],736)

    @unittest.skipUnless(os.environ.get('T23_PROFILE'),'pinned library not supplied')
    def test_real_tile_profile_and_model_units(self):
        t = incumbent()
        tile = next(tiles(1996,1))
        metrics,_ = Profiler(Path(os.environ['T23_PROFILE'])).execute(t,t.words,tile.initial(t.name))
        self.assertEqual(metrics['cycles'],823)
        self.assertEqual(metrics['dual_issue_slots'],92)
        self.assertEqual(metrics['stall_cycles'],43)
        self.assertEqual(sum(metrics['stalls_by_cause'].values()),43)
        self.assertEqual(simulate(listing(t.assembly),corrected=False)['cycles'],823)
        self.assertEqual(simulate(listing(t.assembly))['cycles'],835)


if __name__ == '__main__':
    unittest.main()
