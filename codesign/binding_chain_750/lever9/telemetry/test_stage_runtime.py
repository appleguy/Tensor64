import unittest
from pathlib import Path
import stage_runtime

R = Path('/Volumes/NVM/Tensor64-Private/working/b-7bk-19-2-recovered-fixtures-20261113')
class Runtime(unittest.TestCase):
    def test_both_sources_and_modes(self):
        for arm in ('off', 'on'):
            p = R / ('build-' + arm) / 'g5l2/source/benchmarks/n64/e2e_decoder_v1/main.c'
            raw = p.read_text()
            for mode in ('null', 'stamp'):
                out = stage_runtime.transform_main(raw, arm == 'on', mode)
                self.assertIn('l9_dump_experimental();', out)
                self.assertIn('x5t_in_isr != 0', out)
                self.assertIn('W7_RING_OBSERVE(e,k) l9_retire', out)
                self.assertIn('L9IDENT,id=', out)
                self.assertIn('case W7_RING_QKV_RETIRED', out) if arm == 'on' else self.assertNotIn('case W7_RING_QKV_RETIRED', out)
                self.assertIn('L9_STAMP' if mode == 'stamp' else 'L9_NULL', out)
                with self.assertRaises(ValueError): stage_runtime.transform_main(out, arm == 'on', mode)
    def test_missing_anchor(self):
        with self.assertRaises(ValueError): stage_runtime.transform_main('', False, 'null')
