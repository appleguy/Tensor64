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

class Heartbeat(unittest.TestCase):
    def test_hooks_default_off_and_modes(self):
        for arm in ('off', 'on'):
            raw = (R / ('build-' + arm) / 'g5l2/source/benchmarks/n64/e2e_decoder_v1/main.c').read_text()
            self.assertNotIn('L9HB,', stage_runtime.transform_main(raw, arm == 'on', 'stamp'))
            outputs = []
            for mode in ('null', 'stamp'):
                out = stage_runtime.transform_main(raw, arm == 'on', mode, heartbeat=True)
                self.assertEqual(out.count('l9_hb_sample(1);'), 1)
                self.assertIn('l9_hb_sample(0);\n    wait_ms(5000); sample_heap();\n    l9_hb_sample(0);', out)
                self.assertIn('l9_hb_case_end(r == CASE_OK);', out)
                self.assertIn('chain.pending || chain.in_flight || !chain.stopped', out)
                self.assertIn('cases * 255u', out)
                self.assertIn('4u + cases * 257u', out)
                self.assertIn('bad=%u\\n"', out)
                self.assertNotIn('memset(&l9_hb', out)
                self.assertLess(out.index('l9_hb_dump();'), out.index('w7_log("T64BENCH,X5V6_DONE'))
                outputs.append(out.replace('mode=null', 'mode=MODE').replace('mode=stamp', 'mode=MODE').replace('l9_hb_stamp = 0u', 'l9_hb_stamp = MODE').replace('l9_hb_stamp = 1u', 'l9_hb_stamp = MODE').replace('L9_NULL', 'L9_SELECT').replace('L9_STAMP', 'L9_SELECT'))
            self.assertEqual(outputs[0], outputs[1])
            with self.assertRaises(ValueError):
                stage_runtime.transform_main(raw.replace('    wait_ms(5000); sample_heap();', ''), arm == 'on', 'stamp', heartbeat=True)
