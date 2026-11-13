import hashlib
import importlib.util
import json
import statistics
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('epilogue_cost', HERE/'epilogue_cost.py')
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
cal=json.loads((HERE/'epilogue_cost_calibration.json').read_text())

class EpilogueCostTest(unittest.TestCase):
    def test_reproduce_all_windows(self):
        for scale,case in cal['windows'].items():
            rows=case['samples']
            self.assertEqual(len(rows),21)
            for i,mode in enumerate(('float','fixed_q16','fixed_q16_to_float'),1):
                result=mod.price(int(scale),mode,scale_source='precomputed_q31')
                for values,key in (([r[i] for r in rows],'raw'),([r[i]-r[0] for r in rows],'copy_subtracted_diagnostic')):
                    self.assertEqual(result[key],{'min':min(values),'median':statistics.median(values),'max':max(values)})
    def test_reject_unmeasured(self):
        for args,kw in [((1259514,'float'),{}),((True,'float'),{}),((1259513,'float'),{'elements':256}),((1259513,'float'),{'outer_loops':1}),((1259513,'float'),{'residency':'cold'}),((1259513,'other'),{})]:
            with self.assertRaises(ValueError): mod.price(*args,scale_source='precomputed_q31',**kw)
        for mode in ('float','fixed_q16','fixed_q16_to_float'):
            with self.assertRaises(ValueError): mod.price(1259513,mode)
            with self.assertRaises(ValueError): mod.price(1259513,mode,scale_source='float')

    def test_candidate_slower_in_every_captured_pair(self):
        for case in cal['windows'].values():
            for control, floating, fixed, fixed_float in case['samples']:
                self.assertGreater(fixed, floating)
                self.assertGreater(fixed_float, floating)
                self.assertGreater(control, 0)
        result=mod.price(1259513,'fixed_q16_to_float',scale_source='precomputed_q31')
        self.assertFalse(result['float_scale_conversion_included'])
    def test_raw_digest(self):
        p=Path(cal['provenance']['capture'])/'raw.log'
        if not p.exists(): self.skipTest('private capture unavailable')
        raw=p.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),cal['provenance']['raw_sha256'])
        verifier_path=HERE.parents[1]/'benchmarks/n64/numerics_bench_v1/epilogue/verify.py'
        spec=importlib.util.spec_from_file_location('epilogue_verify',verifier_path)
        verifier=importlib.util.module_from_spec(spec); spec.loader.exec_module(verifier)
        for scale,case in verifier.verify(raw).items():
            self.assertEqual(case['raw_count_ticks'],cal['windows'][scale]['samples'])

if __name__=='__main__': unittest.main()
