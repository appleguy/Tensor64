"""SCO-301 real-logp scorer CPU format + exact full-mass toy rows."""
import math,struct,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from experiments.teacher_transfer_v1 import sco301_real_full_logp_projection_v1 as a

class TrueLogProbabilityProjection(unittest.TestCase):
    def test_t64lp001_header_exact_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"sample.logp"
            with patch.object(a,"N",6):
                p.write_bytes(b"T64LP001"+struct.pack("<IQ",6,2)+np.zeros(12,dtype="<f4").tobytes())
                self.assertEqual(a.checked_header(p),(6,2))
                p.write_bytes(p.read_bytes()+b"x")
                with self.assertRaisesRegex(ValueError,"size/counter"):
                    a.checked_header(p)
    def test_all_source_mass_separates_ordinary_eos_special_orphan(self):
        probs=np.asarray([.1,.2,.3,.1,.1,.2],dtype=np.float64)
        logp=np.log(probs).astype(np.float32)
        mapping=np.asarray([0,2,2,4,4,0],dtype=np.int32)
        special=np.asarray([False,False,False,True,False,False],dtype=np.bool_)
        orphan=np.asarray([False,False,False,False,True,False],dtype=np.bool_)
        with patch.object(a,"N",6),patch.object(a,"STUDENT",4),patch.object(a,"TOPS",(1,2)):
            metrics,target=a.measure_row(logp,mapping,special,orphan,gold=1,nll=-float(logp[1]),row=0)
        self.assertAlmostEqual(float(target.sum()),1)
        self.assertAlmostEqual(metrics["residual"],.2)
        self.assertAlmostEqual(metrics["orphan_output_mass"],.1)
        self.assertAlmostEqual(metrics["nonEOS_special_mass"],.1)
        self.assertAlmostEqual(metrics["eos_mass"],.3)
        self.assertAlmostEqual(metrics["projected_top1_absolute_mass"],.5)
        self.assertAlmostEqual(metrics["projected_top2_absolute_mass"],.8)
        self.assertAlmostEqual(target[1],0) # Native Ultra pad
        self.assertAlmostEqual(target[4],.2) # explicit residual mass
    def test_gold_nll_source_sidecar_mismatch_is_rejected(self):
        p=np.asarray([.25,.25,.25,.25],dtype=np.float32)
        with patch.object(a,"N",4),patch.object(a,"STUDENT",2),patch.object(a,"TOPS",(1,)):
            with self.assertRaisesRegex(ValueError,"gold-NLL"):
                a.measure_row(np.log(p),np.asarray([0,0,2,2],dtype=np.int32),
                    np.asarray([False,False,True,False]),np.asarray([False,False,False,True]),
                    gold=1,nll=3.0,row=0)
    def test_normalizer_rejects_missing_source_probability(self):
        p=np.asarray([.2,.2,.2,.2],dtype=np.float32)
        with patch.object(a,"N",4),patch.object(a,"STUDENT",2),patch.object(a,"TOPS",(1,)):
            with self.assertRaisesRegex(ValueError,"unnormalized"):
                a.measure_row(np.log(p),np.asarray([0,0,2,2],dtype=np.int32),
                    np.asarray([False,False,True,False]),np.asarray([False,False,False,True]),
                    gold=1,nll=-float(np.log(p)[1]),row=0)
    def test_percentile_summary(self):
        d=a.percentile([1,2,3,4])
        self.assertAlmostEqual(d["mean"],2.5)
        self.assertAlmostEqual(d["median"],2.5)
        self.assertAlmostEqual(d["min"],1)
        self.assertAlmostEqual(d["max"],4)

if __name__=="__main__":unittest.main()
