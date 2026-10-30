"""Full-vocab projection accounting tests. CPU, no model inference."""
import math,unittest
from experiments.teacher_transfer_v1 import sco301_teacher_projection_fidelity_v1 as p
class TeacherProjectionFidelity(unittest.TestCase):
    def fixture(self,width=128000):
        logits=[-math.inf]*width
        ids=[p.RESIDUAL_ID]*width
        for j,(pr,target) in enumerate(((.3,2),(.2,3),(.2,3),(.1,0),(.2,p.RESIDUAL_ID))):
            logits[j]=math.log(pr);ids[j]=target
        return logits,ids
    def test_full_probability_and_eos_pad(self):
        logits,ids=self.fixture()
        x=p.project_full_teacher_logits(logits,ids,ks=(1,2,3,32))
        self.assertAlmostEqual(x["source_probs_sum"],1.)
        self.assertAlmostEqual(x["projected_probs_sum"],1.)
        self.assertAlmostEqual(x["source_unmapped_residual_mass"],.2)
        self.assertAlmostEqual(x["mapped_student_EOS_mass"],.1)
        self.assertEqual(x["mapped_student_PAD_mass"],0)
        self.assertAlmostEqual(x["projected_topK"]["1"]["unconditional_ordinary_mass"],.4)
        self.assertAlmostEqual(x["source_topK_then_project"]["1"]["missing_source_tail_mass"],.7)
        self.assertAlmostEqual(x["source_topK_then_project"]["1"]["L1_error_against_full_projection_unnormalized"],.7)
        self.assertAlmostEqual(x["projected_topK"]["32"]["ordinary_mass_conditional_on_mapped"],.8/.8)
    def test_topK_source_before_projection_loses_mapped_tail(self):
        logits,ids=self.fixture()
        x=p.project_full_teacher_logits(logits,ids,ks=(2,))
        pre=x["source_topK_then_project"]["2"]["original_teacher_topK_retained_mass"]
        post=x["projected_topK"]["2"]["unconditional_ordinary_mass"]
        self.assertLess(pre,1)
        self.assertAlmostEqual(post,.7)
    def test_full_qwen_248k_width(self):
        logits,ids=self.fixture(248320)
        x=p.project_full_teacher_logits(logits,ids,ks=(32,64,128))
        self.assertEqual(x["source_output_width"],248320)
        self.assertEqual(x["target_width"],16384)
        self.assertAlmostEqual(x["source_unmapped_residual_mass"],.2)
    def test_padded_source_logits_can_be_negative_infinity(self):
        self.assertEqual(p.probs_from_logits([0.,-math.inf]),[1.,0.])
    def test_source_invalids_refused(self):
        logits,ids=self.fixture()
        ids[0]=1
        with self.assertRaisesRegex(ValueError,"PAD"):
            p.project_full_teacher_logits(logits,ids)
        ids[0]=-1
        with self.assertRaisesRegex(ValueError,"mapping"):
            p.project_full_teacher_logits(logits,ids)
        with self.assertRaisesRegex(ValueError,"output count"):
            p.project_full_teacher_logits(logits[:11],ids[:11])
        with self.assertRaisesRegex(ValueError,"NaN"):
            p.probs_from_logits([float("nan"),0.])
    def test_stable_tie_breaking(self):
        self.assertEqual(p.stable_top_indices([.5,.5,0.],2),[0,1])
if __name__=="__main__":unittest.main()
