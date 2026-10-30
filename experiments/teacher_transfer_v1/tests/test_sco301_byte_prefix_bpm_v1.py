"""CPU-only BPM longest-prefix mapping, fallback and loss witness."""
import unittest
from experiments.teacher_transfer_v1 import sco301_byte_prefix_bpm_v1 as b
class BytePrefixBPM(unittest.TestCase):
    def fixture(self):
        special=[{"id":i+4,"content":f"<NATIVE{i}>"} for i in range(124)]
        source={"model":{"type":"BPE","vocab":{"a":0,"b":1,"abc":2,"ab":3}},
                "added_tokens":special}
        student={"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2,"x":3}},
                 "added_tokens":special}
        return source,student
    def test_longest_prefix_prefers_a_valid_longer_student_token(self):
        s,t=self.fixture()
        mapping=b.build_map(s,t,140,130)
        rows=mapping["source_to_student_or_residual"]
        self.assertEqual(rows[0],0)
        self.assertEqual(rows[1],1)
        self.assertEqual(rows[2],2)  # original abc -> longest student ab
        self.assertEqual(rows[3],2)
        self.assertEqual(rows[4],4)  # native AddedToken still exact by content
        self.assertEqual(rows[139],130) # explicit orphan
        self.assertEqual(mapping["mapping_counts"]["source_longer_than_prefix"],1)
        self.assertEqual(mapping["mapping_counts"]["exact_same_bytes"],3)
        self.assertTrue(mapping["all_non_residual_mappings_preserve_first_byte_or_native_special"])
    def test_special_tokens_map_by_spelling_not_relocated_ids(self):
        s,t=self.fixture()
        t["added_tokens"]=[dict(x,id=x["id"]+2) for x in t["added_tokens"]]
        m=b.build_map(s,t,140,135)
        self.assertEqual(m["source_to_student_or_residual"][4],6)
    def test_toy_byte_prefix_not_exact_teacher_multitoken_marginal(self):
        # Student token 'abc' may arise from three teacher a+b+c tokens,
        # but a one-step source lookup cannot construct that future path.
        s,t=self.fixture()
        s["model"]["vocab"]={"a":0,"b":1,"c":2,"ab":3}
        t["model"]["vocab"]={"a":0,"b":1,"abc":2,"c":3}
        m=b.build_map(s,t,140,130)
        self.assertNotEqual(m["source_to_student_or_residual"][0],2)
        self.assertTrue(m["warning"].startswith("One teacher token"))
    def test_invalid_added_token_sets_fail_closed(self):
        s,t=self.fixture()
        t["added_tokens"]=t["added_tokens"][:-1]
        with self.assertRaisesRegex(ValueError,"AddedToken"):
            b.build_map(s,t,140,130)
    def test_source_duplicate_token_id_fails_closed(self):
        s,t=self.fixture()
        s["model"]["vocab"]["abc"]=1
        with self.assertRaisesRegex(ValueError,"duplicate"):
            b.build_map(s,t,140,130)
    def test_source_probability_mass_and_student_gradient(self):
        try:import torch
        except ImportError:self.skipTest("torch not installed on Mac host")
        s,t=self.fixture()
        # Full actual expected output widths, toy lexicon IDs.
        src=torch.full((1,128000),-40.,dtype=torch.float32)
        src[0,0]=0.;src[0,1]=0.;src[0,2]=0.;src[0,3]=0.
        mapping=b.build_map(s,t,128000,16384)
        mp=torch.tensor(mapping["source_to_student_or_residual"],dtype=torch.long)
        stu=torch.zeros(1,16384,dtype=torch.float32,requires_grad=True)
        loss=b.pytorch_bpm_kl(src,stu,mp)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(stu.grad).all()))
        self.assertGreater(float(stu.grad.abs().sum()),.00001)
        src[0,100000]=10. # orphan output: fail loudly
        with self.assertRaisesRegex(ValueError,"residual"):
            b.pytorch_bpm_kl(src,stu,mp)
if __name__=="__main__":unittest.main()
