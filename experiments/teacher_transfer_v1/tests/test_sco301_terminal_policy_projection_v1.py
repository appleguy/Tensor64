"""CPU-only native EOS policy tests; no model weights."""
import unittest
from experiments.teacher_transfer_v1 import sco301_terminal_policy_projection_v1 as p

class TerminalPolicyTests(unittest.TestCase):
    def fixture(self):
        ids=[p.STUDENT]*p.N
        ids[p.ID_IMEND]=p.ULTRA_EOS
        base={"source_model_output_width":p.N,"target_student_output_width":p.STUDENT,
              "source_to_student_or_residual":ids}
        src={"added_tokens":[{"id":p.ID_IMEND,"content":"<|im_end|>"},
                             {"id":p.ID_ENDOFTEXT,"content":"<|endoftext|>"}]}
        dst={"added_tokens":[{"id":0,"content":"<|endoftext|>"},
                             {"id":1,"content":"<|pad|>"}]}
        return base,src,dst
    def test_one_id_only_and_baseline_unmutated(self):
        a,s,t=self.fixture()
        b=p.dual_terminal_candidate(a,s,t)
        self.assertEqual(b["changed_source_ids"],[p.ID_ENDOFTEXT])
        self.assertEqual(b["source_to_student_or_residual"][p.ID_ENDOFTEXT],0)
        self.assertEqual(a["source_to_student_or_residual"][p.ID_ENDOFTEXT],p.STUDENT)
        self.assertEqual(b["source_to_student_or_residual"][p.ID_IMEND],0)
        self.assertNotIn(1,b["source_to_student_or_residual"])
        self.assertTrue(b["not_global_default"])
    def test_baseline_precondition_rejects_reapplication(self):
        a,s,t=self.fixture()
        a["source_to_student_or_residual"][p.ID_ENDOFTEXT]=0
        with self.assertRaisesRegex(ValueError,"preconditions"):
            p.dual_terminal_candidate(a,s,t)
    def test_swapped_native_special_identity_refused(self):
        a,s,t=self.fixture()
        s["added_tokens"][0]["content"]="<|endoftext|>"
        with self.assertRaisesRegex(ValueError,"terminal contract"):
            p.dual_terminal_candidate(a,s,t)
if __name__=="__main__":unittest.main()
