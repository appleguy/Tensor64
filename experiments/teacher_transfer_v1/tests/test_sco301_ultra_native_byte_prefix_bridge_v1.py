"""CPU-only original LFM -> native Ultra 16K EOS and byte prefixes."""
import unittest
from experiments.teacher_transfer_v1 import sco301_ultra_native_byte_prefix_bridge_v1 as b
class UltraBytePrefixBridge(unittest.TestCase):
    @staticmethod
    def fixture():
        source={"model":{"type":"BPE","vocab":{"a":0,"b":1,"abc":2,"ab":3}},
            "added_tokens":[{"id":n+4,"content":"<|im_end|>" if n==0 else f"<NATIVE{n}>"}
                for n in range(124)]}
        target={"model":{"type":"BPE","vocab":{"<|endoftext|>":0,"<|pad|>":1,"a":2,"b":3,"ab":4,"x":5}},
                "added_tokens":[{"id":0,"content":"<|endoftext|>"},{"id":1,"content":"<|pad|>"}]}
        return source,target
    def test_exact_eos_only_not_pad_or_other_special(self):
        src,dst=self.fixture()
        m=b.convert(src,dst,source_width=140,student_width=140,source_eos_id=4)
        ids=m["source_to_student_or_residual"]
        self.assertEqual(ids[4],0)
        self.assertEqual(ids[5],140) # any other native special -> residual
        self.assertEqual(ids[2],4) # old abc -> longest student ab
        self.assertEqual(ids[0],2)
        self.assertNotIn(1,ids) # never generate PAD from teacher
        self.assertEqual(m["counts"]["unmapped_native_special"],123)
        self.assertTrue(m["no_model_loaded_or_gpu_used"])
    def test_different_eos_source_id_fails_closed(self):
        s,t=self.fixture()
        with self.assertRaisesRegex(ValueError,"config EOS"):
            b.convert(s,t,source_width=140,student_width=140,source_eos_id=7)
    def test_unexpected_student_native_added_tokens_fail(self):
        s,t=self.fixture()
        t["added_tokens"].append({"id":40,"content":"<|im_end|>"})
        with self.assertRaisesRegex(ValueError,"AddedToken contracts"):
            b.convert(s,t,source_width=140,student_width=140,source_eos_id=4)
    def test_unrepresented_teacher_bytes_fail_closed(self):
        s,t=self.fixture()
        del s["model"]["vocab"]["abc"]
        s["model"]["vocab"]["@"]=2
        with self.assertRaisesRegex(ValueError,"byte coverage"):
            b.convert(s,t,source_width=140,student_width=140,source_eos_id=4)
if __name__=="__main__":unittest.main()
