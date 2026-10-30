"""No-GPU source-only Qwen3.8 native→Ultra 16K special/end-marker checks."""
from __future__ import annotations
import unittest
from experiments.teacher_transfer_v1 import sco301_qwen38_to_ultra16k_bridge_v1 as bridge
class Qwen38NativeBridgeTests(unittest.TestCase):
    @staticmethod
    def example():
        added=[]
        for i in range(33):
            val=248044+i
            added.append({"id":val,"content":(
                "<|endoftext|>" if val==248044 else
                "<|im_end|>" if val==248046 else
                f"<QWEN_NATIVE_{val}>"),"special":True})
        source={"model":{"type":"BPE","vocab":{"a":0,"ab":1,"abc":2,"z":3}},
                "normalizer":{"type":"NFC"},"added_tokens":added}
        cfg={"text_config":{"vocab_size":248320,"eos_token_id":248044}}
        student={"model":{"type":"BPE","vocab":{"<|endoftext|>":0,"<|pad|>":1,
                   "a":2,"ab":3,"z":4,"x":5}},
                "added_tokens":[{"id":0,"content":"<|endoftext|>","special":True},
                                {"id":1,"content":"<|pad|>","special":True}]}
        return source,cfg,student
    def test_all_native_source_ids_accounted_without_pad(self):
        source,cfg,student=self.example()
        result=bridge.build(source,cfg,student)
        mapping=result["source_to_student_or_residual"]
        self.assertEqual(len(mapping),248320)
        self.assertEqual(mapping[0],2)
        self.assertEqual(mapping[1],3)
        self.assertEqual(mapping[2],3)
        self.assertEqual(mapping[248044],0)
        self.assertEqual(mapping[248046],0)
        self.assertEqual(mapping[248045],16384)
        self.assertNotIn(1,mapping)
        self.assertEqual(result["counts"]["assistant_eos_markers"],2)
        self.assertEqual(result["counts"]["other_source_added_tokens"],31)
        self.assertEqual(result["counts"]["exact_same_bytes"],3)
        self.assertEqual(result["counts"]["teacher_longer_than_student_prefix"],1)
        self.assertEqual(result["counts"]["residual_output_ids"],248320-6)
    def test_nfc_normalization_must_be_known(self):
        s,c,t=self.example()
        s["normalizer"]=None
        with self.assertRaisesRegex(ValueError,"NFC"):
            bridge.build(s,c,t)
    def test_endoftext_and_message_are_not_interchangeable_with_padding(self):
        s,c,t=self.example()
        s["added_tokens"][2]["content"]="<UNEXPECTED>"
        with self.assertRaisesRegex(ValueError,"end-of-message"):
            bridge.build(s,c,t)
    def test_unexpected_head_width_and_eos_fails_closed(self):
        s,c,t=self.example()
        c["text_config"]["eos_token_id"]=248046
        with self.assertRaisesRegex(ValueError,"config"):
            bridge.build(s,c,t)
    def test_student_eos_pad_pair_must_remain_unchanged(self):
        s,c,t=self.example()
        t["added_tokens"][1]["id"]=2
        with self.assertRaisesRegex(ValueError,"EOS/PAD"):
            bridge.build(s,c,t)
if __name__=="__main__":unittest.main()
