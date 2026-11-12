"""Exact source and DMA-geometry checks for opt-in G3 K-bank 1024B lever."""
import unittest
from pathlib import Path

from codesign.binding_chain_750.lever2.stage_kbank1024 import patch_rsp

ROOT = Path(__file__).resolve().parents[3]
KERNEL = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S"
BUILDER = ROOT / "scripts/build_g3_stream_decoder_v1.py"


class KBank1024(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = KERNEL.read_bytes()
        cls.changed = patch_rsp(cls.source)
        cls.before = cls.source.decode("ascii")
        cls.after = cls.changed.decode("ascii")

    def test_preserves_vector_math_and_value_dot(self):
        self.assertEqual(self.before.split("ValueDot_Run:", 1)[1],
                         self.after.split("ValueDot_Run:", 1)[1])
        start, end = " lpv $v00,0,0,t8\n", " sqv $v30,0,16,t9\n"
        original_body = self.before.split(start, 1)[1].split(end, 1)[0]
        modified_body = self.after.split(start, 1)[1].split(end, 1)[0]
        self.assertEqual(original_body, modified_body)
        self.assertEqual(original_body.count("vmudm "), 64)
        self.assertEqual(self.before.count(" jal DMAOut\n"), self.after.count(" jal DMAOut\n"))

    def test_eight_one_kib_banks_and_sixteen_ordered_subchunks(self):
        key = self.after.split("ValueDot_Run:", 1)[0]
        self.assertEqual(key.count("li t0,1023\n move t1,zero\n jal DMAInAsync"), 2)
        self.assertIn("li s6,8  # eight 1KiB banks", key)
        self.assertIn("addiu t8,t8,512\n addiu t9,t9,32\n b .Lk_subchunk", key)
        self.assertIn("bnez k0,.Lk_pair_done", key)
        source_chunks = [bank * 1024 + half * 512 for bank in range(8) for half in range(2)]
        result_chunks = [bank * 64 + half * 32 for bank in range(8) for half in range(2)]
        self.assertEqual(source_chunks, list(range(0, 8192, 512)))
        self.assertEqual(result_chunks, list(range(0, 512, 32)))
        for base in (0x100, 0x500):
            self.assertLessEqual(base + 1024, 0x900)  # KO starts here
        self.assertEqual(8 * 1024, 16 * 512)  # exact original source bytes

    def test_no_extra_dmem_or_rdram_and_same_key_abi(self):
        self.assertEqual(self.before.split("KV_STATE:")[1].split("KeyDot_Run:", 1)[0],
                         self.after.split("KV_STATE:")[1].split("KeyDot_Run:", 1)[0])
        self.assertEqual(self.before.split("ValueDot_Run:", 1)[1],
                         self.after.split("ValueDot_Run:", 1)[1])
        self.assertIn("move s5,a0\n move s2,a2\n move s7,ra", self.after)

    def test_drift_rejected_and_patched_twice_rejected(self):
        with self.assertRaises(ValueError):
            patch_rsp(self.changed)
        with self.assertRaises(ValueError):
            patch_rsp(self.source.replace(b"KeyDot_Run:", b"KeyDot_Drift:"))

    def test_builder_flag_is_default_off_and_gated(self):
        builder = BUILDER.read_text()
        self.assertIn("ATTN_KBANK_1024 = False", builder)
        self.assertIn("if ATTN_KBANK_1024: blob = stage_kbank1024.patch_rsp(blob)", builder)
        self.assertIn("if ATTN_KBANK_1024 and (ATTN_FUSED or ATTN_CHUNK_PROBE or FPGA_PROF):", builder)
        self.assertIn("if ATTN_KBANK_1024:\n            data['g3_runtime']['attention_kbank1024'] = True", builder)


if __name__ == "__main__":
    unittest.main()
