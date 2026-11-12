"""Source-level safety checks for the default-off G3 attention command fusion."""
from pathlib import Path
import unittest
from codesign.binding_chain_750.stage_attention_fusion import patch_rsp, patch_pipeline

ROOT = Path(__file__).resolve().parents[2]
KERNEL = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S"
PIPE = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h"


class AttentionFusion(unittest.TestCase):
    def test_key_unchanged_subpasses_and_output_dma(self):
        original = KERNEL.read_bytes()
        patched = patch_rsp(original).decode()
        self.assertEqual(patched.count(".Lk_chunk:"), 1)
        self.assertEqual(patched.count("li s6,16"), 2)
        self.assertIn("addiu s2,512", patched)
        self.assertIn("beqz k0,.Lk_fused_done", patched)
        self.assertIn("b .Lk_chunk", patched)
        self.assertIn("li t0,511\n move t1,zero\n jal DMAOut", patched)
        self.assertEqual(original.decode().count("KeyDot_Run:"), 1)
        with self.assertRaises(ValueError):
            patch_rsp(patched.encode())

    def test_value_second_output_and_zero_reset(self):
        patched = patch_rsp(KERNEL.read_bytes()).decode()
        self.assertIn("sltiu k0,a3,257", patched)
        self.assertIn("move k1,a3", patched)
        self.assertIn("move s2,k1", patched)
        self.assertIn("move s0,a1\n addiu s0,256", patched)
        self.assertIn("b .Lv2_reset_result", patched)
        self.assertIn(".Lv2_reset_result:\n vxor $v00,$v00,$v00", patched)
        self.assertEqual(patched.count(".Lv2_chunk:"), 1)
        self.assertEqual(patched.count("li s6,8"), 2)

    def test_guest_cpu_softmax_and_checked_sum_unchanged(self):
        original = PIPE.read_bytes().decode()
        modified = patch_pipeline(PIPE.read_bytes()).decode()
        self.assertEqual(modified.count("rspq_write(kv_overlay, 0,"), 1)
        self.assertEqual(modified.count("rspq_write(kv_overlay, 1,"), 1)
        self.assertIn("w7_phys24(g3_val_second+h*E_HD*2)", modified)
        self.assertIn("int64_t sum=(int64_t)s->vdots[h*E_HD+d]+second[d]", modified)
        self.assertIn("if (sum<INT32_MIN || sum>INT32_MAX) return false;", modified)
        self.assertEqual(modified.split("        const float *ks=")[1].split("        rspq_write(kv_overlay, 1,")[0],
                         original.split("        const float *ks=")[1].split("        for (unsigned half=0; half<2; half++)")[0])
        with self.assertRaises(ValueError):
            patch_pipeline(modified.encode())

    def test_drift_fails_closed(self):
        with self.assertRaises(ValueError):
            patch_rsp(KERNEL.read_bytes().replace(b"KeyDot_Run:", b"KeyDot_Drift:"))
        with self.assertRaises(ValueError):
            patch_pipeline(PIPE.read_bytes().replace(b"rspq_write(kv_overlay, 0,", b"rspq_write(kv_overlay, 9,"))


if __name__ == "__main__":
    unittest.main()
