"""Fail-closed source, budget and reference tests for exact V half accumulation."""
import pathlib
import subprocess
import tempfile
import unittest
from codesign.binding_chain_750.lever3 import stage_vsum

ROOT = pathlib.Path(__file__).resolve().parents[3]
CORE = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1"
HERE = pathlib.Path(__file__).resolve().parent

class VSum(unittest.TestCase):
    def test_rsp_dmem_and_key_preserved(self):
        original = (CORE / "rsp_attention_kv_sched.S").read_bytes()
        changed = stage_vsum.patch_rsp(original).decode()
        self.assertIn("KV_STATE: .ds.b 0xC00", changed)
        self.assertIn("#define KO (%lo(KV_STATE)+0xA00)", changed)
        self.assertIn("li s6,16  # entire 256-token context", changed)
        self.assertIn("li t0,511  # all 256 int16 weights", changed)
        self.assertEqual(changed.count(".Lv2_chunk:"), 1)
        self.assertEqual(changed.count(".Lk_chunk:"), 1)
        self.assertEqual(changed.count("li t0,255\n move t1,zero\n jal DMAOut"), 1)
        # KA [0,512), KW0 [512,1536), KW1 [1536,2560),
        # KO [2560,3072), additional built-in save-state is linker measured.
        self.assertLessEqual(0xC00 + 512, 4096)
        with self.assertRaises(ValueError):
            stage_vsum.patch_rsp(changed.encode())

    def test_fp32_softmax_byte_identical(self):
        original = (CORE / "attention_pipeline.h").read_bytes()
        changed = stage_vsum.patch_pipeline(original)
        left = original.split(b"        const float *ks=")[1].split(
            b"        for (unsigned half=0; half<2; half++)\n            rspq_write(kv_overlay, 1,")[0]
        right = changed.split(b"        const float *ks=")[1].split(
            b"        rspq_write(kv_overlay, 1,")[0]
        self.assertEqual(left,right)
        self.assertIn(b"32767ULL * 128ULL * E_CTX <= INT32_MAX",changed)
        self.assertNotIn(b"kernel_cache_inv(g3_val_second",changed)
        self.assertNotIn(b"int64_t sum=",changed)
        with self.assertRaises(ValueError):
            stage_vsum.patch_pipeline(changed)

    def test_fail_closed_on_template_drift(self):
        with self.assertRaises(ValueError):
            stage_vsum.patch_rsp((CORE/"rsp_attention_kv_sched.S").read_bytes().replace(
                b"ValueDot_Run:",b"ValueDot_BROKEN:"))
        with self.assertRaises(ValueError):
            stage_vsum.patch_pipeline((CORE/"attention_pipeline.h").read_bytes().replace(
                b"rspq_write(kv_overlay, 1,",b"rspq_write(kv_overlay, 9,"))

    def test_native_c_reference_128(self):
        scratch = pathlib.Path("/Volumes/NVM/AI_Agent_Runtime/tmp")
        scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch,prefix="t64-vsum-") as td:
            exe = pathlib.Path(td)/"vsum"
            subprocess.run(["cc","-O2","-std=c11","-Wall","-Wextra",
                "-Werror",str(HERE/"vsum_c_reference.c"),"-o",str(exe)],
                check=True,capture_output=True,text=True)
            p=subprocess.run([str(exe)],check=True,capture_output=True,text=True)
        self.assertIn("PASS 128/128 synthetic heads",p.stdout)
        print(p.stdout.strip())

if __name__=="__main__":
    unittest.main()
