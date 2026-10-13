"""CPU-only, no-file-side-effect checks for the v5 SFT CUDA launcher."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from experiments.t64_quality import run_clean_english_sft_cuda_v12 as v12


class SFTV5LauncherTests(unittest.TestCase):
    def test_pin_exact_source_and_sft_only_steps(self):
        self.assertEqual(len(v12.MANIFEST_SHA),64)
        self.assertEqual(len(v12.AUDIT_SHA),64)
        self.assertEqual(v12.TOKENIZER_SHA,
                         "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66")
        self.assertIn("data_sft_english_ef128_disjoint_v5",str(v12.DATA))
        self.assertEqual(v12.EXPECTED_TRAIN["dialogue:train"],252886)
        self.assertEqual(v12.EXPECTED_TOKENS["dialogue:train"],270419449)
        args=v12.stage_parameters("persona_free_english_sft_v5_cuda_20261013_v12")
        self.assertEqual(args[args.index("--steps")+1],"48")
        self.assertNotIn("2000",args)
        self.assertNotIn("--mix",args)
        self.assertNotIn("--persona",args)
        self.assertIn("--pretrained-sha256",args)

    def test_no_old_v4_or_reserved_run_names(self):
        for name in ("persona_free_english_sft_v4_cuda_20261013_v11",
                     "persona_free_english_sft_v5_cuda_20261013_v11",
                     "persona_free_english_sft_v5_cuda_20261013_v10",
                     "../bad"):
            with self.assertRaises(ValueError):
                v12.stage_parameters(name)

    def test_failed_admission_must_not_create_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=SimpleNamespace(run_name="persona_free_english_sft_v5_cuda_20261013_v12",
                                 check_only=False)
            with (patch.object(v12,"ROOT",root),
                  patch.object(v12,"verify_source_artifacts",
                               return_value={"source":"verified"}),
                  patch.object(v12,"check_resources",
                               return_value=({"gpu_free_mib":3499},
                                             ["GPU 3499 MiB available, 16384 MiB required"]))):
                with self.assertRaisesRegex(RuntimeError,"Refusing SFT v5 CUDA training"):
                    v12.launch(args)
                self.assertFalse((root/"runs"/args.run_name).exists())

    def test_check_only_never_creates_outputs_even_when_admitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=SimpleNamespace(run_name="persona_free_english_sft_v5_cuda_20261013_v12",
                                 check_only=True)
            with (patch.object(v12,"ROOT",root),
                  patch.object(v12,"verify_source_artifacts",
                               return_value={"source":"verified"}),
                  patch.object(v12,"check_resources",
                               return_value=({"gpu_free_mib":20000},[]))):
                self.assertEqual(v12.launch(args),0)
                self.assertFalse((root/"runs"/args.run_name).exists())

    def test_train_collision_scan_lists_dense_and_sparse_jobs(self):
        for name in ("train_t64cs.py","train_existing_assistant_sft_v2.py",
                     "train_moe32_english_facts_qat_cuda_v1.py",
                     "train_english_facts_matched_v1.py"):
            self.assertIn(name,v12.TRAINERS)


if __name__=="__main__":
    unittest.main()
