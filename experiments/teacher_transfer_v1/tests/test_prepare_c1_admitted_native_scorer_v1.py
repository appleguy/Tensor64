#!/usr/bin/env python3
"""SCO-301 guarded C1 scorer source creation tests; CPU only and no model load."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
MODULE_PATH = REPO/"experiments/teacher_transfer_v1/prepare_c1_admitted_native_scorer_v1.py"
source_spec = importlib.util.spec_from_file_location("t64_c1_generate",MODULE_PATH)
assert source_spec and source_spec.loader
module = importlib.util.module_from_spec(source_spec)
source_spec.loader.exec_module(module)
SRC = REPO/"experiments/teacher_transfer_v1/lightning30b_package/src/stagea_score.cpp"
HEADER = REPO/"experiments/teacher_transfer_v1/lightning30b_package/src/c1_posttrained_admitted_launch_gate.hpp"

def sha(path:Path)->str:return hashlib.sha256(path.read_bytes()).hexdigest()

class GuardedScorerSource(unittest.TestCase):
    def test_original_is_pinned_and_unchanged(self):
        self.assertTrue(SRC.is_file())
        self.assertEqual(sha(SRC),module.SOURCE_SHA)
        content=SRC.read_text()
        self.assertNotIn("c1_posttrained_admitted_launch_gate.hpp",content)
        self.assertEqual(content.count("t64::backend_init();"),1)

    def test_gpu_gate_before_all_outputs_or_model_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/"guarded.cpp"
            module.build(SRC,HEADER,out)
            code=out.read_text()
            self.assertEqual(code.count("t64_posttrained_admission::verify_or_throw(argv[10], argv[12])"),1)
            before=code.index("t64_posttrained_admission::verify_or_throw")
            for marker in (
                "t64::read_requests(request_path)",
                'std::ofstream ref_out;',
                'ref_out.open(ref_path',
                "t64::backend_init();",
                "llama_model_load_from_file",
                "std::ofstream output(output_path",
            ):
                self.assertGreater(code.index(marker),before,marker)
            self.assertIn('if (argc != 9 && argc != 13)',code)
            self.assertIn('if (gpu_layers > 0)',code)
            self.assertIn('CPU fixture must not claim an admitted GPU receipt',code)
            self.assertIn('GPU scorer requires exactly the pinned native admitted receipt',code)
            self.assertEqual(code.count("normalized_logp("),SRC.read_text().count("normalized_logp("))
            manifest=json.loads(out.with_suffix(".receipt.json").read_text())
            self.assertEqual(manifest["generated_scorer_sha256"],sha(out))
            self.assertEqual(manifest["in_process_gate_header_sha256"],sha(HEADER))
            self.assertFalse(manifest["GPU_run_executed"])
            with self.assertRaises(FileExistsError):
                module.build(SRC,HEADER,out)

    def test_modified_untrusted_source_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            temp=Path(directory)/"source.cpp"
            temp.write_bytes(SRC.read_bytes()+b"\n")
            out=Path(directory)/"test.cpp"
            with self.assertRaises(ValueError):
                module.build(temp,HEADER,out)
            self.assertFalse(out.exists())

    def test_header_binds_exact_real_wrx_gate(self):
        code=HEADER.read_text()
        self.assertIn('PyRun_StringFlags(gate, Py_file_input',code)
        self.assertIn('expected_issue_id="SCO-301"',code)
        self.assertIn('verify_cuda_gate(',code)
        self.assertIn('os.environ.get("T64_WRX_ADMITTED_RECEIPT_SHA256"',code)
        self.assertIn('bd7b913c10bedbc06c14ef33e28a19623cd27fee16922ce977324e0eb36e79cd',code)
        self.assertIn('os.environ.get("T64_WRX_ADMITTED_RECEIPT_PATH"',code)
        self.assertIn('raise std::runtime_error',code.replace('throw std::runtime_error','raise std::runtime_error'))

if __name__=="__main__":
    unittest.main()
