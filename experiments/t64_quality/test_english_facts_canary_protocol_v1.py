"""CPU-only resource-admission and locked-evaluation protocol tests."""
from __future__ import annotations

import unittest

from experiments.t64_quality import preflight_english_facts_cuda_v1 as guard
from experiments.t64_quality.eval_english_facts_checkpoint_v1 import (
    EXPECTED_EVAL_SHA, EVAL_REL, generation_record, read_locked_fixture,
)


class EnglishFactsCanaryProtocolTests(unittest.TestCase):
    def test_locked_forty_eight_prompts(self):
        from pathlib import Path
        repo = Path(__file__).resolve().parents[2]
        prompts = read_locked_fixture(repo / EVAL_REL)
        self.assertEqual(len(prompts), 48)
        self.assertEqual(len(EXPECTED_EVAL_SHA), 64)
        self.assertFalse(any("code" in r["category"] for r in prompts))

    def test_windows_crlf_checkout_has_identical_locked_fixture(self):
        import tempfile
        from pathlib import Path
        original = Path(__file__).resolve().parents[2] / EVAL_REL
        with tempfile.TemporaryDirectory() as directory:
            windows_copy = Path(directory) / "frozen_prompts.jsonl"
            windows_copy.write_bytes(original.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            self.assertEqual(len(read_locked_fixture(windows_copy)), 48)

    def test_generation_record_requires_human_verification(self):
        row = {"id": "EF128-test", "prompt": "Capital of France?",
               "expected": "Paris", "category": "general_facts"}
        result = generation_record(row, "Paris.", [1, 2, 3], 1996)
        self.assertIsNone(result["human_review"]["factually_correct"])
        self.assertFalse(result["hit_generation_cap"])
        self.assertEqual(result["tokens_generated"], 3)

    def test_live_wrx_observed_gpu_must_block_training(self):
        failed = guard.admission_reasons(
            gpu_free_mib=3499,
            e_free_bytes=int(41.43 * guard.GIB),
            output_free_bytes=int(17.23 * guard.GIB),
            same_volume=False, active_trainers=[],
        )
        self.assertTrue(any("GPU" in x for x in failed), failed)

    def test_e_disk_reservation_cannot_breach_floor(self):
        failed = guard.admission_reasons(
            gpu_free_mib=20000, e_free_bytes=int(41.43 * guard.GIB),
            output_free_bytes=int(41.43 * guard.GIB),
            same_volume=True, active_trainers=[],
        )
        self.assertTrue(any("protected corpus reserve" in x for x in failed), failed)

    def test_output_disk_budget_and_trainers(self):
        failed = guard.admission_reasons(
            gpu_free_mib=20000, e_free_bytes=45 * guard.GIB,
            output_free_bytes=12 * guard.GIB, same_volume=False,
            active_trainers=["9999:python.exe"],
        )
        self.assertTrue(any("checkpoint allowance" in x for x in failed), failed)
        self.assertTrue(any("Competing CUDA" in x for x in failed), failed)

    def test_scanner_excludes_own_venv_python_wrapper_not_siblings(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        rows = [{"ProcessId": 100, "Name": "python.exe"},
                {"ProcessId": 101, "Name": "python.exe"},
                {"ProcessId": 102, "Name": "python.exe"},
                {"ProcessId": 103, "Name": "powershell.exe"}]
        with patch.object(guard.os, "getpid", return_value=100), \
             patch.object(guard.os, "getppid", return_value=101), \
             patch.object(guard.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(rows))):
            self.assertEqual(guard.competing_trainers(), ["102:python.exe"])

    def test_admitted_happy_path_requires_true_headroom(self):
        self.assertFalse(guard.admission_reasons(
            gpu_free_mib=20000, e_free_bytes=45 * guard.GIB,
            output_free_bytes=17 * guard.GIB, same_volume=False,
            active_trainers=[],
        ))


if __name__ == "__main__":
    unittest.main()
