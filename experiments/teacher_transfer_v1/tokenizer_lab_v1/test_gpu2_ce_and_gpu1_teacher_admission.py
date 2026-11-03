#!/usr/bin/env python3
"""CPU-only regressions for scoped SCO-396 one-shot GPU admission helpers."""
from __future__ import annotations
import json
import os
import unittest
from unittest.mock import patch

import gpu2_mellum_ce_canary as ce
import gpu1_mellum_teacher_probe as teacher

class FakeAPI:
    def __init__(self,models):
        self.value=json.dumps({"models":models}).encode()
    def __enter__(self):return self
    def __exit__(self,*args):return None
    def read(self,n):return self.value

class GPUAdmissionRegression(unittest.TestCase):
    def test_ce_accepts_own_python_gpu_process_only(self):
        rows=[{"pid":str(os.getpid()),"name":"python.exe",
               "reported_allocation":"[n/a]"}]
        with patch.object(ce,"urlopen",return_value=FakeAPI([])), \
             patch.object(ce.admission,"other_compute_users",return_value=(rows,[])):
            ce.ensure_ollama_still_idle({"ollama_seen":True})
    def test_ce_refuses_foreign_python_process(self):
        rows=[{"pid":str(os.getpid()+123),"name":"python.exe",
               "reported_allocation":"[n/a]"}]
        with patch.object(ce,"urlopen",return_value=FakeAPI([])), \
             patch.object(ce.admission,"other_compute_users",return_value=(rows,[])):
            with self.assertRaisesRegex(RuntimeError,"foreign"):
                ce.ensure_ollama_still_idle({"ollama_seen":True})
    def test_ce_refuses_new_ollama_model(self):
        with patch.object(ce,"urlopen",return_value=FakeAPI([{"name":"other"}])):
            with self.assertRaisesRegex(RuntimeError,"loaded a model"):
                ce.ensure_ollama_still_idle({"ollama_seen":True})
    def test_gpu1_accepts_only_exact_child_cli_process(self):
        pid=789123
        rows=[{"pid":str(pid),"name":"llama-cli.exe",
               "reported_allocation":"[n/a]"}]
        with patch.object(teacher,"get_idle_ollama_models",return_value=[]), \
             patch.object(teacher.admission,"other_compute_users",return_value=(rows,[])):
            teacher.live_process_safety(pid,{"ollama_seen":True})
    def test_gpu1_refuses_other_cli_process(self):
        pid=789123
        rows=[{"pid":str(pid+1),"name":"llama-cli.exe",
               "reported_allocation":"[n/a]"}]
        with patch.object(teacher,"get_idle_ollama_models",return_value=[]), \
             patch.object(teacher.admission,"other_compute_users",return_value=(rows,[])):
            with self.assertRaisesRegex(RuntimeError,"foreign"):
                teacher.live_process_safety(pid,{"ollama_seen":True})
    def test_gpu1_refuses_active_ollama_model(self):
        with patch.object(teacher,"get_idle_ollama_models",return_value=[{"name":"foreign"}]):
            with self.assertRaisesRegex(RuntimeError,"Ollama loaded"):
                teacher.live_process_safety(123,{"ollama_seen":True})
    def test_original_source_and_gpu_pins_fixed(self):
        self.assertEqual(ce.VOCAB,16384)
        self.assertEqual((ce.EOS,ce.PAD),(0,1))
        self.assertEqual(ce.SOURCE_SHA,"33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94")
        self.assertEqual(teacher.GPU_UUID,ce.admission.GPU_UUIDS[1])
        self.assertEqual(teacher.EXPECTED_MODEL_BYTES,12925416096)

if __name__=="__main__":
    unittest.main()
