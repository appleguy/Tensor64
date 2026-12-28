"""Exercise the CPU export boundary without invoking calibration or packing."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training import chat_publish


class ExportSettings(unittest.TestCase):
    def export(self, gate="", start=None, *, weights=False):
        env = dict(T64_CONTEXT="512", T64_EXPERTS="64", T64_EXPERT_HIDDEN="256", T64_HYBRID_SHARED="128",
                   T64_TOPK="8", T64_EXPERT_GAIN="2.828", T64_SHARED_FFN="192", T64_QK_NORM="1",
                   T64_ENGRAM_O3_BITS="22", T64_ENGRAM_O4_BITS="18", T64_RAGGED_LAYOUT="compact",
                   T64_MUON_FUSED_FP32="1", T64_EXPERT_BF16_CACHE="1")
        if gate:
            env.update(T64_ATTN_GATE=gate, T64_ATTN_GATE_START=start)
        model = {"core.0.gate": torch.tensor([1.])}
        if weights:
            model["core.0.attention.gate_weight"] = torch.zeros(8, 512)
            model["core.0.attention.gate_bias"] = torch.zeros(8)
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            (root / "export-revision").write_text("fixture")
            path = root / "model.pt"
            torch.save(dict(env=env, model=model, topk=8), path)
            digest = chat_publish.file_digest(path)
            folder = root / "exports" / digest
            folder.mkdir(parents=True)
            path.rename(folder / "model.pt")
            with patch.dict(os.environ, T64_CONTEXT="256", T64_ATTN_GATE="head", T64_RAGGED_TUNE="1"), \
                    patch.object(chat_publish, "subprocess") as process:
                chat_publish.console_export(root, digest)
                calls = [call.kwargs["env"] for call in process.run.call_args_list]
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            self.assertEqual(calls[0]["T64_CONTEXT"], "128")
            self.assertEqual(calls[0]["T64_CALIB_SELECTIVE"], "0")
            for name in ("RAGGED_LAYOUT", "RAGGED_TUNE", "MUON_FUSED_FP32", "EXPERT_BF16_CACHE"):
                self.assertNotIn("T64_" + name, calls[0])
            return calls[0]

    def test_gate_and_canonical_dimensions(self):
        for start in ("fresh", "graft"):
            env = self.export("head", start, weights=True)
            self.assertEqual(env["T64_ATTN_GATE"], "head")
            self.assertEqual(env["T64_ATTN_GATE_START"], start)
            self.assertEqual(env["T64_EXPERT_HIDDEN"], "256")
            self.assertEqual(env["T64_TOPK"], "8")

    def test_ungated_ignores_host(self):
        self.assertNotIn("T64_ATTN_GATE", self.export())

    def test_mismatched_gate(self):
        with self.assertRaisesRegex(ValueError, "checkpoint weights"):
            self.export("head", "fresh")
        with self.assertRaisesRegex(ValueError, "initialization"):
            self.export("head", "invalid", weights=True)
