"""Small checkpoint fixtures for the two distinct Compass memory readers."""
import io
import unittest
import torch

from experiments.pkm_recovery import MIDPOINT, PARENT, RUN, inference_state, weights
from experiments.stream_klm import (COMPASS_PACK, MEMORY, MEMORY_DATA, MEMORY_RUNS,
                                    document_sums, memory_family, validate)


class MemoryCheckpoints(unittest.TestCase):
    def test_midpoint_stream_keeps_only_inference_tensors(self):
        shared = dict(run_id=RUN, data_sha=COMPASS_PACK, graph_sha="g", binding_sha="b",
                      data_digest=MEMORY_DATA)
        stage = dict(run=RUN, parent=PARENT, start=229376, stop=262144)
        progress = [MIDPOINT*64, MIDPOINT, 123, 123]
        marker = dict(stage=stage, sha256="a"*64, progress=progress)
        meta = dict(recovery_stage=stage, progress=progress, identity=shared, sparse={"m": torch.ones(3)},
                    recovery_parent=dict(checkpoint_sha256=PARENT), rng=torch.tensor([7]))
        tensors = {"model.pkm.values": torch.empty((262144, 510), device="meta"),
                   "model.pkm.norm_mean": torch.zeros(3, 512),
                   "model.pkm.norm_var": torch.ones(3, 512)}
        source = dict(state_dict=tensors, n1=meta, optimizer_states=[{"state": torch.ones(10)}],
                      env={"T64_PKM": "512", "UNRELATED": "ignore"})
        blob = io.BytesIO()
        torch.save(inference_state(source, marker, shared), blob)
        blob.seek(0)
        state = torch.load(blob, weights_only=True, map_location="cpu")
        self.assertEqual(set(state), {"model", "progress", "recovery_sha256", "env",
                                      "run_id", "graph_sha", "binding_sha", "data_sha"})
        self.assertEqual(set(state["model"]), {"pkm.values", "pkm.norm_mean", "pkm.norm_var"})
        self.assertEqual(state["env"], {"T64_PKM": "512"})
        validate("pkm-507-mid", MIDPOINT, marker["sha256"], shared, state)
        with self.assertRaises(ValueError):
            validate("pkm-507-mid", MIDPOINT, "b"*64, shared, state)
        with self.assertRaises(ValueError):
            inference_state(source, {**marker, "progress": [0, 0]}, shared)
        with self.assertRaises(ValueError):
            weights({"model.values": torch.zeros(10)[2:5]})

    def test_eos_once_and_padding_ignored(self):
        logits = torch.zeros(2, 3, 2, dtype=torch.bfloat16)
        labels = torch.tensor([[0, 0, 1], [1, 1, 0]])
        mask = torch.tensor([[1, 0, 1], [1, 1, 0]])
        nll, counts, eos_nll, eos_counts = document_sums(logits, labels, mask)
        self.assertEqual(counts.tolist(), [2, 2])
        self.assertEqual(eos_counts.tolist(), [1, 0])
        self.assertEqual(eos_nll.tolist(), [nll[0].item()/2, 0])
        self.assertAlmostEqual(nll.sum().item()/counts.sum().item(), 0.69314718, places=6)

    def test_checkpoint_identity(self):
        for step in (264192, 266240):
            self.assertEqual(MEMORY[f"pkm-507-{step}"], (MEMORY["pkm-507"][0], step))
            self.assertEqual(MEMORY[f"pkm-507-values-{step}"],
                             (MEMORY["pkm-507"][0] + "/pkm-value-lr15625", step))
        self.assertEqual(MEMORY["pkm-507-294912"], (MEMORY["pkm-507"][0], 294912))
        for arm, (_, step) in MEMORY.items():
            family = memory_family(arm)
            shared = dict(run_id=MEMORY_RUNS[family], data_sha=COMPASS_PACK, binding_sha="b", graph_sha="g")
            receipt = dict(shared, step=step, export_sha256="export",
                           data_digest=COMPASS_PACK if family == "p1c" else MEMORY_DATA)
            state = dict(shared, progress=[step * 64, step], env={"T64_PKM": "512"},
                         model={"pkm.values": torch.empty((262144, 510), device="meta")})
            if arm == "pkm-507-mid":
                state["recovery_sha256"] = receipt.pop("export_sha256")
            if arm.startswith("pkm-507-values-"):
                receipt["pkm_values_lr_mult"] = state["pkm_values_lr_mult"] = 0.15625
                with self.assertRaisesRegex(ValueError, "semantic value"):
                    validate(f"pkm-507-{step}", step, "export", receipt, state)
                with self.assertRaisesRegex(ValueError, "semantic value"):
                    validate(arm, step, "export", receipt, dict(state, pkm_values_lr_mult=0.625))
            validate(arm, step, "export", receipt, state)
            with self.assertRaises(ValueError):
                validate(arm, step, "other", receipt, state)
            for change in (dict(run_id="other"), dict(env={"T64_PKM": "512", "T64_DENSE_ARCH": "s1"}),
                           dict(model={"pkm.values": torch.empty((256, 510), device="meta")})):
                with self.assertRaises(ValueError):
                    validate(arm, step, "export", receipt, {**state, **change})
            with self.assertRaises(ValueError):
                validate(arm, step, "export", {**receipt, "data_digest": "other"}, state)
            with self.assertRaises(ValueError):
                validate(arm, step - 1, "export", receipt, state)
