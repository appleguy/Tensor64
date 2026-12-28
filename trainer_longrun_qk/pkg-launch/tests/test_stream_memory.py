"""Small checkpoint fixtures for the two distinct Compass memory readers."""
import unittest
import torch

from experiments.stream_klm import (COMPASS_PACK, MEMORY, MEMORY_DATA, MEMORY_RUNS,
                                    document_sums, memory_family, validate)


class MemoryCheckpoints(unittest.TestCase):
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
        for arm, (_, step) in MEMORY.items():
            family = memory_family(arm)
            shared = dict(run_id=MEMORY_RUNS[family], data_sha=COMPASS_PACK, binding_sha="b", graph_sha="g")
            receipt = dict(shared, step=step, export_sha256="export",
                           data_digest=COMPASS_PACK if family == "p1c" else MEMORY_DATA)
            state = dict(shared, progress=[step * 64, step], env={"T64_PKM": "512"},
                         model={"pkm.values": torch.empty((262144, 510), device="meta")})
            validate(arm, step, "export", receipt, state)
            for change in (dict(run_id="other"), dict(env={"T64_PKM": "512", "T64_DENSE_ARCH": "s1"}),
                           dict(model={"pkm.values": torch.empty((256, 510), device="meta")})):
                with self.assertRaises(ValueError):
                    validate(arm, step, "export", receipt, {**state, **change})
            with self.assertRaises(ValueError):
                validate(arm, step, "export", {**receipt, "data_digest": "other"}, state)
            with self.assertRaises(ValueError):
                validate(arm, step - 1, "export", receipt, state)
