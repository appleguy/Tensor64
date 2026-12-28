"""Small checkpoint fixtures for the two distinct Compass memory readers."""
import unittest
import torch

from experiments.stream_klm import COMPASS_PACK, MEMORY, MEMORY_DATA, MEMORY_RUNS, memory_family, validate


class MemoryCheckpoints(unittest.TestCase):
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
