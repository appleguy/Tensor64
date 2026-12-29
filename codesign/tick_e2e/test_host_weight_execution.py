"""Real operators and a tied parameter exercise the staged host entry point."""
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("host weight execution requires PyTorch") from exc

from .host_weight_execution import WeightBank, WeightExecution
from .host_weight_plan import plan_weights


class HostWeightTest(unittest.TestCase):
    @torch.inference_mode()
    def test_tied_table_and_wrong_binding(self):
        torch.manual_seed(7)
        model = torch.nn.Module()
        model.embed = torch.nn.Embedding(9, 4)
        model.block = torch.nn.Linear(4, 4)
        model.head = torch.nn.Linear(4, 9, bias=False)
        model.head.weight = model.embed.weight
        model.register_buffer("offset", torch.arange(4, dtype=torch.float32))

        def forward():
            values = model.block(model.embed(torch.tensor([[2, 1]]))) + model.offset
            return model.head(values.sin())

        bank = WeightBank(model)
        with WeightExecution(bank) as observe:
            expected = forward()
        plan = plan_weights("test", observe.calls, bank.manifest(), routed=False)
        with WeightExecution(bank, calls=observe.calls, plan=plan) as execute:
            actual = forward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(execute.loads, 4)
        self.assertEqual(execute.operators, observe.operators)
        self.assertEqual(bank.manifest()["embed.weight"]["aliases"], ["embed.weight", "head.weight"])
        relocated = plan_weights("test", observe.calls, bank.manifest(), routed=False, ram_base=1792)
        for original, shifted in zip(plan["operations"], relocated["operations"], strict=True):
            for weight, use in original.items():
                self.assertEqual(shifted[weight]["address"], use["address"] + 1792)
        with WeightExecution(bank, calls=observe.calls, plan=relocated):
            shifted_logits = forward()
        torch.testing.assert_close(shifted_logits, expected, atol=0, rtol=0)
        for uploads in plan["scheduled"]:
            uploads[:] = [load for load in uploads if load[0] != "embed.weight"]
        with self.assertRaisesRegex(ValueError, "unavailable"):
            with WeightExecution(bank, calls=observe.calls, plan=plan):
                forward()


if __name__ == "__main__":
    unittest.main()
