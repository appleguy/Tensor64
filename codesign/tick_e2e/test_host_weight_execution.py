"""Real operators and a tied parameter exercise the staged host entry point."""
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("host weight execution requires PyTorch") from exc

from .host_weight_execution import HostSession, WeightBank, WeightExecution
from .host_family_compare import state_contract
from .host_weight_plan import plan_weights


class HostWeightTest(unittest.TestCase):
    @torch.inference_mode()
    def test_planned_cache_feeds_next_forward(self):
        torch.manual_seed(57)
        model = torch.nn.Linear(8, 8, bias=False)
        bank = WeightBank(model)

        def run(x, carry):
            values = model(x)
            states = []
            for visit in range(2):
                q = values.reshape(1, -1, 2, 4).transpose(1, 2)
                key, value, lag = q.half(), q.neg().half(), values
                if carry:
                    k, v, history = carry[visit]
                    key = torch.cat((k, key), dim=2)
                    value = torch.cat((v, value), dim=2)
                    lag = torch.cat((history, values), dim=1)
                states.append((key, value, lag[:, -2:]))
                values = torch.nn.functional.scaled_dot_product_attention(
                    q, key.float(), value.float()).transpose(1, 2).reshape(1, -1, 8)
            return values, states

        for routed in (False, True):
            previous, native, session = 0, None, None
            geometry = dict(layers=2, experts=4 if routed else 0, top_k=2 if routed else 0)
            for count in (3, 1, 1):
                x = torch.randn(1, count, 8)
                with WeightExecution(bank) as trace:
                    expected, native = run(x, native)
                state = state_contract(native, previous)
                plan = plan_weights("test", trace.calls, bank.manifest(), routed=routed,
                                    state=state, state_capacity=5, ram_base=1792, geometry=geometry)
                session = session or HostSession(bank, plan)
                before = session.written
                with WeightExecution(bank, calls=trace.calls, plan=plan, session=session):
                    actual, result = run(x, session.state)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                staged = session.publish(plan, result)
                # Per visit: two half heads of width four for both K and V, plus two FP32 lags.
                self.assertEqual(session.written - before, 2 * (count * 32 + 64))
                self.assertEqual(plan["pi_bytes"], model.weight.nbytes)
                self.assertEqual(plan["transfers"], 1)
                for placed, source in zip(staged, native, strict=True):
                    for tensor, ref in zip(placed, source, strict=True):
                        torch.testing.assert_close(tensor, ref, rtol=0, atol=0)
                previous += count
            with self.assertRaisesRegex(ValueError, "window"):
                session.publish(plan, result)
            with self.assertRaisesRegex(ValueError, "capacity"):
                plan_weights("test", trace.calls, bank.manifest(), routed=routed,
                             state=state, state_capacity=4, geometry=geometry)
            layout = plan["state_layout"]
            with self.assertRaisesRegex(ValueError, "original weight bank"):
                WeightExecution(WeightBank(model), calls=trace.calls, plan=plan, session=session)
            current = HostSession(bank, plan)
            current.positions = layout["before"]
            layout["visits"][1][0]["address"] = layout["visits"][0][0]["address"]
            with self.assertRaisesRegex(ValueError, "moved"):
                current.publish(plan, result)
            with self.assertRaisesRegex(ValueError, "overlap"):
                broken = HostSession(bank, plan)
                broken.positions = layout["before"]
                broken.publish(plan, result)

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
