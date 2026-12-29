"""Exercise KV-only and lagged views with real SDPA and two host decisions."""
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("host weight execution requires PyTorch") from exc
from torch import nn
from torch.nn import functional as F

from codesign.tick_e2e.host_weight_execution import HostSession, WeightBank, WeightExecution
from codesign.tick_e2e.host_weight_plan import plan_weights
from codesign.tick_e2e.host_family_compare import state_contract, snapshot_state


class PlainGQA(nn.Module):
    """Two query heads share a K/V head. There is no QKV temporal convolution."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(8, 8, bias=False)
        self.key = nn.Linear(8, 4, bias=False)
        self.value = nn.Linear(8, 4, bias=False)
        self.output = nn.Linear(8, 8, bias=False)

    def forward(self, inputs, past):
        query = self.query(inputs).unflatten(-1, (2, 4)).transpose(1, 2)
        key = self.key(inputs).unsqueeze(1)
        value = self.value(inputs).unsqueeze(1)
        if past is not None:
            key = torch.cat((past[0], key), dim=-2)
            value = torch.cat((past[1], value), dim=-2)
        y = F.scaled_dot_product_attention(
            query, key.repeat_interleave(2, dim=1), value.repeat_interleave(2, dim=1),
            is_causal=past is None,
        )
        return self.output(y.transpose(1, 2).flatten(-2)), (key, value)


class PlainKVSession(unittest.TestCase):
    @torch.inference_mode()
    def plan_prefill_and_decode(self, with_lag):
        generator = torch.Generator().manual_seed(81)
        model = PlainGQA().eval()
        tokens = torch.randn(1, 4, 8, generator=generator)
        bank = WeightBank(model)
        session = native_past = None
        for before, after in ((0, 3), (3, 4)):
            inputs = tokens[:, before:after]
            with WeightExecution(bank) as captured:
                expected, native_past = model(inputs, native_past)
            extra = (tokens[:, max(0, after-2):after].clone(),) if with_lag else ()
            state = ((*native_past, *extra),)
            visits = state_contract(state, before)
            plan = plan_weights("plain-gqa", captured.calls, bank.manifest(), routed=False,
                                state=visits, state_capacity=4, ram_base=128)
            session = session or HostSession(bank, plan)
            past = session.state[0][:2] if session.state is not None else None
            with WeightExecution(bank, calls=captured.calls, plan=plan, session=session) as placed:
                actual, actual_past = model(inputs, past)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual(placed.operators, captured.operators)
            written = session.written
            published, = session.publish(plan, ((*actual_past, *extra),))
            self.assertEqual(len(published), 3 if with_lag else 2)
            self.assertEqual(snapshot_state((published,), after), snapshot_state(state, after))
            self.assertEqual(session.written - written,
                             32 * (after - before) + sum(t.nbytes for t in extra))
            for got, want in zip(published[:2], native_past, strict=True):
                torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_with_lag(self):
        self.plan_prefill_and_decode(with_lag=True)

    def test_plain_gqa_can_publish_its_native_kv_only(self):
        self.plan_prefill_and_decode(with_lag=False)


if __name__ == "__main__":
    unittest.main()
