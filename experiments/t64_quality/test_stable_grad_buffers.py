import unittest

import torch

from experiments.t64_quality.stable_grad_buffers import StableGradBuffers


class ConditionalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.active = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        self.inactive = torch.nn.Parameter(torch.tensor([3.0, 4.0]))

    def forward(self, values):
        return (values * self.active).sum()


class TestStableGradBuffers(unittest.TestCase):
    def test_keeps_grad_addresses_and_skips_unused_parameters(self):
        model = ConditionalModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.2)
        state = StableGradBuffers(model.parameters())
        inactive = model.inactive.detach().clone()
        gradient_address = model.active.grad.data_ptr()

        for values in (torch.tensor([2.0, -1.0]), torch.tensor([-0.5, 3.0])):
            state.zero_grad(optimizer)
            model(values).backward()
            suspended = state.suspend_unused()
            self.assertEqual([parameter for parameter, _ in suspended], [model.inactive])
            try:
                optimizer.step()
            finally:
                state.restore(suspended)
            self.assertEqual(model.active.grad.data_ptr(), gradient_address)
            self.assertTrue(torch.equal(model.inactive, inactive))
            self.assertNotIn(model.inactive, optimizer.state)


if __name__ == "__main__":
    unittest.main()
