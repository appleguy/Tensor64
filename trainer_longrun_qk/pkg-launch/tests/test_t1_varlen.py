"""Exercise the real Mixtral dispatcher with a CPU per-document attention reference."""
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from experiments import t1, t1_varlen as probe
from experiments.v6_throughput import build


def reference(q, k, v, cu, cu_k, longest, longest_k, *, window_size, enable_gqa):
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert cu is cu_k and longest == longest_k == int(cu.diff().max())
    assert window_size == (-1, 0) and enable_gqa
    pieces = []
    for start, stop in zip(cu[:-1], cu[1:]):
        x, y, z = (t[start:stop].transpose(0, 1) for t in (q, k, v))
        y, z = (t.repeat_interleave(x.size(0) // t.size(0), dim=0) for t in (y, z))
        pieces.append(F.scaled_dot_product_attention(x, y, z, is_causal=True).transpose(0, 1))
    return torch.cat(pieces)


class VarlenTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.pos = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 0, 1, 2, 3, 4, 5],
                                 [0, 0, 1, 0, 1, 2, 3, 0], [0, 1, 2, 3, 0, 1, 2, 3]])
        self.batch = torch.stack([torch.randint(8, 256, (4, 8)), torch.randint(1, 256, (4, 8)), self.pos])

    def test_groups(self):
        planes = torch.cat((self.pos, torch.zeros_like(self.pos)))
        (a, m), (b, n) = probe.layouts(planes, "cpu")
        self.assertEqual((m, n), (8, 1))
        self.assertEqual(a.dtype, torch.int32)
        self.assertEqual(a.tolist(), [0, 8, 10, 16, 17, 19, 23, 24, 28, 32])
        self.assertEqual(b.tolist(), list(range(33)))
        for bad in (planes[:5], planes + 1, planes * 2, planes[:, :0]):
            with self.assertRaises(ValueError):
                probe.layouts(bad, "cpu")
        with self.assertRaises(ValueError):
            probe.no_dense_mask(attention_mask=planes)

    @patch("experiments.t1_varlen.varlen_attn", side_effect=reference)
    def test_complete_update(self, dispatched):
        probe.register()
        batch = torch.cat((self.batch, self.batch.flip(1)), dim=1)
        for packed in (False, True):
            torch.manual_seed(121)
            model = build(True, "cpu", bos_token_id=None)
            model.set_attn_implementation(probe.NAME if packed else "sdpa")
            if not packed:
                start = model.state_dict()
                start = {k: v.clone() for k, v in start.items()}
            opt = torch.optim.AdamW(model.parameters(), lr=t1.lr(1), betas=tuple(t1.RECIPE["betas"]),
                                    weight_decay=t1.RECIPE["weight_decay"])
            row = probe.run_batch(t1, model, batch.to(torch.int32), packed, opt, 1)
            self.assertEqual(row["targets"], 64)
            self.assertEqual(row["physical_micro"], 4)
            self.assertEqual(row["lr"], t1.lr(1))
            self.assertTrue(all(int(s["step"]) == 1 for s in opt.state.values()))
            if not packed:
                previous = dict(model.named_parameters())
                self.assertEqual(probe.update_error(model, start, previous), 0.)
                self.assertEqual(probe.update_error(model, previous, start), 1.)
            else:
                self.assertLess(probe.update_error(model, start, previous), .3)
        self.assertEqual(dispatched.call_count, len(model.model.layers) * 2)

    @patch("experiments.t1_varlen.varlen_attn", side_effect=reference)
    def test_single_token_document_then_row_boundary(self, dispatched):
        probe.register()
        model = build(True, "cpu", bos_token_id=None)
        self.batch[2, 0] = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0])
        for backend in ("sdpa", probe.NAME):
            model.set_attn_implementation(backend)
            result = probe.isolate(model, self.batch, backend == probe.NAME)
            self.assertEqual((result["row"], result["start"], result["target"]), (0, 7, 7))
            self.assertEqual((result["first_moe_repeat"], result["final_repeat"]), (0, 0))

    @patch("experiments.t1_varlen.varlen_attn", side_effect=reference)
    def test_dispatch_loss_balance_and_gradients(self, dispatched):
        probe.register()
        model = build(True, "cpu", bos_token_id=None)
        probe.isolate(model, self.batch, False)
        stats, _ = t1.backward_batch(model, self.batch, 4, True)
        ref = [p.grad.detach().clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        model.set_attn_implementation(probe.NAME)
        probe.isolate(model, self.batch, True)
        packed = probe.Packed(model, probe.layouts(self.pos, "cpu"))
        new, _ = t1.backward_batch(packed, self.batch, 4, True)
        self.assertEqual(packed.used, 1)
        self.assertEqual(dispatched.call_count, len(model.model.layers) * 6)
        torch.testing.assert_close(new, stats, rtol=.02, atol=.002)
        self.assertLess(t1.gradient_error(model, ref), .06)
        model.set_attn_implementation("sdpa")
        a = t1.evaluate(model, self.batch, 0, domains=("one", "two"))
        self.assertEqual(a["targets"], self.pos.numel())
        self.assertEqual(dispatched.call_count, len(model.model.layers) * 6)

    @patch("experiments.t1_varlen.varlen_attn", side_effect=reference)
    def test_resume_and_periodic_held_switch(self, dispatched):
        probe.register()
        batch = torch.cat((self.batch, self.batch.flip(1)), dim=1).int()
        model = build(True, "cpu", bos_token_id=None)
        opt = torch.optim.AdamW(model.parameters(), lr=t1.lr(1), betas=tuple(t1.RECIPE["betas"]))
        net, inputs = t1.prepare_batch(model, batch, "cpu", 4, None)
        self.assertIs(net, model)
        t1.train_step(net, opt, inputs, 1, layer_aux=True, micro=4)
        held = t1.measure_held(model, 1, inputs, "held", inputs[:, :2], "wiki")
        cursor = {"fineweb": [518, 13, 0]}
        state = dict(recipe=t1.LAYER_RECIPE, step=1, cursor=cursor, model=model.state_dict(),
                     optimizer=opt.state_dict(), held=held, first={}, next_digest="next",
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.tensor([37]))

        # Use the real strict restore without a GPU or a checkpoint on disk.
        model = build(True, "cpu", bos_token_id=None)
        opt = torch.optim.AdamW(model.parameters())
        with patch.object(torch, "load", return_value=state), patch.object(torch.cuda, "set_rng_state") as rng:
            restored = t1.restore(t1.SOURCE, model, opt, 1, recipe=state["recipe"])
        rng.assert_called_once_with(state["cuda_rng"])
        self.assertEqual(restored, (cursor, {}, held, "next"))
        self.assertEqual(t1.measure_held(model, 1, inputs, "held", inputs[:, :2], "wiki",
                                         backend=probe), held)
        for step in (2, 3):
            net, inputs = t1.prepare_batch(model, batch, "cpu", 4, probe)
            with patch.object(t1, "layer_balance", wraps=t1.layer_balance) as balance:
                row = t1.train_step(net, opt, inputs, step, layer_aux=True, micro=4)
            self.assertEqual((row["targets"], row["lr"], net.used, balance.call_count),
                             (64, t1.lr(step), 2, 4))
            self.assertTrue(all(int(s["step"]) == step for s in opt.state.values()))
            result = t1.measure_held(model, step, inputs, "held", inputs[:, :2], "wiki", backend=probe)
            self.assertEqual((result["targets"], result["wiki"]["targets"]), (64, 16))
            self.assertTrue(model.training)
            self.assertEqual(model.config._attn_implementation, probe.NAME)
            self.assertEqual(dispatched.call_count, (step - 1) * 2 * len(model.model.layers))
        self.assertEqual(model.state_dict().keys(), state["model"].keys())
        self.assertTrue(torch.equal(torch.get_rng_state(), state["cpu_rng"]))
