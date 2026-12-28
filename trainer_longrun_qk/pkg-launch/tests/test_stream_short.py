"""Answer-only targets, frozen lexical storage and the preflight boundary."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training import stream_short as study


class Chars:
    def encode(self, s, add_special_tokens=False):
        return SimpleNamespace(ids=list(map(ord, s)))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))


class ShortPassTest(unittest.TestCase):
    def test_shift_and_eos(self):
        q = "Question: Rewrite this.\n\nTime?\nAnswer:"
        answer = " Now."
        x, y, seg, pos, active = study.encode([dict(prompt=q, reply=answer)], Chars())[0]
        n = len(q + answer)
        self.assertEqual(x[:n].tolist(), list(map(ord, q + answer)))
        self.assertEqual(pos[:n].tolist(), list(range(n)))
        self.assertTrue((seg[:n] == 0).all() and (seg[n:] == -1).all())
        self.assertEqual(np.flatnonzero(active).tolist(), list(range(len(q) - 1, n)))
        self.assertEqual(y[active == 1].tolist(), [*map(ord, answer), 2])

    def test_lengths_include_eos_and_no_prompt_retokenization(self):
        q = "Question: " + "A" * 46 + "\nAnswer:"
        self.assertEqual(len(q), 64)
        reply = " " + "x" * 62
        x = study.encode([dict(prompt=q, reply=reply)], Chars())
        self.assertEqual(x[0, 4].sum(), 64)
        for p, a in ((q + " ", reply), (q.replace("A", "AA", 1), reply),
                     (q, " "), (q, " x\ny"), (q, " \x01"), (q, reply + "x")):
            with self.assertRaises(ValueError):
                study.encode([dict(prompt=p, reply=a)], Chars())

        class Merged(Chars):
            def encode(self, s, **kw):
                return super().encode(s.replace(": x", "µ"), **kw)

        with self.assertRaises(ValueError):
            study.encode([dict(prompt=q, reply=reply)], Merged())

    def test_preflight_never_fetches_training_or_evaluation_data(self):
        data = study.synthetic()
        self.assertEqual(data.shape, (16, 5, 128))
        self.assertTrue((data[:, 4].sum(1) == 64).all())
        self.assertTrue((data[:, 1, 126] == 2).all())
        with patch.object(study, "runtime") as runner, patch.object(study, "trainer"), \
                patch.object(study, "turns") as turns, patch.object(study, "fit", return_value=[{}, {}]), \
                patch.object(torch, "cuda"), patch.object(Path, "exists", return_value=False), \
                patch("builtins.print"), \
                patch("sys.argv", ["run", "--mode", "preflight", "--out", "unused"]):
            runner.return_value.load_checkpoint.return_value = (torch.nn.Identity(), None, None, None,
                                                                 None, {"run_id": "s5"}, None)
            study.main()
            turns.assert_not_called()
            runner.return_value.read.assert_not_called()
            self.assertEqual(runner.return_value.save.call_args.args[1], "preflight")

    def test_frozen_lookup_is_excluded(self):
        net = torch.nn.Module()
        net.engram = torch.nn.Module()
        net.engram.rows = torch.nn.Embedding(4, 2)
        net.proj = torch.nn.Linear(2, 1)
        fake = SimpleNamespace()
        fake.optimizers = lambda m: (torch.optim.SGD(m.proj.parameters(), lr=0.01), None,
                                     list(m.proj.parameters()))
        updates = []

        def step(m, opt, sparse, params, batch, micro, index, device, lr):
            self.assertFalse(m.engram.rows.weight.requires_grad)
            self.assertEqual((lr, len(batch), micro), (0.00016, 8, 8))
            updates.append(index)
            m.proj(m.engram.rows(torch.tensor([0]))).sum().backward()
            opt.step()
            opt.zero_grad()
            return dict(grad_norm=1, valid_targets=8*64)

        fake.train_step = step
        bias = net.proj.bias.item()
        study.fit(net, fake, study.synthetic(), torch.device("cpu"))
        self.assertEqual(updates, [1, 2])
        self.assertFalse(net.training)
        self.assertNotEqual(net.proj.bias.item(), bias)
        fake.optimizers = lambda m: (torch.optim.SGD(m.parameters(), lr=0.01), None, [])
        with self.assertRaisesRegex(ValueError, "separate"):
            study.fit(net, fake, study.synthetic(), torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
