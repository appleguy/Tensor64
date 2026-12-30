"""CPU checks for the T2 training iterator and optimizer restart."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import t2_train as t


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(7, 4)
        self.extra = torch.nn.Parameter(torch.zeros(1, 4))
        self.extra._no_weight_decay = True

    def forward(self, x, pos, cu, size):
        return self.embed(x) + self.extra


class FakeStream:
    def __init__(self, text, held=False, cursor=None):
        self.index = -1 if held else (cursor or 0)

    def batch(self, step):
        self.index += 1
        x = torch.arange(64 * 8).reshape(64, 8) + self.index
        return torch.stack((x % 7, (x + 1) % 7, (x - self.index) % 4)).int(), self.index


class Training(unittest.TestCase):
    def test_lexical_expansion(self):
        def build(rows, large):
            m = Tiny()
            m.lexical = torch.nn.Module()
            m.lexical.banks = torch.nn.Embedding(rows, 4)
            m.lexical.banks.weight._no_weight_decay = large
            m.out = torch.nn.Linear(4, 4)
            return m, t.optimizer(m, fused=False)

        small, before = build(12, False)
        for i, p in enumerate(small.parameters(), 1):
            p.grad = torch.full_like(p, float(i))
        before.step()
        state = dict(model=small.state_dict(), opt=before.state_dict())
        large, after = build(96, True)
        t.widen_state(state, large, after)
        large.load_state_dict(state["model"])
        after.load_state_dict(state["opt"])
        self.assertTrue(any(p is large.lexical.banks.weight for p in after.param_groups[1]["params"]))
        self.assertEqual(after.param_groups[1]["weight_decay"], 0.)
        for name, p in small.named_parameters():
            q = dict(large.named_parameters())[name]
            for k in ("weight", "step", "exp_avg", "exp_avg_sq"):
                a, b = (p, q) if k == "weight" else (before.state[p][k], after.state[q][k])
                if name == t.LEXICAL and k != "step":
                    idx = torch.arange(96)
                    a = a[(idx // 24)*3 + idx % 3]
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_mix(self):
        rows = [t.source_rows(i) for i in range(1, 6)]
        self.assertTrue(all(sum(r.values()) == 64 for r in rows))
        self.assertEqual([sum(r[s] for r in rows) for s in t.SOURCES], [112, 128, 64, 16])

    def test_resets_and_accumulation(self):
        data, _ = FakeStream(None).batch(1)
        data[2, 1] = torch.tensor([0, 1, 2, 0, 1, 0, 1, 2])
        parts = t.transfer(t.pack(data, 2), "cpu")
        self.assertEqual(parts[0][3].tolist(), [0, 4, 8, 11, 13, 16])
        self.assertEqual(parts[0][4], 4)
        self.assertEqual(torch.cat([p[1] for p in parts]).tolist(), data[1].flatten().tolist())
        results = []
        for micro in (4, 64):
            torch.manual_seed(123)
            model = Tiny()
            opt = t.optimizer(model, fused=False)
            self.assertIs(opt.param_groups[1]["params"][0], model.extra)
            stats = t.update(model, opt, t.pack(data, micro), 128, "cpu")
            results.append((stats, model.embed.weight.grad))
        torch.testing.assert_close(*results)

    def test_restart(self):
        def digest(data):
            return str(data[0, 0, 0].item())

        reader = SimpleNamespace(Stream=FakeStream, batch_digest=digest)
        builder = SimpleNamespace(build=lambda device: Tiny(), PARAMETERS=32)
        with tempfile.TemporaryDirectory(dir=".") as folder, contextlib.redirect_stdout(io.StringIO()):
            def run(name, step):
                root = Path(folder) / name
                args = SimpleNamespace(root=root, micro=[16], until=step, model_pin="tiny")
                t.train(args, reader, None, builder, "cpu")
                return torch.load(root / "latest.pt", weights_only=True)

            first = run("split", 2)
            self.assertEqual(first["cursor"], 2)
            resumed = run("split", 5)
            direct = run("direct", 5)
            for field in ("model", "opt", "rng"):
                torch.testing.assert_close(resumed.pop(field), direct.pop(field), rtol=0, atol=0)
            self.assertEqual(resumed, direct)
            class Finite(FakeStream):
                def batch(self, step):
                    if step > 2:
                        raise ValueError("Source ended")
                    return super().batch(step)

            reader.Stream = Finite
            self.assertEqual(run("finite", 2)["step"], 2)
            with self.assertRaisesRegex(ValueError, "Source ended"):
                run("exhaust", 3)
            self.assertEqual(run("exhaust", 2)["cursor"], 2)
            root = Path(folder)
            t.checkpoint(root, {"step": 4096})
            t.checkpoint(root, {"step": 4352})
            self.assertEqual(torch.load(root / "step-00004096.pt", weights_only=True)["step"], 4096)
            self.assertEqual(torch.load(root / "latest.pt", weights_only=True)["step"], 4352)


if __name__ == "__main__":
    unittest.main()

# tensor64-training-lead-2 · Codex GPT-6 · 01a2c2f8-269f-7f31-be0d-9bfe3b3ee649 · trial-dlq.12.53.3
