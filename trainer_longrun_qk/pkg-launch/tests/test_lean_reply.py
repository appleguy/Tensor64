"""Answer labels, 128-token limit and one-pass optimizer behavior."""
import unittest

import torch

from experiments import lean_reply as reply
from experiments import recurrent_moe as ref


class AnswerOnly(unittest.TestCase):
    def test_fanout_cli_parent_scope(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch

        common = ["lean_reply", "--checkpoint", "parent.pt", "--root", "child",
                  "--arm", "h12kv4", "--preflight"]
        previous = ["--prior-result", "parent-result.json"]
        late4 = ["--fanout", "3", "--profile", "late4"]
        cases = (
            ("flux", ["--short", *late4, *previous], True),
            ("flux", ["--short", *late4], True),
            ("flux", ["--short", "--fanout", "3", "--profile", "p2334", *previous], True),
            ("flux", ["--short", "--fanout", "3", "--profile", "p2334"], True),
            ("flux", ["--short", "--fanout", "2"], True),
            ("flux", ["--short", "--fanout", "3", *previous], True),
            ("flux", ["--short", "--fanout", "2", *previous], False),
            ("flux", ["--short", "--fanout", "3", "--profile", "early4", *previous], False),
            ("flux", ["--short", *late4, *previous, "--cool"], False),
            ("flux", ["--uniform", *late4, *previous], False),
            ("wrx80", ["--short", *late4, *previous], False),
        )
        for host, options, allowed in cases:
            argv = common + ["--host", host] + options
            with self.subTest(argv=argv), patch("sys.argv", argv), redirect_stderr(StringIO()):
                with patch.object(reply.Path, "exists", return_value=False), patch.object(
                    reply, "fd", side_effect=RuntimeError("Reached input validation")
                ):
                    if allowed:
                        with self.assertRaisesRegex(RuntimeError, "Reached input validation"):
                            reply.main()
                    else:
                        with self.assertRaises(SystemExit) as error:
                            reply.main()
                        self.assertEqual(error.exception.code, 2)

    def test_matched_middle_widths(self):
        from types import SimpleNamespace
        net = SimpleNamespace(core=[SimpleNamespace() for _ in range(4)])
        for side, gradual in (("early4", "p4332"), ("late4", "p2334")):
            original = reply.install_profile(net, side)
            visits = reply.install_profile(net, gradual)
            expected = [int(x) for x in gradual[1:]]
            self.assertEqual([block.top for block in net.core], expected)
            self.assertEqual(visits, expected * 2)
            self.assertEqual(sum(visits), 24)
            for i in (0, 3, 4, 7):
                self.assertEqual(visits[i], original[i])
            self.assertEqual(sum(original), sum(visits))

    def test_uniform_indices(self):
        ids = reply.uniform_indices(8261, 2596)
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual(len(ids), 2596)
        self.assertTrue(0 <= ids[0] < ids[-1] < 8261)
        self.assertEqual(ids, reply.uniform_indices(8261, 2596))
        with self.assertRaises(ValueError):
            reply.training_data(None, b"", short=True, uniform=True)

    def test_parent_pins(self):
        from unittest.mock import Mock
        lean, prior, check = Mock(), Mock(), Mock()
        args = ({"step": 16384}, "config", "flux", "h12kv4", {}, {})
        reply.parent_identity(lean, *args, None, check)
        lean.continuation_identity.assert_called_once_with(*args)
        lean.late_identity.assert_not_called()
        prior.read_bytes.return_value = b"earlier receipt"
        args[0]["step"] = 32768
        reply.parent_identity(lean, *args, prior, check)
        lean.late_identity.assert_called_once_with(*args, b"earlier receipt", check)
        reply.parent_identity(lean, *args, prior, check, cool=True)
        lean.late_identity.assert_called_with(*args, b"earlier receipt", check, cool=True)
        with self.assertRaisesRegex(ValueError, "32768 Flux"):
            reply.parent_identity(lean, *args, None, check, cool=True)
        with self.assertRaisesRegex(ValueError, "32768 Flux"):
            reply.parent_identity(lean, args[0], "config", "wrx80", "h12kv4", {}, {},
                                  prior, check, cool=True)
        lean.late_identity.side_effect = ValueError("mismatched parent")
        with self.assertRaisesRegex(ValueError, "mismatched parent"):
            reply.parent_identity(lean, *args, prior, check)

    def test_labels(self):
        x, y = reply.collate([([3, 4], [5, 6, 1]), ([2], [7, 1])])
        self.assertEqual(x.tolist(), [[3, 4, 5, 6], [2, 7, 0, 0]])
        self.assertEqual(y.tolist(), [[-100, 5, 6, 1], [7, 1, -100, -100]])

    def test_context(self):
        reply.collate([([4] * 126, [6, 1])])
        for pair in [([4]*127, [6, 1]), ([], [6, 1]), ([2], [1]),
                     ([2], [7, 3]), ([0], [6, 1]), ([2], [1, 1])]:
            with self.assertRaises(ValueError):
                reply.collate([pair])

    def test_batches(self):
        turns = [([3] * (20 - i), [i + 2, 1]) for i in range(19)]
        def ordered():
            return [v for _, y in reply.batches(turns) for v in y[y > 1].tolist()]
        self.assertEqual(ordered(), ordered())
        self.assertEqual(sorted(ordered()), list(range(2, 21)))

    def test_update(self):
        cfg = ref.Config.haidass(vocab=32, width=16, head_dim=4, dense_width=24,
                                 expert_width=12, experts=4, top=2, max_seq_len=128)
        net = ref.RecurrentMoE(cfg)
        opt = torch.optim.AdamW(net.parameters())
        x, y = reply.collate([([3, 4], [5, 6, 1]), ([2], [7, 1])])
        values = reply.update(net, opt, x, y, 1, 1033)
        self.assertTrue(torch.isfinite(values).all())
        self.assertGreater(values[-1].item(), 0.)
        self.assertIs(net.embed.weight, net.head.weight)
        self.assertEqual(opt.state[net.embed.weight]["step"].item(), 1)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], reply.PEAK_LR / 16)


if __name__ == "__main__":
    unittest.main()
