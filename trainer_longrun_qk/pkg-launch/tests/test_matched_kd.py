"""Short, invented documents exercise the KLM path without teacher assets or real inputs."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from experiments import klm_pilot
from n1data.matched import VOCABS, PACKING
from training import longrun
from training.kd_adapter import KDConfig, KDStep, check_resolved_distillation
from training.kd_cache import write_cache
from training.kd_loss import baseline_ce, partition_ce
from training.kd_packing import check_matched
from training.identity import run_id_of


def rows():
    # Two whole members per row. Real EOS, then PAD in the second row only.
    return np.array([[[11, 12, 2, 13, 14, 2], [12, 2, 0, 14, 2, 0],
                      [0, 0, -1, 1, 1, -1], [0, 1, 0, 0, 1, 0], [1, 1, 0, 1, 1, 0]],
                     [[15, 16, 2, 17, 2, 0], [16, 2, 0, 2, 0, 0],
                      [0, 0, -1, 1, -1, -1], [0, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0]]], dtype="<i2")


def teacher(x, seg, pos):
    assert (seg.ge(0) == x.gt(2)).all()
    y = x.roll(-1, 1)
    # PAD and BOS deliberately outrank the valid classes.
    lg = F.one_hot(y, 4100).float() * 8
    lg[..., 100:131] = 2  # distinct distractors, never adjacent gold labels
    lg[..., :2] = 20
    return lg


class PilotTest(unittest.TestCase):
    def test_separators(self):
        self.assertEqual(check_matched(rows()), dict(rows=2, supervised=7, supervised_eos=4, padding=1))
        for plane, index, value in [(0, 2, 1), (0, 3, 4100), (0, 5, 0), (1, 1, 13),
                                    (2, 3, 0), (3, 3, 3), (4, 2, 1)]:
            bad = rows()
            bad[0, plane, index] = value
            with self.assertRaises(ValueError):
                check_matched(bad)

    def test_grouped_gradient_with_tail_and_mask(self):
        logits = torch.tensor([[[0., 0., 4., 3., 2., 1.], [0.] * 6]], requires_grad=True)
        legal = logits.masked_fill(torch.arange(6) < 2, torch.finfo(torch.float32).min)
        idx = torch.tensor([[[3, 2], [0, 0]]])
        top = torch.tensor([[[0.5, 0.25], [0., 0.]]], dtype=torch.float16)
        tail = torch.tensor([[0.25, 0.]])
        actual = partition_ce(legal, idx, top, tail, torch.tensor([[1, 0]]))
        p = logits[0, 0, 2:].softmax(-1)
        expected = -(0.5*p[1].log() + 0.25*p[0].log() + 0.25*p[2:].sum().log())
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, logits)[0],
                                   torch.autograd.grad(expected, logits)[0])

    def test_objective_binding_and_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            v = VOCABS["klm4k"]
            data = rows()
            digest = write_cache(root / "cache", rows=data, logits_fn=teacher,
                                 k=32, teacher={"model_id": "fixture"}, teacher_checkpoint=b"fixture",
                                 packing_contract=PACKING, global_rows=1, vocab=v.size, batch=1,
                                 tokenizer_sha256=v.sha256, data_manifest_sha256="a"*64,
                                 data_train_sha256="b"*64, shard_rows=1)
            meta = json.loads((root / "cache/cache-manifest.json").read_bytes())
            self.assertEqual(meta["dtypes"]["topk_prob"], "float16")
            self.assertEqual(meta["convention_probe"]["0"], 1.)
            base = dict(data=dict(packing=PACKING, tokenizer="klm4k", tokenizer_sha256=v.sha256, carry=0),
                        env=dict(T64_DENSE_ARCH="s1", T64_VOCAB_SIZE="4100", T64_ROUTE_CLAMP="0.7"),
                        variant="ce", looks=[256, 8192], execution=dict(checkpoint_every=2048), updates=490000)
            control = dict(run_id=run_id_of(base), graph=b"{}", resolved=base)
            with patch.object(klm_pilot, "CHECKPOINT", meta["teacher"]["sha256"]):
                klm_pilot.write_recipe(root, control, digest)
            plan = longrun.Recipe(**json.loads((root / "next.json").read_bytes()))
            with patch.object(longrun, "check_arm", return_value=control):
                resolved, _ = plan.resolve(root)
            self.assertNotEqual(control["run_id"], resolved["run_id"])
            self.assertEqual(resolved["looks"], [256])
            self.assertEqual(resolved["updates"], 490000)
            config = KDConfig.load(root / "kd.json")
            kd = KDStep(config, context=6, global_rows=1, data_manifest_sha="a"*64,
                        data_train_sha="b"*64, min_rows=2)
            check_resolved_distillation(resolved, kd)
            with self.assertRaises(ValueError):
                check_resolved_distillation(resolved, None)
            kd.accept(data)
            chunk = kd.cache.chunk(0, data)
            idx, q, tail, tmask = chunk
            self.assertTrue((idx[data[:, 4] == 1] >= 2).all())
            self.assertTrue((q[data[:, 4] == 0] == 0).all())
            self.assertGreater(float(tail.sum()), 0.)
            other = data.copy()
            other[0, 0, 0] += 1
            with self.assertRaisesRegex(ValueError, "alignment"):
                kd.cache.chunk(0, other)
            kd.check_resume(kd.checkpoint_state(2, 1, data), 2, 1, data)
            dist = SimpleNamespace(masked_ce=baseline_ce)
            model = torch.nn.Embedding(20, 4160)
            def ranked_step(module, *args, backward, **kwargs):
                loss = 0.
                for row in torch.tensor(data, dtype=torch.long):
                    lg = module(row[0])
                    item = dist.masked_ce(lg, row[1], row[4]) / 7
                    backward(item)
                    loss += item.item()
                return dict(loss=loss, valid_targets=7)
            dist.ranked_step = ranked_step
            stats = kd.step(SimpleNamespace(distributed=dist), model, None, None, [], data, 1, 1, "cpu",
                            0, .0001, backward=lambda loss: loss.backward())
            self.assertAlmostEqual(stats["loss"], .7 * stats["ce_loss"] + .3 * stats["kd_loss"], places=5)
            self.assertEqual(stats["kd_targets"], 7)
            self.assertIs(dist.masked_ce, baseline_ce)
            self.assertNotIn("forward", model.__dict__)
            self.assertTrue(torch.isfinite(model.weight.grad).all())
            self.assertEqual(float(model.weight.grad[[0, 2]].abs().sum()), 0.)
