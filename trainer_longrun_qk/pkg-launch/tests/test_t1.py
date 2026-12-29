"""T1 router reduction and the document stream shared by the two runs."""
import os
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.t1 import (HOLD, LAYER_RECIPE, LENGTH, RECIPE, ROWS, SEED, WIKI_ROWS, WIKI_EIGHT,
                            WikiReplacement, WikiDose, WIKI_EXTRA_START,
                            Stream, abnormal_loss, batch_digest, branch_recipe, check_release, continuation_recipe, grouped_balance,
                            layer_balance, lr, needs_lookahead, train_step, training_span)


class ScheduleTest(unittest.TestCase):
    def test_span_pair_from_control_only(self):
        base, _ = continuation_recipe({"recipe": LAYER_RECIPE}, "compass", 256, True)
        steady, _ = branch_recipe({"recipe": base}, "steady", 8192, 8704, True)
        control, _ = branch_recipe({"recipe": steady}, "control", 10240, 10752, True)
        wiki, _ = branch_recipe({"recipe": steady}, "wiki8", 10240, 10752, True)
        for arm, span in (("span128", 128), ("span2048", 2048)):
            child, prev = branch_recipe({"recipe": control}, arm, 12288, 12800, True)
            self.assertEqual(prev, control)
            self.assertEqual((child["train_span"], child["rows"], child["parent_branch"]), (span, ROWS, "control"))
            self.assertEqual(lr(12800, arm), 0.0008)
            for parent, start, fork in ((wiki, 12288, True), (control, 11776, True), (control, 12288, False)):
                with self.assertRaises(ValueError):
                    branch_recipe({"recipe": parent}, arm, start, 12800, fork)

    def test_span_continuation_uses_its_own_state(self):
        base, _ = continuation_recipe({"recipe": LAYER_RECIPE}, "compass", 256, True)
        steady, _ = branch_recipe({"recipe": base}, "steady", 8192, 10240, True)
        control, _ = branch_recipe({"recipe": steady}, "control", 10240, 12288, True)
        spans = {arm: branch_recipe({"recipe": control}, arm, 12288, 12800, True)[0]
                 for arm in ("span128", "span2048")}
        for arm, other in (("span128", "span2048"), ("span2048", "span128")):
            saved = spans[arm]
            for start in (12800, 13312):
                self.assertEqual(branch_recipe({"recipe": saved}, arm, start, start+512, False),
                                 (saved, saved))
                self.assertEqual(lr(start+1, arm), 8e-4)
            for old in (control, spans[other], dict(saved, train_span=spans[other]["train_span"]),
                        dict(saved, peak=.0004)):
                with self.assertRaises(ValueError):
                    branch_recipe({"recipe": old}, arm, 12800, 13312, False)
            for start, stop in ((12801, 13313), (12800, 13824)):
                with self.assertRaises(ValueError):
                    branch_recipe({"recipe": saved}, arm, start, stop, False)

    def test_taper_matches_full_span_parent_and_changes_only_schedule(self):
        base, _ = continuation_recipe({"recipe": LAYER_RECIPE}, "compass", 256, True)
        steady, _ = branch_recipe({"recipe": base}, "steady", 8192, 10240, True)
        control, _ = branch_recipe({"recipe": steady}, "control", 10240, 12288, True)
        full, _ = branch_recipe({"recipe": control}, "span2048", 12288, 12800, True)
        child, parent = branch_recipe({"recipe": full}, "taper2048", 13312, 13824, True)
        self.assertEqual(parent, full)
        self.assertEqual(child, dict(full, study="t1.mix.taper2048", branch="taper2048",
                                    parent_branch="span2048", schedule="linear",
                                    schedule_start=13312, schedule_end=13824, final_lr=8e-5))
        steps = range(13313, 13825)
        np.testing.assert_allclose([lr(i, "taper2048") for i in steps], np.linspace(8e-4, 8e-5, 512))
        self.assertTrue(all(lr(i, "span2048") == 8e-4 for i in steps))
        for step in (13312, 13825):
            with self.assertRaises(ValueError):
                lr(step, "taper2048")
        for old, start, fork in ((control, 13312, True), (full, 12800, True), (full, 13312, False)):
            with self.assertRaises(ValueError):
                branch_recipe({"recipe": old}, "taper2048", start, start + 512, fork)

    def test_short_span_resets_at_document_offsets_without_changing_targets(self):
        pos = torch.cat((torch.arange(9), torch.arange(260), torch.arange(1))).int()
        batch = torch.stack((pos + 2, pos + 3, pos)).unsqueeze(1)
        short = training_span(batch, "span128")
        self.assertTrue(torch.equal(short[:2], batch[:2]))
        self.assertEqual(short[2, 0].eq(0).nonzero().flatten().tolist(), [0, 9, 137, 265, 269])
        self.assertEqual(short[2].max().item(), 127)
        self.assertTrue(torch.equal(batch[2, 0], pos))
        for arm in (None, "control", "span2048", "taper2048", "dose16"):
            self.assertIs(training_span(batch, arm), batch)

    def test_dose_only_forks_the_wiki8_endpoint(self):
        self.assertTrue(needs_lookahead(12288, 12288, "wiki8", "wiki8"))
        base, _ = continuation_recipe({"recipe": LAYER_RECIPE}, "compass", 256, True)
        steady, _ = branch_recipe({"recipe": base}, "steady", 8192, 8704, True)
        wiki, _ = branch_recipe({"recipe": steady}, "wiki8", 10240, 10752, True)
        for arm, rows in (("dose8", WIKI_EIGHT), ("dose16", dict(ROWS, fineweb=50, dclm=40, wiki=16))):
            child, previous = branch_recipe({"recipe": wiki}, arm, 12288, 12800, True)
            self.assertEqual(previous, wiki)
            self.assertEqual(child["rows"], rows)
            self.assertEqual(child["parent_branch"], "wiki8")
            self.assertEqual(child["wiki_extra_start"], WIKI_EXTRA_START)
            self.assertEqual(lr(12800, arm), 8e-4)
            self.assertTrue(needs_lookahead(12799, 12800, "wiki8", arm))
            self.assertFalse(needs_lookahead(12800, 12800, "wiki8", arm))
            for prior, start, stop, fork in [(steady,12288,12800,True), (wiki,11776,12288,True),
                                             (wiki,12288,13312,True), (wiki,12288,12800,False)]:
                with self.assertRaises(ValueError):
                    branch_recipe({"recipe": prior}, arm, start, stop, fork)

    def test_dose_split_and_restore_both_wiki_cursors(self):
        split = WIKI_EXTRA_START
        class Text:
            docs = {k: SimpleNamespace(order=range(split+80)) for k in WIKI_ROWS}
            def read(self, name, start, stop):
                if name == "wiki" and start < split and stop > split:
                    raise AssertionError("Prefetched across Wiki split")
                return [np.full(1031, 10000*(i >= split) + i % 2000 + 8, np.int32)
                        for i in range(start, stop)]

        cursor = {k: [HOLD+11, 99, 1] for k in ROWS}
        cursor["wiki"] = [31000, 302, 2]
        text = Text()
        parent, common = WikiReplacement(text, cursor).batch(12289)
        with patch("experiments.t1.digest", side_effect=bytes):
            pin = batch_digest(parent)
            a, left = WikiDose(text, cursor, "dose8", pin).batch(12289)
            treatment = WikiDose(text, cursor, "dose16", pin)
            b, right = treatment.batch(12289)
            with self.assertRaisesRegex(RuntimeError, "parent Wiki8"):
                WikiDose(text, cursor, "dose16", b"bad").batch(12289)
        self.assertEqual(left, common)
        self.assertEqual(left, {k:right[k] for k in common})
        self.assertTrue(torch.equal(a, parent))
        order = np.random.default_rng(SEED + 12289).permutation(128)
        mask = np.isin(order, [50,51,52,53,98,99,100,101])
        self.assertTrue(torch.equal(a[:,~mask], b[:,~mask]))
        self.assertTrue((b[0,mask] >= 10008).all())
        self.assertEqual(int((a != b).any(dim=0).any(dim=-1).sum()), 8)
        self.assertGreater(right["wiki_extra"][1], 0)
        replay, end = WikiDose(text, right, "dose16").batch(12290)
        expected, saved = treatment.batch(12290)
        self.assertEqual(end, saved)
        self.assertTrue(torch.equal(replay, expected))
        with self.assertRaises(ValueError):
            WikiDose(text, dict(right, wiki_extra=[split-1,0,0]), "dose16")
        for key, rank in (("wiki",split-1), ("wiki_extra",split+79)):
            with self.assertRaisesRegex(ValueError, "Exhausted fresh wiki"):
                WikiDose(text, dict(right, **{key:[rank,0,0]}), "dose16").batch(12290)

    def test_mix_uses_selected_parent_and_stays_on_same_schedule(self):
        base, _ = continuation_recipe({"recipe": LAYER_RECIPE}, "compass", 256, True)
        for parent in ("steady", "cool"):
            source, _ = branch_recipe({"recipe": base}, parent, 8192, 8704, True)
            for arm, rows in (("control", ROWS), ("wiki8", WIKI_EIGHT)):
                child, previous = branch_recipe({"recipe": source}, arm, 10240, 10752, True)
                self.assertEqual(previous, source)
                self.assertEqual(child["parent_branch"], parent)
                self.assertEqual(child["schedule"], "constant")
                self.assertEqual(child["rows"], rows)
                self.assertEqual(sum(rows.values()), 128)
                self.assertEqual(lr(10241, arm), 8e-4)
                self.assertEqual(lr(12288, arm), 8e-4)
                self.assertEqual(branch_recipe({"recipe": child}, arm, 10752, 11264, False), (child, child))
                wrong = dict(source, schedule="wrong")
                for prior, start, stop, fork in [(wrong,10240,10752,True), (source,10752,11264,False),
                                                  (child,12288,12800,False), (base,10240,10752,True)]:
                    with self.assertRaises(ValueError):
                        branch_recipe({"recipe": prior}, arm, start, stop, fork)

    def test_wiki_swap_matches_other_120_rows_and_resumes(self):
        class Text:
            docs = {k: SimpleNamespace(order=range(HOLD + 2048)) for k in WIKI_ROWS}

            @staticmethod
            def read(name, start, stop):
                base = list(WIKI_ROWS).index(name) * 2000 + 8
                return [np.full(1027, base + i, np.int32) for i in range(start, stop)]

        cursor = {k:[HOLD+10, 77, 1] for k in ROWS}
        cursor["wiki"] = [HOLD, 0, 0]
        control = Stream(Text(), cursor=cursor)
        plain, after = control.batch(10241)
        with patch("experiments.t1.digest", side_effect=bytes):
            swap = WikiReplacement(Text(), cursor, batch_digest(plain))
            changed, saved = swap.batch(10241)
            with self.assertRaises(RuntimeError):
                WikiReplacement(Text(), cursor, b"wrong").batch(10241)
        self.assertEqual(after, {k:saved[k] for k in ROWS})
        self.assertEqual(cursor["wiki"], [HOLD, 0, 0])
        order = np.random.default_rng(SEED + 10241).permutation(128)
        mask = np.isin(order, [54,55,56,57,102,103,104,105])
        self.assertTrue(torch.equal(plain[:,~mask], changed[:,~mask]))
        self.assertGreaterEqual(int(changed[0,mask].min()), 8008 + HOLD)
        self.assertEqual(int((plain != changed).any(dim=0).any(dim=-1).sum()), 8)
        resumed = WikiReplacement(Text(), saved)
        expected, end = swap.batch(10242)
        actual, cursor = resumed.batch(10242)
        self.assertEqual(cursor, end)
        self.assertTrue(torch.equal(expected, actual))

    def test_branch_resume_and_schedule(self):
        base, _ = continuation_recipe({"recipe": LAYER_RECIPE}, "compass", 256, True)
        for arm in ("steady", "cool"):
            recipe, original = branch_recipe({"recipe": base}, arm, 8192, 8704, True)
            self.assertEqual(original, base)
            self.assertEqual(branch_recipe({"recipe": recipe}, arm, 8704, 9216, False),
                             (recipe, recipe))
            with self.assertRaises(ValueError):
                branch_recipe({"recipe": base}, arm, 8704, 9216, False)
            self.assertEqual(lr(8192, arm), 8e-4)
        self.assertEqual(lr(9216, "cool"), 4e-4)
        self.assertEqual(lr(10240, "cool"), 0.)
        self.assertEqual(lr(10240, "steady"), 8e-4)


class RouterTest(unittest.TestCase):
    def test_opposing_layers(self):
        # Two layers use disjoint sets of four. Pooled shares look exactly fair.
        x = torch.tensor([1.] * 4 + [-1.] * 4).repeat(8, 1)
        routes = (x.requires_grad_(), (-x).detach().requires_grad_())
        local, pooled = layer_balance(routes, compare=True)
        self.assertAlmostEqual(pooled.item(), 4., places=5)
        self.assertAlmostEqual(local.item(), 8. / (1 + np.exp(-2.)), places=5)
        local.backward()
        self.assertTrue((routes[0].grad[:, :4] > 0).all())
        self.assertTrue((routes[1].grad[:, :4] < 0).all())

    def test_matches_layerwise_reference_with_gradients(self):
        # Different token assignments within layers, not a loss per row/document.
        rng = torch.Generator().manual_seed(123)
        routes = tuple(torch.randn(32, 24, generator=rng).requires_grad_() for _ in range(12))
        actual, pooled = layer_balance(routes, compare=True)

        def reference(logits):
            prob = logits.softmax(-1)
            chosen = prob.topk(4).indices
            mass = torch.nn.functional.one_hot(chosen, 24).float().mean(0)
            return (mass * prob.mean(0)).sum() * 24

        expected = torch.stack([reference(row) for row in routes]).mean()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(pooled, reference(torch.cat(routes)))
        torch.testing.assert_close(torch.autograd.grad(actual, routes), torch.autograd.grad(expected, routes))
        fp32, _ = layer_balance([row.bfloat16() for row in routes])
        self.assertEqual(fp32.dtype, torch.float32)
        self.assertFalse(pooled.requires_grad)

    def test_equivalent_when_layers_agree(self):
        row = torch.arange(24.).expand(16, -1)
        local, pooled = layer_balance([row] * 12, compare=True)
        torch.testing.assert_close(local, pooled)

    def test_four_rows_keep_two_independent_two_row_losses(self):
        # Pooling all four rows would hide opposing expert preferences in the pairs.
        first = torch.tensor([1.] * 4 + [-1.] * 20).expand(32, -1)
        second = first.roll(4, dims=1)
        routes = (torch.cat((first, second)).requires_grad_(),) * 2
        together = layer_balance(routes)[0]
        expected = (layer_balance((routes[0][:32],))[0] + layer_balance((routes[0][32:],))[0]) / 2
        for local in (False, True):
            value = grouped_balance(routes, 2, local)
            self.assertGreater(value.item(), together.item())
            torch.testing.assert_close(value, expected)
            torch.testing.assert_close(torch.autograd.grad(value, routes[0])[0],
                                       torch.autograd.grad(expected, routes[0], retain_graph=True)[0])

    def test_fork_step_uses_local_gradient_only(self):
        class Opposite(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.row = torch.nn.Parameter(torch.tensor([1.] * 4 + [-1.] * 4))

            def forward(self, x, **kwargs):
                a = self.row.expand(x.numel(), -1)
                return SimpleNamespace(logits=torch.zeros(*x.shape, 8),
                                       aux_loss=4. + self.row.sum(), router_logits=(a, -a))

        model = Opposite()
        opt = torch.optim.SGD(model.parameters(), lr=0.)
        rec = train_step(model, opt, torch.zeros(3, 4, 8, dtype=torch.long), 17, layer_aux=True)
        self.assertEqual(rec["hf_pooled_aux"], 4.)
        self.assertAlmostEqual(rec["fp32_pooled_aux"], 4., places=5)
        self.assertAlmostEqual(rec["aux"], 8. / (1 + np.exp(-2.)), places=5)
        self.assertEqual(rec["lr"], lr(17))
        p = 1. / (1 + np.exp(-2.))
        grad = .01 * 2 * p * (1. - p)
        self.assertAlmostEqual(model.row.grad[0].item(), grad, places=7)
        self.assertAlmostEqual(model.row.grad[4].item(), -grad, places=7)


class ContinuationTest(unittest.TestCase):
    @patch("experiments.t1.subprocess.run")
    def test_managed_release_only_at_interior_save(self, run):
        with patch.dict(os.environ, {"T1_CHECK_RELEASE": ""}):
            self.assertFalse(check_release(6656, 8192))
        with patch.dict(os.environ, {"T1_CHECK_RELEASE": "/path with spaces/check"}):
            for step in (6400, 6912, 8192):
                self.assertFalse(check_release(step, 8192))
            run.assert_not_called()
            run.return_value = subprocess.CompletedProcess([], 0, stdout=b"upgrade")
            self.assertTrue(check_release(6656, 8192))
            run.assert_called_once_with(["/path with spaces/check", "6656"], stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, timeout=30, check=False)
            self.assertTrue(check_release(7168, 8192))

    @patch.dict(os.environ, {"T1_CHECK_RELEASE": "resolver"})
    @patch("experiments.t1.subprocess.run")
    def test_no_upgrade_on_check_failure_or_extra_output(self, run):
        for rc, out in ((1, b"upgrade"), (75, b"upgrade"), (0, b""), (0, b"keep"),
                        (0, b" upgrade"), (0, b"upgrade\nlog"), (0, b"upgrade\n")):
            run.return_value = subprocess.CompletedProcess([], rc, stdout=out)
            self.assertFalse(check_release(6656, 8192))
        for exc in (FileNotFoundError(), PermissionError(), subprocess.TimeoutExpired("resolver", 30)):
            run.side_effect = exc
            self.assertFalse(check_release(6656, 8192))

    def test_selected_router_survives_both_mixes_and_resume(self):
        for source, router in ((RECIPE, "pooled"), (LAYER_RECIPE, "layer")):
            for mix, rows in (("compass", ROWS), ("wiki16", WIKI_ROWS)):
                recipe, original = continuation_recipe({"recipe": source}, mix, 256, True)
                self.assertEqual(original, source)
                self.assertEqual(recipe["router"], router)
                self.assertEqual(recipe["rows"], rows)
                self.assertEqual(sum(rows.values()), 128)
                self.assertEqual(continuation_recipe({"recipe": recipe}, mix, 512, False),
                                 (recipe, recipe))
                with self.assertRaises(ValueError):
                    continuation_recipe({"recipe": recipe},
                                        "compass" if mix == "wiki16" else "wiki16", 512, False)

    def test_alert_only_and_long_schedule(self):
        self.assertFalse(abnormal_loss([5.] * 32, 5.7))
        self.assertTrue(abnormal_loss([5.] * 32, 6.5))
        self.assertLess(lr(257), lr(300))
        self.assertEqual(lr(300), lr(8192))


class StreamTest(unittest.TestCase):
    def test_direct_row_placement_and_digest_bytes(self):
        class Text:
            docs = {k: SimpleNamespace(order=range(HOLD + 2048)) for k in WIKI_ROWS}

            @staticmethod
            def read(name, start, stop):
                base = list(WIKI_ROWS).index(name) * 1700 + 8
                return [np.full((641, 3058, 1, 1113)[i % 4], base + i, np.int32)
                        for i in range(start, stop)]

        for rows, held in ((ROWS, False), (WIKI_ROWS, False), (ROWS, True), ({"wiki": 8}, True)):
            original = Stream(Text(), held=held, rows=rows)
            direct = Stream(Text(), held=held, rows=rows)
            for step in (6145, 6146):
                pieces = [original.take(k, (8 if held else v) * LENGTH) for k, v in rows.items()]
                expected = np.concatenate(pieces, axis=1)
                if not held:
                    expected = expected[:, np.random.default_rng(SEED + step).permutation(128)]
                batch, cursor = direct.batch(step)
                self.assertTrue(batch.is_contiguous())
                self.assertEqual(cursor, original.cursor)
                with patch("experiments.t1.digest", side_effect=bytes):
                    self.assertEqual(batch_digest(batch), expected.tobytes())
                direct = Stream(Text(), held=held, cursor=cursor, rows=rows)

    def test_held_wiki_and_training_do_not_share_ranks(self):
        class Text:
            docs = {"wiki": SimpleNamespace(order=range(HOLD + 64))}

            @staticmethod
            def read(name, start, stop):
                return [np.full(1024, 8 + i, np.int32) for i in range(start, stop)]

        held = Stream(Text(), held=True, rows={"wiki": 8})
        x, _ = held.batch(0)
        self.assertEqual(x.shape, (3, 8, LENGTH))
        self.assertLess(int(x[0].max()), HOLD + 8)
        fresh = Stream(Text(), rows={"wiki": 16})
        self.assertEqual(fresh.take("wiki", LENGTH)[0, 0, 0], HOLD + 8)

    def test_resume_inside_document_after_prefetch(self):
        long_doc = np.arange(8, 8 + LENGTH + 3, dtype=np.int32)
        short_doc = np.array([12, 13, 14], dtype=np.int32)

        class Text:
            docs = {"fineweb": SimpleNamespace(order=range(HOLD + 1024))}

            def read(self, name, start, stop):
                return [long_doc if i == HOLD else short_doc for i in range(start, stop)]

        s = Stream(Text())
        first = s.take("fineweb", LENGTH)
        self.assertEqual(first[1, 0, -1], long_doc[LENGTH])
        frozen = {k: list(v) for k, v in s.cursor.items()}
        next_part = s.take("fineweb", LENGTH)
        np.testing.assert_array_equal(next_part[1, 0, :6], [long_doc[-2], long_doc[-1], 1, 13, 14, 1])
        np.testing.assert_array_equal(next_part[2, 0, :6], [0, 1, 2, 0, 1, 2])
        restored = Stream(Text(), cursor=frozen)
        np.testing.assert_array_equal(restored.take("fineweb", LENGTH), next_part)
        self.assertEqual(s.cursor, restored.cursor)


if __name__ == "__main__":
    unittest.main()
