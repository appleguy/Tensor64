"""Tiny local fixtures. Never launch a scorer or submit a job."""
from contextlib import chdir
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from training import finish_review as review
from training import finish_scores as scores
from training.chat_data import file_digest
from training.identity import atomic_json


class FinishReview(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.enterContext(chdir(temp.name))

    def test_actual_pack_uses_shared_score_root(self):
        key = dict(panel_sha256="panel", scorer_sha256="scorer", npz_sha256="npz")
        config = dict(panel="panel.json", answers="answers")
        with patch.dict(os.environ, ANSWERS_OUTPUT_ROOT="/shared/scores"), \
                patch.object(review, "console_parent"), \
                patch.object(review, "answer_key", return_value=key), \
                patch.object(review, "reader", return_value=key) as reader, \
                patch.object(review, "atomic_json"):
            review.score_answers(config, "main", Path("review/main"))
        self.assertEqual(reader.call_args.args[3], Path("/shared/scores/actual-pack/main/panel/scorer/npz/score.json"))

    def test_reject_changed_parent_or_pack(self):
        recipe = Path("facts/resolved.json")
        atomic_json(recipe, dict(run_id="r", data=dict(splice=dict(overlay_sha256="a" * 64))))
        atomic_json(Path("facts/receipt.json"), dict(
            step=490000, export_sha256="b" * 64, run_id="r", resolved_sha=file_digest(recipe)))
        identity = scores.parent("facts", Path("facts"), recipe)
        atomic_json(Path("panel.json"), dict(pack_sha256="c" * 64))
        with self.assertRaisesRegex(ValueError, "Question panel"):
            review.answer_key(dict(panel="panel.json"), identity)
        recipe.write_text(recipe.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "recipe"):
            scores.parent("facts", Path("facts"), recipe)

    def test_doc128_pair_requires_same_windows_and_masks(self):
        inputs = {}

        def write(arm, windows, targets, eos):
            path = Path("review", arm, "doc128.npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, window_sha=windows, targets=targets, eos_targets=np.ones(8192),
                                nll=np.full(8192, 3.0), eos_nll=np.full(8192, eos))
            inputs[arm] = dict(npz_sha256=file_digest(path), pins={})

        windows, targets = np.arange(8192), np.full(8192, 3)
        write("main", windows, targets, 1.0)
        write("facts", windows, targets, 0.5)
        pair = review.doc_pair(inputs)
        self.assertEqual((pair["delta"], pair["paired_se"]), (0.25, 0))
        write("facts", windows[::-1], targets, 0.5)
        with self.assertRaisesRegex(ValueError, "window_sha"):
            review.doc_pair(inputs)
        write("facts", windows, targets + 1, 0.5)
        with self.assertRaisesRegex(ValueError, "targets"):
            review.doc_pair(inputs)

    def test_only_controlled_items_and_same_partner(self):
        def write_lines(name, records):
            Path(name).write_text("".join(json.dumps(r) + "\n" for r in records))

        row = dict(id="a", row=1, subject_id=1, answer="x", split="q_seen", relation="r")
        swap = dict(row, id="s", of="a", subject_id=2, row=2, split="q_seen_swap")
        write_lines("eval.jsonl", [row, swap, dict(row, id="unmatched")])
        write_lines("items.jsonl", [dict(id=k, readout="plain", hit=int(k == "a"), gold_loss=v)
                                  for k, v in (("a", 1), ("s", 3), ("unmatched", 0))])
        obs = scores.controlled_rows(Path.cwd(), Path.cwd())
        self.assertEqual(obs["unpaired"], 1)
        self.assertEqual(obs["rows"]["a"]["loss_gain"], 2)
        facts = dict(rows={"a": dict(obs["rows"]["a"], hit=0)})
        pair = dict(main=dict(obs, pins={}), facts=facts)
        self.assertEqual(review.trial_pair(pair)["splits"]["q_seen"]["delta_pp"], -100)
        facts["rows"]["a"]["partner"] = 3
        with self.assertRaisesRegex(ValueError, "partner"):
            review.trial_pair(pair)

    def test_retry_after_logger_failure_reuses_document_result(self):
        model = Path("save/export/model.pt")
        model.parent.mkdir(parents=True)
        model.touch()
        source = Path("code/work/trainer_core/l1/model.py")
        source.parent.mkdir(parents=True)
        source.touch()
        recipe = Path("arm/resolved.json")
        atomic_json(recipe, dict(run_id="r", data=dict(splice=dict(overlay_sha256="a" * 64)),
                                 env=dict(T64_COMPILE_ATTN="1", T64_CONTEXT="512")))
        atomic_json(Path("save/receipt.json"), dict(
            step=490000, export_sha256=file_digest(model), run_id="r", resolved_sha=file_digest(recipe)))
        config = dict(score_python="python", doc_scorer=str(source), windows=str(model))

        def fake_score(command, env, **kwargs):
            self.assertNotIn("T64_COMPILE_ATTN", env)
            meta = dict(scorer=file_digest(source), model_py=file_digest(source), width=128,
                        ckpt_sha256=file_digest(model), set_sha256=file_digest(model), env={"T64_CONTEXT": "128"})
            np.savez(command[-2], meta=json.dumps(meta))

        args = (config, "main", "doc128", dict(run=".", save="save"), Path("review/main/doc128.json"))
        with patch.object(scores, "linked_score", side_effect=[RuntimeError("offline"), "a" * 32]) as log, \
             patch.object(scores, "subprocess") as process:
            process.run.side_effect = fake_score
            with self.assertRaisesRegex(RuntimeError, "offline"):
                scores.score_parent(*args)
            scores.score_parent(*args)
            scores.score_parent(*args)
            self.assertEqual(process.run.call_count, 1)
            self.assertEqual(log.call_count, 2)
            receipt = json.loads(args[-1].read_text())
            self.assertEqual(receipt["export_sha256"], file_digest(model))
            self.assertNotIn("ckpt_sha256", receipt["pins"])
