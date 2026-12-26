"""CPU contract tests for the chat study. No trainer steps or scorer calls."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("KERAS_BACKEND", "torch")
from n1stack.graph import GEOMETRY, arm_of, read, render
from training import chat, chat_data, chat_publish
from training.chat_data import ANSWER, LF, QUESTION, HELD_SHA, mask_row


def planes(tokens):
    data = np.zeros((5, 512), dtype=np.int16)
    x, y, seg, pos, weight = data
    x[:len(tokens)] = tokens
    y[:-1] = x[1:]
    seg.fill(-1)
    weight.fill(23)
    doc, start = 0, 0
    for i, t in enumerate(tokens):
        if t == 0:
            doc, start = doc + 1, i + 1
        else:
            seg[i], pos[i] = doc, i-start
    return data


class MaskTests(unittest.TestCase):
    def test_multi_turn_next_doc_and_eos(self):
        turn = QUESTION + [10] + ANSWER + [11, 12]
        row = planes(turn + [LF] + turn + [0] + turn)
        self.assertEqual(mask_row(row, False), 3)
        self.assertEqual(row[1, row[4] > 0].tolist(), [11, 12, LF, 11, 12, 0, 11, 12, 0])
        self.assertEqual(row[4].sum(), 9)

    def test_multiline_reply_preserves_turn_masks(self):
        question = QUESTION + [10, LF, 12] + ANSWER
        reply = [11, LF, 12] + ANSWER + [14]
        row = planes(question + reply + [LF] + question + [15])
        self.assertEqual(mask_row(row, False), 2)
        self.assertEqual(row[1, row[4] > 0].tolist(), reply + [LF, 15, 0])

    def test_multiline_reply_still_rejects_unanswered_turn(self):
        row = planes(QUESTION + [10] + ANSWER + [11, LF, 12, LF] + QUESTION + [15])
        with self.assertRaisesRegex(ValueError, "Missing Answer"):
            mask_row(row, False)

    def test_pack_counts_quoted_markers_separately(self):
        row = planes(QUESTION + [10] + ANSWER + [11] + ANSWER + [12])
        manifest = dict(rows=65, identity=dict(rows=42, showings=50),
                        answer_weight=dict(turns=130))

        def read():
            with patch.object(Path, "read_bytes", return_value=json.dumps(manifest).encode()), \
                 patch.object(chat_data, "file_digest", return_value="digest"), \
                 patch.object(np, "load", side_effect=[np.stack([row]*65), np.zeros(65, dtype=int)]):
                return chat_data.read_pack(Path("."), "full")

        _, facts = read()
        self.assertEqual(facts["turns"], 65)
        self.assertEqual(facts["packed_answer_markers"], 130)
        self.assertEqual(facts["stream_stops"], 65)
        manifest["answer_weight"]["turns"] += 1
        with self.assertRaisesRegex(ValueError, "Answer marker count"):
            read()

    def test_statements_and_old_style(self):
        row = planes([1, 2, 0, 3, 4])
        mask_row(row, True)
        self.assertEqual(row[1, row[4] > 0].tolist(), [2, 0, 4, 0])
        with self.assertRaisesRegex(ValueError, "Question"):
            mask_row(row, False)

    def test_pack_identity_and_final_partial_batch(self):
        manifest = dict(rows=65, identity=dict(rows=42, showings=50), answer_weight=dict(turns=65))
        row = planes(QUESTION + [10] + ANSWER + [11])
        with patch.object(Path, "read_bytes", return_value=json.dumps(manifest).encode()), \
             patch.object(chat_data, "file_digest", return_value="digest"), \
             patch.object(np, "load", side_effect=[np.stack([row]*65), np.zeros(65, dtype=int)]):
            rows, facts = chat_data.read_pack(Path("."), "full")
        self.assertEqual(facts["targets"], 130)
        self.assertEqual(len(rows), 128)
        self.assertTrue((rows[65:, 2] == -1).all())
        self.assertEqual(rows[65:, 4].sum(), 0)
        manifest["identity"]["showings"] = 100
        with patch.object(Path, "read_bytes", return_value=json.dumps(manifest).encode()):
            with self.assertRaisesRegex(ValueError, "4200"):
                chat_data.read_pack(Path("."), "full")


def study(**kw):
    return chat.Study(**dict(dict(parent_arm="arm", parent_stage="parent", pack="pack",
                                 panel="held/items.json", control_run_id="a"*32,
                                 lr=0.00016, mode="rehearsal"), **kw))


class StudyTests(unittest.TestCase):
    def test_no_commands_or_zero_rate(self):
        with self.assertRaises(TypeError):
            study(command="other")
        with self.assertRaises(ValueError):
            study(lr=0)

    def test_fresh_identity(self):
        parent = dict(run_id="base", binding_sha="binding", resolved=dict(
            commit="base", model={}, execution={}, seed=73, lineage={"old": 1},
            optimizer={"name": "muon", "lr_final": 0}, data={"splice": {}},
            env=dict(T64_EXPERTS="128", T64_TOPK="16", T64_EXPERT_HIDDEN="128",
                     T64_SHARED_FFN="192", T64_HYBRID_SHARED="64", T64_CONTEXT="512",
                     T64_GLOBAL_ROWS="64", T64_MICRO_ROWS="32")))
        receipt = dict(run_id="base", binding_sha="binding", step=490000, export_sha256="b"*64)
        graph, r = chat.recipe(study(), parent, receipt, dict(manifest_sha="m"), 1, HELD_SHA)
        self.assertEqual(arm_of(graph.decode()), "chat16")
        self.assertEqual(r["looks"], [1, 2])
        self.assertNotIn("lineage", r)
        self.assertNotIn("splice", r["data"])
        self.assertEqual(chat.fit.learning_schedule(None, r)["lr_decay_style"], "constant")
        self.assertEqual(r["role"], "diagnostic")
        self.assertEqual(r["continuation"]["parent_step"], 490000)
        for step in (229376, 335872):
            pinned = study(parent_step=step, parent_export_sha256="b"*64)
            _, resolved = chat.recipe(pinned, parent, dict(receipt, step=step),
                                      dict(manifest_sha="m"), 1, HELD_SHA)
            self.assertEqual(resolved["seed"], 73)
            self.assertEqual(resolved["optimizer"]["lr"], 0.00016)
            self.assertEqual(resolved["continuation"]["parent_step"], step)
            with self.assertRaisesRegex(ValueError, "Selected parent save changed"):
                chat.recipe(pinned, parent, dict(receipt, step=step, export_sha256="c"*64),
                            dict(manifest_sha="m"), 1, HELD_SHA)
        self.assertNotEqual(r["run_id"], chat.recipe(
            study(mode="full"), parent, receipt, dict(manifest_sha="m"), 1, HELD_SHA)[1]["run_id"])

    def test_chat_restart_uses_first_save_and_trace(self):
        root = Path("study")
        state = dict(run_id="id", step=1, lightning_ckpt="first.ckpt")
        saved = dict(run_id="id", step=2, export_sha256="export", mlflow_run_id="run",
                     panel_sha256=HELD_SHA)
        with patch.object(chat, "prepare", return_value=(Mock(run_id="id"), 1)), \
             patch.object(Path, "exists", return_value=False), \
             patch.object(Path, "read_bytes", return_value=json.dumps(state).encode()), \
             patch.object(chat, "bind_trace") as bind, patch.object(chat, "atomic_json"), \
             patch.object(chat, "file_digest", return_value="export"), \
             patch.object(chat.fit, "run", return_value=saved) as fit:
            chat.run(study(), root, 2)
        bind.assert_called_once_with(root / "pass2/steps.jsonl", root / "pass1/steps.jsonl", 1)
        args = fit.call_args.args[0]
        self.assertEqual((args.stop_after, args.resume), (2, Path("first.ckpt")))

    def test_panel_and_score_logger(self):
        digest = "b"*64
        answers = Path("answers")
        with self.assertRaises(ValueError):
            chat_publish.receipt_id(dict(export_sha256=digest, panel_sha256="other"))
        prompts = "104b80cd4d6cf56cce7c09111a00e484bf4f7ee07fde5e061d3cc9af3ad34b1b"
        with patch.object(Path, "read_text", return_value="score_log: answer_held -> run " + "a"*32 + " (linked)"), \
             patch.object(Path, "read_bytes", side_effect=[
                json.dumps(dict(checkpoint_sha256=digest, sha256="pack")).encode(),
                json.dumps({"genevery.txt": prompts, "pieces": 40}).encode()]), \
             patch.object(chat_publish, "file_digest", side_effect=["pack", HELD_SHA, prompts]), \
             patch.object(chat_publish, "atomic_json"), patch.object(chat_publish.subprocess, "run") as call:
            chat_publish.score(dict(export_sha256=digest), Path("model.npz"), answers, Path("held.json"))
        self.assertEqual(call.call_args.args[0][1], "answers/long.sh")
        self.assertEqual(call.call_args.kwargs["env"]["NAME"], "held")
        self.assertTrue(call.call_args.kwargs["check"])


class GraphTests(unittest.TestCase):
    def test_chat_route_all_preserves_padding_and_live_counts(self):
        import torch
        from n1stack.blocks import Stage
        m = SimpleNamespace(EXPERTS=2, MOE_GAIN=1)
        m.histories = lambda segment, pos: (segment, pos, pos)
        core = SimpleNamespace(attention=None, router=None, up_shared=torch.ones(1, 1),
                               gate=None, up=None, down=None, shared=None)
        base = SimpleNamespace(qat=None, dense=[None, None], core=[core], wide=None,
                               gqa=True, attention_gain=[1]*3, ffn_gain=[1]*3, route_offset=[0])
        base.embedding = lambda ids: ids.unsqueeze(-1).float()
        base.dense_visit = lambda x, *args: x
        base.engram = lambda x, *args, **kw: x
        m.visit_region = lambda a, r, w, x, *args: (
            x, x, torch.tensor([[0], [1], [0]]), None, x, x)
        m.tail_region = lambda change, gain, shared, adapter, z16, x, keep: x + keep.view_as(x)
        def op(*args):
            return None, torch.tensor([2, 1])
        calls = read(render("chat16"))
        stem, first = [Stage(base, m, call, "chat16", op) for call in calls[:2]]
        ids = torch.tensor([[1, 0, 2]])
        values = stem(ids, torch.tensor([[0, -1, 1]]), ids)
        result, counts = first(*values)
        self.assertEqual(result.flatten().tolist(), [2, 0, 3])
        self.assertEqual(counts.tolist(), [2, 0])

    def test_round_trip_and_execute_shared_keras_layers(self):
        import torch
        from n1stack.bind import bind
        for arm in GEOMETRY:
            raw = render(arm)
            self.assertEqual(arm_of(raw), arm)
            self.assertEqual(len(read(raw)), 17)
            if not arm.startswith("chat"):
                continue
            n = GEOMETRY[arm][0]
            calls = []

            class Stub(torch.nn.Module):
                def __init__(self, base, site):
                    super().__init__()
                    self.base, self.site = base, site

                def forward(self, x, *other):
                    calls.append(self.site)
                    if self.site == -1:
                        return (x.float().unsqueeze(-1), x.flatten(), x.bool(), x.float(), x.float())
                    if self.site == 15:
                        return x, torch.stack(other[4:])
                    return x + 1, x.new_zeros(n, dtype=torch.int64)

            base = torch.nn.Linear(1, 1)
            net = bind(raw, {i: Stub(base, i) for i in range(-1, 16)})
            ids = torch.zeros((1, 2), dtype=torch.long)
            output, counts = net(ids, ids, ids)
            self.assertEqual(calls, list(range(-1, 16)))
            self.assertTrue(torch.all(output == 15))
            self.assertEqual(tuple(counts.shape), (15, n))


def test_partial_everyday_reuses_only_this_run(tmp_path, monkeypatch):
    answers = tmp_path / "answers"
    folder = answers / "long"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"genevery.txt": "hash", "pieces": 40}))
    monkeypatch.setenv("FIXED_HELD", "1")
    monkeypatch.setenv("ANSWERS_RUN_ID", "wrong")
    monkeypatch.setenv("NAME", "held")
    with patch.object(chat_publish, "console_digests", return_value=("abc", "def")), \
            patch.object(chat_publish, "file_digest", return_value="hash"), \
            patch.object(chat_publish.subprocess, "run", side_effect=InterruptedError) as run:
        with unittest.TestCase().assertRaises(InterruptedError):
            chat_publish.score_everyday({"mlflow_run_id": "correct"}, tmp_path / "model.npz",
                                        answers, tmp_path / "out")
        env = run.call_args.kwargs["env"]
        assert env["ANSWERS_RUN_ID"] == "correct"
        assert "NAME" not in env and "FIXED_HELD" not in env
