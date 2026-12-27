"""The chat publisher uses one shared checkpoint and output pair."""
import os
import json
import shlex
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from training import chat_publish, finish_chat


def test_pack_shared_files():
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        root = Path(directory).resolve()
        shared = root / "shared"
        model = shared / "compare/main/export/model.pt"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"small fixture")
        digest = chat_publish.file_digest(model)
        destination = root / "model.npz"

        def remote(command, **kwargs):
            assert command[0] == "fleet-ssh"
            output = shared / "compare/main/model.npz"
            output.write_bytes(b"packed fixture")
            Path(str(output) + ".json").write_text("{}")

        with patch.dict(os.environ, N1_SHARED_ROOT=str(shared), N1_PACK_HOME="/pack"), \
                patch.object(chat_publish, "file_digest", return_value=digest), \
                patch.object(chat_publish.subprocess, "run", side_effect=remote) as run:
            chat_publish.pack({"export_sha256": digest}, model, destination)
        assert run.call_count == 1
        assert destination.is_symlink()
        assert Path(str(destination) + ".json").is_symlink()
        assert destination.read_bytes() == b"packed fixture"
        # The operator can also run the DAG directly in the shared directory.
        direct = shared / "compare/main/model.npz"
        with patch.dict(os.environ, N1_SHARED_ROOT=str(shared), N1_PACK_HOME="/pack"), \
                patch.object(chat_publish, "file_digest", return_value=digest), \
                patch.object(chat_publish.subprocess, "run", side_effect=remote):
            chat_publish.pack({"export_sha256": digest}, model, direct)
        assert not direct.is_symlink()


def test_rejects_model_outside_shared_root():
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        root = Path(directory).resolve()
        shared = root / "shared"
        shared.mkdir()
        model = root / "model.pt"
        model.write_bytes(b"small fixture")
        with patch.dict(os.environ, N1_SHARED_ROOT=str(shared), N1_PACK_HOME="/pack"), \
                patch.object(chat_publish.subprocess, "run") as run:
            try:
                chat_publish.pack({"export_sha256": "a" * 64}, model, root / "model.npz")
            except ValueError as error:
                assert "shared score root" in str(error)
            else:
                raise AssertionError("nonshared model was accepted")
        run.assert_not_called()


def test_held_report_uses_shared_output_root():
    digest = "b" * 64
    run_id = "a" * 32
    prompts = "104b80cd4d6cf56cce7c09111a00e484bf4f7ee07fde5e061d3cc9af3ad34b1b"
    reads = [json.dumps({"checkpoint_sha256": digest, "sha256": "pack"}).encode(),
             json.dumps({"genevery.txt": prompts, "pieces": 40}).encode()]
    with patch.dict(os.environ, ANSWERS_OUTPUT_ROOT="/shared/scores"), \
            patch.object(Path, "read_text", return_value=f"score_log: answer_held -> run {run_id} (linked)"), \
            patch.object(Path, "read_bytes", side_effect=reads), \
            patch.object(chat_publish, "file_digest", side_effect=["pack", chat_publish.HELD_SHA, prompts]), \
            patch.object(chat_publish, "atomic_json") as write, \
            patch.object(chat_publish.subprocess, "run"):
        chat_publish.score({"export_sha256": digest}, Path("model.npz"), Path("answers"), Path("held.json"))
    assert write.call_args.args[1]["report"] == f"/shared/scores/chat-{digest[:20]}/held/report.md"


def test_everyday_reuses_shared_result():
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        root = Path(directory)
        answers = root / "answers"
        (answers / "long").mkdir(parents=True)
        (answers / "long/manifest.json").write_text(json.dumps({"genevery.txt": "hash", "pieces": 40}))
        folder = root / "scores/existing"
        (folder / "q98").mkdir(parents=True)
        (folder / "long").mkdir()
        (folder / "SUMMARY.md").touch()
        (folder / "q98/metrics.txt").write_text("plain.hits=2\n")
        (folder / "long/metrics.txt").write_text("everyday.hits=3\n")
        with patch.dict(os.environ, ANSWERS_OUTPUT_ROOT=str(root / "scores")), \
                patch.object(chat_publish, "console_digests", return_value=("model", "pack")), \
                patch.object(chat_publish, "file_digest", return_value="hash"), \
                patch.object(chat_publish, "linked_everyday", return_value=True), \
                patch.object(chat_publish, "atomic_json") as write, \
                patch.object(chat_publish.subprocess, "run") as run:
            chat_publish.score_everyday({"mlflow_run_id": "r"}, Path("model.npz"), answers, root / "out.json")
        run.assert_not_called()
        assert write.call_args.args[1]["summary"] == str(folder / "SUMMARY.md")


def test_chat_study_pack_uses_shared_inputs_and_output():
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        root = Path(directory).resolve()
        shared = root / "shared"
        shared.mkdir()
        inputs = [shared / name for name in ("known", "friday-known", "facts-a", "facts-b")]
        for item in inputs:
            item.touch()
        digest = "c" * 64
        winner = {"export_sha256": digest, "mlflow_run_id": "run"}
        known = shared / "known.json"
        finish_chat.atomic_json(known, dict(winner, inputs=list(map(str, inputs))))
        settings = {"pack": dict(source="/source", candidates="/candidates", scratch=str(shared / "pack-study"),
                                 python="/python", megatron="/pylib", rows=20, general=["smol"])}

        def remote(command, **kwargs):
            assert command[0] == "ssh"
            args = shlex.split(command[-1])
            assert Path(args[args.index("--knows") + 1]) == inputs[0]
            out = Path(args[args.index("--out") + 1])
            out.mkdir()
            for name in finish_chat.PACK_FILES:
                (out / name).touch()
            return SimpleNamespace(stdout="")

        destination = root / "pack"
        with patch.dict(os.environ, N1_SHARED_ROOT=str(shared)), \
                patch.object(finish_chat.subprocess, "run", side_effect=remote) as run:
            finish_chat.pack_study(winner, known, settings, destination)
        assert run.call_count == 1
        assert destination.is_symlink()
        assert all((destination / name).is_file() for name in finish_chat.PACK_FILES)
