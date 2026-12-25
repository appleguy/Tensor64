"""The chat publisher uses one shared checkpoint and output pair."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from training import chat_publish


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
