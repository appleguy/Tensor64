"""HOST: failure ordering at the immutable prediction boundary."""
import pytest
from . import score_stopwatch as s


def test_modified_prediction_fails_before_capture_access(tmp_path, monkeypatch):
    relative = "freeze.json"
    (tmp_path / relative).write_bytes(b"edited")
    monkeypatch.setattr(s, "ROOT", tmp_path)
    monkeypatch.setattr(s.subprocess, "check_output", lambda *a, **k: b"committed")
    with pytest.raises(ValueError, match="frozen bytes changed"):
        s.committed_bytes(relative)


def test_frozen_model_provenance_uses_archived_code_not_changed_worktree(tmp_path, monkeypatch):
    (tmp_path / "model.py").write_text("later model revision")
    monkeypatch.setattr(s, "ROOT", tmp_path)
    monkeypatch.setattr(s.subprocess, "check_output", lambda *a, **k: b"frozen model")
    assert s.model_snapshot("model.py") == b"frozen model"
