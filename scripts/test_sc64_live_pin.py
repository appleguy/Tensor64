"""Pin at session start: one repo guard per process, helpers from session-start copies (no console needed)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sc64_live as live  # noqa: E402


def test_guard_runs_once_then_pins(monkeypatch, tmp_path):
    calls = []
    real = subprocess.run

    def fake(argv, *a, **k):
        if argv[:1] == ["zsh"]:
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 0, "ok: guard\n", "")
        return real(argv, *a, **k)

    monkeypatch.setattr(live.subprocess, "run", fake)
    live.repin()
    live.guard(); live.guard(); live.guard_repo_path(live.ROOT / "x")
    assert len(calls) == 1
    copy = live.pinned_helper(live.EXTRACTOR, tmp_path)
    assert copy.read_bytes() == live.EXTRACTOR.read_bytes() and copy.parent == tmp_path / "pinned"
    rec = live.pin_record()
    assert rec["commit"] == real(["git", "rev-parse", "HEAD"], cwd=live.ROOT, text=True, capture_output=True).stdout.strip()
    assert rec["guard"] == "ok: guard" and "benchmarks/n64/extract_hardware_telemetry.py" in rec["helpers_sha256"]
    assert rec["modules"]["scripts/sc64_live.py"] == {"matches_pinned_commit": True, "loaded_after_pin": False}
    live.repin(); live.guard()
    assert len(calls) == 2
    live.repin()


def test_guard_failure_raises_and_shows_reason(monkeypatch, capsys):
    def fake(argv, *a, **k):
        if argv[:1] == ["zsh"]:
            raise subprocess.CalledProcessError(1, argv, output="", stderr="error: isolated worktree has tracked source changes\n")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(live.subprocess, "run", fake)
    live.repin()
    try:
        live.guard()
    except subprocess.CalledProcessError:
        pass
    else:
        raise AssertionError("guard failure must raise")
    assert "tracked source changes" in capsys.readouterr().err
    assert live._PIN is None


def test_module_loaded_after_pin_that_differs_is_drift(monkeypatch):
    real = subprocess.run

    def fake(argv, *a, **k):
        if argv[:1] == ["zsh"]:
            return subprocess.CompletedProcess(argv, 0, "ok\n", "")
        if argv[:3] == ["git", "diff", "--quiet"] and argv[-1] == "scripts/late_module.py":
            return subprocess.CompletedProcess(argv, 1, "", "")
        if argv[:3] == ["git", "ls-files", "--error-unmatch"] and argv[-1] == "scripts/untracked_module.py":
            return subprocess.CompletedProcess(argv, 1, "", "")
        if argv[:3] == ["git", "ls-files", "--error-unmatch"] and argv[-1] == "scripts/late_module.py":
            return subprocess.CompletedProcess(argv, 0, "", "")
        return real(argv, *a, **k)

    monkeypatch.setattr(live.subprocess, "run", fake)
    live.repin(); live.guard()
    mods = dict(live._repo_modules(), **{"scripts/late_module.py": "late", "scripts/untracked_module.py": "untracked"})
    monkeypatch.setattr(live, "_repo_modules", lambda: mods)
    rec = live.pin_record()
    assert rec["modules"]["scripts/late_module.py"] == {"matches_pinned_commit": False, "loaded_after_pin": True}
    assert rec["modules"]["scripts/untracked_module.py"]["matches_pinned_commit"] is False
    assert rec["modules"]["scripts/sc64_live.py"]["matches_pinned_commit"] is True and rec["all_modules_match"] is False
    live.repin()
