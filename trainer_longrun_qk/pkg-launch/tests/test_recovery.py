"""M2 crash-window tests: recovery marker reconstruction and terminal publication."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from training import recovery as R

torch = pytest.importorskip("torch")


def _resolved(stop: int, looks=(8,), every=2, rows=2):
    return {"looks": list(looks), "run_id": "r" * 64,
            "execution": {"checkpoint_every": every},
            "data": {"global_rows": rows}}


def _write_trace(out: Path, upto: int):
    path = out / "steps.jsonl"
    path.write_text("".join(json.dumps({"step": i}) + "\n" for i in range(1, upto + 1)))


def _append_trace(out: Path, start: int, stop: int):
    path = out / "steps.jsonl"
    with path.open("a") as f:
        for i in range(start, stop + 1):
            f.write(json.dumps({"step": i}) + "\n")


def _ckpt_payload(stage, progress, restart=None):
    return {"n1": {"progress": progress, "recovery_stage": stage,
                   "recovery_parent": restart, "identity": {"x": 1},
                   "next_batch": "0" * 64}}


def _save(rec, stage, progress, restart=None, trace_steps=None):
    if trace_steps is not None:
        _write_trace(rec.root.parent, trace_steps)

    def save_cb(path):
        torch.save(_ckpt_payload(stage, progress, restart), path)
    rec.save(save_cb, progress, restart)


def test_recovery_reconstructs_marker_for_one_verified_checkpoint(tmp_path):
    out = tmp_path / "run" / "train8"
    out.mkdir(parents=True)
    _write_trace(out, 2)
    resolved = _resolved(8)
    rec = R.RollingRecovery(out, resolved, 8, None)
    step2 = [4, 2, 1, 1]
    _save(rec, rec.stage, step2)
    assert rec.marker.exists() and rec.active["progress"] == step2
    rec_reload = R.RollingRecovery(out, resolved, 8, None)
    assert rec_reload.resume.name == "step-00000002.ckpt"
    assert rec_reload.loaded["progress"] == step2
    assert rec_reload.loaded["sha256"] == R.sha256_file(rec_reload.resume)

    # Separate stage: checkpoint exists but active.json was never published
    # (crash between os.replace(final) and atomic_json(marker)).
    out2 = tmp_path / "run2" / "train8"
    out2.mkdir(parents=True)
    _write_trace(out2, 2)
    rec_empty = R.RollingRecovery(out2, resolved, 8, None)
    ckpt = out2 / "recovery" / "step-00000002.ckpt"
    ckpt.parent.mkdir(parents=True)
    torch.save(_ckpt_payload(rec_empty.stage, step2), ckpt)
    rec2 = R.RollingRecovery(out2, resolved, 8, None)
    assert rec2.marker.exists()
    assert rec2.loaded["progress"] == step2
    assert rec2.resume == ckpt
    assert rec2.loaded["sha256"] == R.sha256_file(ckpt)
    assert rec2.loaded["trace_sha256"] == R.trace_digest(out2 / "steps.jsonl", 2)
    # Loading the reconstructed marker is stable/idempotent.
    rec3 = R.RollingRecovery(out2, resolved, 8, None)
    assert rec3.loaded == rec2.loaded


def test_recovery_quarantines_invalid_or_ambiguous_unmarked_checkpoints(tmp_path):
    resolved = _resolved(8)
    # Corrupt/invalid checkpoint without marker is quarantined, not fatal.
    out = tmp_path / "bad" / "train8"
    out.mkdir(parents=True)
    _write_trace(out, 2)
    rec0 = R.RollingRecovery(out, resolved, 8, None)
    ckpt = out / "recovery" / "step-00000002.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"corrupt")
    rec = R.RollingRecovery(out, resolved, 8, None)
    assert rec.active is None and rec.resume is None
    assert not ckpt.exists()
    assert any((out / "recovery" / "quarantine").glob("*step-00000002.ckpt"))
    assert not rec.marker.exists()

    # Wrong embedded progress is also quarantined.
    out_bad = tmp_path / "badprogress" / "train8"
    out_bad.mkdir(parents=True)
    _write_trace(out_bad, 2)
    rec_b = R.RollingRecovery(out_bad, resolved, 8, None)
    ckpt_b = out_bad / "recovery" / "step-00000002.ckpt"
    ckpt_b.parent.mkdir(parents=True)
    torch.save(_ckpt_payload(rec_b.stage, [8, 4, 1, 1]), ckpt_b)
    rec_b2 = R.RollingRecovery(out_bad, resolved, 8, None)
    assert rec_b2.active is None and rec_b2.resume is None
    assert not ckpt_b.exists()

    # Two verified checkpoints with no marker are ambiguous -> quarantine both.
    out2 = tmp_path / "ambiguous" / "train8"
    out2.mkdir(parents=True)
    _write_trace(out2, 4)
    rec_a = R.RollingRecovery(out2, resolved, 8, None)
    path2 = out2 / "recovery" / "step-00000002.ckpt"
    path4 = out2 / "recovery" / "step-00000004.ckpt"
    path2.parent.mkdir(parents=True)
    torch.save(_ckpt_payload(rec_a.stage, [4, 2, 1, 1]), path2)
    torch.save(_ckpt_payload(rec_a.stage, [8, 4, 1, 1]), path4)
    rec_amb = R.RollingRecovery(out2, resolved, 8, None)
    assert rec_amb.active is None and rec_amb.resume is None
    assert not path2.exists() and not path4.exists()
    assert len(list((out2 / "recovery" / "quarantine").glob("*.ckpt"))) == 2
    assert not rec_amb.marker.exists()


def test_recovery_removes_orphan_checkpoints_not_named_by_active(tmp_path):
    out = tmp_path / "run" / "train8"
    out.mkdir(parents=True)
    resolved = _resolved(8)
    rec = R.RollingRecovery(out, resolved, 8, None)
    _save(rec, rec.stage, [4, 2, 1, 1], trace_steps=2)
    _append_trace(out, 3, 4)
    _save(rec, rec.stage, [8, 4, 1, 1])
    # Normal publication rotates step2 away and active names step4.
    rec_loaded = R.RollingRecovery(out, resolved, 8, None)
    assert rec_loaded.loaded["progress"] == [8, 4, 1, 1]
    ckpt4 = out / "recovery" / "step-00000004.ckpt"
    assert ckpt4.is_file()
    assert not (out / "recovery" / "step-00000002.ckpt").exists()
    # Simulate crash after marker publish and before previous.unlink():
    # restore an extra old checkpoint not named by active.json.
    orphan = out / "recovery" / "step-00000002.ckpt"
    torch.save(_ckpt_payload(rec.stage, [4, 2, 1, 1]), orphan)
    pending = out / "recovery" / "step-00000006.pending"
    pending.write_bytes(b"pending")
    rec2 = R.RollingRecovery(out, resolved, 8, None)
    assert rec2.active["progress"] == [8, 4, 1, 1]
    assert rec2.resume == ckpt4
    assert not orphan.exists() and not pending.exists()
    assert ckpt4.exists()


def test_terminal_publication_is_idempotent_and_cleans_partial_windows(tmp_path):
    out = tmp_path / "out"
    (out / "checkpoints").mkdir(parents=True)
    (out / "export").mkdir()
    ckpt = out / "checkpoints" / "step-00000008.ckpt"
    ckpt.write_bytes(b"terminal-checkpoint")
    export = out / "export" / "model.pt"
    export.write_bytes(b"terminal-export")
    export_sha = hashlib.sha256(export.read_bytes()).hexdigest()
    receipt = {
        "status": "complete", "step": 8, "updates": 8, "run_id": "1" * 64,
        "resolved_sha": "2" * 64, "data_digest": "3" * 64,
        "lightning_ckpt": str(ckpt), "export": str(export),
        "export_sha256": export_sha,
    }
    (out / "receipt.json").write_text(json.dumps(receipt) + "\n")
    first = R.recover_terminal_publication(
        out, step=8, run_id="1" * 64, resolved_sha="2" * 64, data_digest="3" * 64)
    assert first["status"] == "published" and first["receipt"] == receipt
    before = {p: p.read_bytes() for p in (ckpt, export, out / "receipt.json")}
    second = R.recover_terminal_publication(
        out, step=8, run_id="1" * 64, resolved_sha="2" * 64, data_digest="3" * 64)
    assert second["status"] == "published" and second["receipt"] == receipt
    assert {p: p.read_bytes() for p in before} == before

    # Crash after terminal checkpoint but before receipt: clean and rerun.
    out1 = tmp_path / "ckpt_only"
    (out1 / "checkpoints").mkdir(parents=True)
    c1 = out1 / "checkpoints" / "step-00000008.ckpt"
    c1.write_bytes(b"partial")
    r1 = R.recover_terminal_publication(out1, step=8)
    assert r1["status"] == "clean" and not c1.exists()
    assert not (out1 / "receipt.json").exists()

    # Crash after checkpoint + export (and a tmp export) before receipt.
    out2 = tmp_path / "ckpt_export"
    (out2 / "checkpoints").mkdir(parents=True)
    (out2 / "export").mkdir()
    c2 = out2 / "checkpoints" / "step-00000008.ckpt"
    e2 = out2 / "export" / "model.pt"
    tmp2 = out2 / "export" / ".model.pt.tmp"
    for p in (c2, e2, tmp2):
        p.write_bytes(b"partial")
    r2 = R.recover_terminal_publication(out2, step=8)
    assert r2["status"] == "clean"
    assert not any(p.exists() for p in (c2, e2, tmp2))

    # Receipt whose export hash does not verify is cleaned as partial.
    out3 = tmp_path / "bad_receipt"
    (out3 / "checkpoints").mkdir(parents=True)
    (out3 / "export").mkdir()
    c3 = out3 / "checkpoints" / "step-00000008.ckpt"
    e3 = out3 / "export" / "model.pt"
    c3.write_bytes(b"partial")
    e3.write_bytes(b"changed-export")
    bad = dict(receipt, lightning_ckpt=str(c3), export=str(e3),
               export_sha256=export_sha)
    (out3 / "receipt.json").write_text(json.dumps(bad) + "\n")
    r3 = R.recover_terminal_publication(out3, step=8)
    assert r3["status"] == "clean"
    assert not (out3 / "receipt.json").exists()
    assert not c3.exists() and not e3.exists()
