"""Verified, per-stage rolling recovery for the sustained native CE study.

The wrapper controls retries. Its parent checkpoint/path and the published
terminal checkpoint stay immutable. A new local recovery point is committed
only after its checkpoint and trace are durable. No model export is involved.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .identity import atomic_json, sha256_file
from .trace import digest as trace_digest, local_start


def check(ok, message):
    if not ok:
        raise RuntimeError("stage recovery: " + message)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_checkpoint_n1(path):
    """Load only the embedded N1 record needed to verify a recovery checkpoint."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required to reconstruct a recovery marker") from exc
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("n1"), dict):
        raise RuntimeError("recovery checkpoint has no n1 record")
    return payload["n1"]


def quarantine_file(root, path):
    """Move an unverifiable/uncommitted file under root/quarantine/."""
    import shutil, time
    root = Path(root)
    path = Path(path)
    dest_dir = root / "quarantine"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{int(time.time())}-{os.getpid()}-{path.name}"
    n = 1
    while dest.exists():
        dest = dest_dir / f"{int(time.time())}-{os.getpid()}-{n}-{path.name}"
        n += 1
    try:
        os.replace(path, dest)
    except OSError:
        shutil.move(str(path), str(dest))
    return dest


def validate_terminal_receipt(out, *, step=None, run_id=None, resolved_sha=None,
                              data_digest=None):
    """Return the terminal receipt only if it and its published files verify."""
    out = Path(out)
    receipt_path = out / "receipt.json"
    if not receipt_path.is_file() or receipt_path.is_symlink():
        return None
    try:
        receipt = json.loads(receipt_path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(receipt, dict):
        return None
    if receipt.get("status") not in ("complete", "partial"):
        return None
    if step is not None and receipt.get("step") != step:
        return None
    for key, wanted in (("run_id", run_id), ("resolved_sha", resolved_sha),
                        ("data_digest", data_digest)):
        if wanted is not None and receipt.get(key) != wanted:
            return None
    ckpt = receipt.get("lightning_ckpt")
    export = receipt.get("export")
    export_sha = receipt.get("export_sha256")
    if not isinstance(ckpt, str) or not Path(ckpt).is_file():
        return None
    if not isinstance(export, str) or not Path(export).is_file():
        return None
    if not isinstance(export_sha, str) or sha256_file(Path(export)) != export_sha:
        return None
    return receipt


def clean_partial_terminal(out):
    """Remove uncommitted/partial terminal artifacts so recovery can rerun."""
    out = Path(out)
    removed = []
    checkpoints = out / "checkpoints"
    if checkpoints.is_dir():
        for path in sorted(checkpoints.glob("*.ckpt")):
            if path.is_file() and not path.is_symlink():
                path.unlink()
                removed.append(str(path))
        for path in sorted(checkpoints.glob(".*.tmp")):
            if path.is_file() and not path.is_symlink():
                path.unlink()
                removed.append(str(path))
    export_dir = out / "export"
    if export_dir.is_dir():
        for path in [export_dir / "model.pt", export_dir / ".model.pt.tmp"]:
            if path.is_file() and not path.is_symlink():
                path.unlink()
                removed.append(str(path))
    receipt = out / "receipt.json"
    if receipt.exists() or receipt.is_symlink():
        if receipt.is_file() and not receipt.is_symlink():
            receipt.unlink()
            removed.append(str(receipt))
    for path in sorted(out.glob(".receipt.json.*.tmp")):
        if path.is_file() and not path.is_symlink():
            path.unlink()
            removed.append(str(path))
    return removed


def recover_terminal_publication(out, *, step, run_id=None, resolved_sha=None,
                                 data_digest=None):
    """Idempotent terminal publication helper.

    If a valid receipt and its checkpoint/export exist, return
    {"status": "published", "receipt": receipt}. Otherwise clean any partial
    terminal artifacts and return {"status": "clean", ...} so the stage can
    resume from its parent/recovery checkpoint and publish again.
    """
    receipt = validate_terminal_receipt(out, step=step, run_id=run_id,
                                        resolved_sha=resolved_sha,
                                        data_digest=data_digest)
    if receipt is not None:
        return {"status": "published", "receipt": receipt, "removed": []}
    removed = clean_partial_terminal(out)
    return {"status": "clean", "receipt": None, "removed": removed}


def declared_parent(path, lineage, step):
    """Resolve an explicitly declared, immutable checkpoint before Lightning loads it."""
    check(lineage is not None and lineage["parent_step"] == step, "undeclared pinned parent")
    check(path is not None, "missing pinned parent")
    path = Path(path).absolute()
    check(path == path.resolve() and path.is_file()
          and path.name == f"step-{step:08d}.ckpt", "invalid pinned parent path")
    digest = sha256_file(path)
    check(digest == lineage["parent_checkpoint_sha256"], "pinned parent checkpoint changed")
    return path, digest


class RollingRecovery:
    def __init__(self, output, resolved, stop, parent, *, pinned=False):
        looks = resolved["looks"]
        check(stop in looks, "unknown stop")
        start = ([0] + looks)[looks.index(stop)]
        # RECOVERY_ROOT puts the rolling recovery point on another disk (Optane); not a T64_ name, fit.py drops those.
        elsewhere = os.environ.get("RECOVERY_ROOT")
        self.root = (Path(elsewhere)/f"{resolved['run_id'][:12]}-train{stop}") if elsewhere else Path(output)/"recovery"
        self.marker = self.root/"active.json"
        self.trace = Path(output)/"steps.jsonl"
        self.every = resolved["execution"]["checkpoint_every"]
        self.rows = resolved["data"]["global_rows"]
        check(not self.root.is_symlink() and not self.marker.is_symlink(), "linked recovery")
        check(not self.trace.is_symlink(), "linked trace")
        check(local_start(self.trace) in (0, start), "trace parent step differs from stage start")
        check((parent is None) == (start == 0), "invalid predecessor")
        parent_hash = None
        self.pinned = resolved.get("lineage") if pinned else None
        if pinned:
            parent, parent_hash = declared_parent(parent, self.pinned, start)
        elif parent is not None:
            parent = Path(parent)
            expected = Path(output).parent/f"train{start}"/"checkpoints"/f"step-{start:08d}.ckpt"
            check(parent.absolute() == expected.absolute() == parent.resolve()
                  and parent.is_file(), "invalid parent path")
            parent_hash = sha256_file(parent)
        self.stage = dict(schema=1, run=resolved["run_id"], start=start, stop=stop, parent=parent_hash)
        self.active = self.loaded = None
        self.resume = parent
        if self.marker.exists():
            m = json.loads(self.marker.read_bytes())
            check(m["stage"] == self.stage, "different run, horizon or parent")
            self.validate(m["progress"],m["restart"])
            path = self.path(m)
            check(path.is_file() and not path.is_symlink() and sha256_file(path) == m["sha256"],
                  "checkpoint changed")
            check(trace_digest(self.trace,m["progress"][1]) == m["trace_sha256"], "trace changed")
            self.active = self.loaded = m
            self.resume = path
            self._cleanup_orphans(keep=path)
        else:
            self._reconstruct_or_quarantine()

    def _verify_unmarked(self, path):
        """Verify one checkpoint left without active.json; returns a record."""
        check(path.is_file() and not path.is_symlink(), "linked checkpoint")
        saved = read_checkpoint_n1(path)
        progress = saved.get("progress")
        check(isinstance(progress, list), "missing progress")
        restart = saved.get("recovery_parent")
        check(saved.get("recovery_stage") == self.stage, "wrong recovery stage")
        self.validate(progress, restart)
        trace_sha = trace_digest(self.trace, progress[1])
        return dict(stage=self.stage, progress=progress, restart=restart,
                    trace_sha256=trace_sha, sha256=sha256_file(path))

    def _reconstruct_or_quarantine(self):
        """Reconstruct active.json for exactly one verified checkpoint.

        Exactly one verified checkpoint with no marker is committed by writing
        active.json atomically. Invalid or ambiguous checkpoints are moved to
        recovery/quarantine/ and the stage resumes from its parent.
        """
        ckpts = []
        if self.root.exists():
            ckpts = sorted(p for p in self.root.glob("step-*.ckpt"))
        if not ckpts:
            for pending in sorted(self.root.glob("*.pending")) if self.root.exists() else []:
                quarantine_file(self.root, pending)
            return
        valid = []
        for path in ckpts:
            try:
                record = self._verify_unmarked(path)
                valid.append((path, record))
            except Exception:
                pass
        if len(valid) == 1:
            keep_path, record = valid[0]
            for path in ckpts:
                if path != keep_path:
                    quarantine_file(self.root, path)
            for pending in sorted(self.root.glob("*.pending")):
                quarantine_file(self.root, pending)
            atomic_json(self.marker, record)
            sync_dir(self.root)
            self.active = self.loaded = record
            self.resume = keep_path
            return
        for path in ckpts:
            quarantine_file(self.root, path)
        for pending in sorted(self.root.glob("*.pending")):
            quarantine_file(self.root, pending)

    def _cleanup_orphans(self, keep):
        """After validating active.json remove recovery step-* not named by it."""
        if not self.root.exists():
            return
        keep_name = Path(keep).name
        for path in sorted(self.root.glob("step-*.ckpt")):
            if path.name == keep_name:
                continue
            if path.is_symlink():
                path.unlink()
            elif path.is_file():
                path.unlink()
        for pending in sorted(self.root.glob("*.pending")):
            if pending.is_file() and not pending.is_symlink():
                pending.unlink()

    def path(self, record):
        return self.root/f"step-{record['progress'][1]:08d}.ckpt"

    def validate(self, progress, restart):
        check(len(progress) == 4 and all(type(v) is int and v >= 0 for v in progress),
              "invalid progress")
        cursor, step, live, supervised = progress
        check(self.stage["start"] < step < self.stage["stop"] and step % self.every == 0
              and cursor == step * self.rows and 0 < supervised <= live, "invalid step")
        if self.stage["start"]:
            check(restart is not None and restart["checkpoint_sha256"] == self.stage["parent"]
                  and restart["progress"][1] == self.stage["start"]
                  and restart["progress"][0] == self.rows * self.stage["start"]
                  and restart["next_batch_sha256"], "invalid restart ancestry")
        else:
            check(restart is None, "fresh stage has a predecessor")

    def verify_loaded(self, saved):
        if self.loaded:
            check(saved.get("recovery_stage") == self.stage and
                  saved["progress"] == self.loaded["progress"] and
                  saved.get("recovery_parent") == self.loaded["restart"], "checkpoint contents")
        elif self.pinned:
            identity = saved["identity"]
            check(identity["run_id"] == self.pinned["parent_run_id"]
                  and identity["resolved_sha"] == self.pinned["parent_resolved_sha"]
                  and identity["trainer_commit"] == self.pinned["parent_trainer_commit"]
                  and saved["progress"][1] == self.stage["start"]
                  and saved["progress"][0] == self.stage["start"] * self.rows,
                  "wrong pinned milestone")
            parent_stage = saved.get("recovery_stage")
            if parent_stage is not None:
                check(parent_stage["run"] == identity["run_id"]
                      and parent_stage["start"] < self.stage["start"] < parent_stage["stop"],
                      "wrong pinned rolling checkpoint")
        else:
            check("recovery_stage" not in saved and saved["progress"][1] == self.stage["start"],
                  "wrong milestone")

    def retire(self):
        """The stage's receipt is published: drop its recovery point so stages do not pile up."""
        if self.active is None:
            return
        path = self.path(self.active)
        self.marker.unlink()
        path.unlink()
        sync_dir(self.root)
        self.active = None

    def save(self, save_checkpoint, progress, restart, zero=True, barrier=None):
        if not zero:
            # Collective checkpoint call; rank 0 alone owns the files and the commit record.
            save_checkpoint(self.root/f"step-{progress[1]:08d}.pending")
            barrier()
            return
        self.validate(progress,restart)
        check(self.active is None or self.active["progress"][1] < progress[1], "non-advancing")
        self.root.mkdir(parents=True, exist_ok=True)
        check(not self.root.is_symlink() and not self.marker.is_symlink(), "linked recovery")
        record = dict(stage=self.stage,progress=progress,restart=restart,
                      trace_sha256=trace_digest(self.trace,progress[1],saving=True))
        final = self.path(record)
        tmp = final.with_suffix(".pending")
        check(not final.is_symlink() and not tmp.is_symlink(), "linked file")
        # A crash before marker publication may leave a later, uncommitted
        # checkpoint. Only the named, digest-verified checkpoint is resumable.
        save_checkpoint(tmp)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        record["sha256"] = sha256_file(tmp)
        os.replace(tmp,final)
        sync_dir(self.root)
        atomic_json(self.marker,record)
        sync_dir(self.root)
        sync_dir(self.root.parent)
        print(json.dumps(dict(event="recovery_saved", step=progress[1], path=str(final))), flush=True)
        old, self.active = self.active, record
        if old is not None:
            previous = self.path(old)
            check(not previous.is_symlink() and previous != final, "unsafe rotation")
            previous.unlink()
            sync_dir(self.root)
        if barrier is not None:
            barrier()
