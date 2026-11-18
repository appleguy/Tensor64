#!/usr/bin/env python3
"""Tensor64 storage retention and quarantine tool.

Policy:
- Keep final.pt, best*, the 2 newest step checkpoints of each run, and every non-checkpoint file.
- Other checkpoints of a run with no writes for 3 days move to .quarantine/<YYYY-MM-DD>/ on the
  same subvolume (atomic rename, not copy) and are deleted after 7 days.
- Reproducible build intermediates whose build has finished follow the same quarantine.
- Text is never deleted, only compressed.
- A run dir holding a KEEP file is skipped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

CHECKPOINT_EXTS = {".pt", ".pth", ".ckpt", ".safetensors"}
TEXT_EXTS = {
    ".txt", ".log", ".err", ".md", ".json", ".jsonl", ".tsv", ".csv",
    ".yml", ".yaml", ".toml", ".py", ".sh", ".zsh", ".ps1", ".cmd",
}
BUILD_DONE_MARKERS = {"DONE", ".done", "BUILD_COMPLETE", "SHA256SUMS", "receipt.json", "MANIFEST.json"}
INTERMEDIATE_EXTS = {".tmp", ".part", ".o", ".obj", ".pyc"}
INTERMEDIATE_DIR_NAMES = {"tmp", "intermediates", "staging", "obj"}


@dataclass
class RetentionReport:
    quarantined_files: int = 0
    quarantined_bytes: int = 0
    deleted_files: int = 0
    deleted_bytes: int = 0
    skipped_keep: int = 0
    skipped_active: int = 0
    exceptions: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)


def is_checkpoint(path: Path) -> bool:
    return path.suffix.lower() in CHECKPOINT_EXTS


def is_protected_checkpoint(name: str) -> bool:
    low = name.lower()
    return low == "final.pt" or low.startswith("best")


def is_text_file(path: Path) -> bool:
    return path.suffix.lower() in TEXT_EXTS


def _dir_latest_mtime(directory: Path) -> float:
    latest = directory.stat().st_mtime
    for dp, _, fns in os.walk(directory):
        for fn in fns:
            try:
                st = os.stat(os.path.join(dp, fn))
                if st.st_mtime > latest:
                    latest = st.st_mtime
            except OSError:
                pass
    return latest


def _quarantine_move(
    src: Path,
    root: Path,
    quarantine_root: Path,
    date_str: str,
    dry_run: bool,
    report: RetentionReport,
) -> None:
    try:
        rel = src.relative_to(root)
    except ValueError:
        rel = Path(src.name)
    dst = quarantine_root / date_str / rel
    sz = src.stat().st_size if src.exists() else 0
    report.actions.append(f"QUARANTINE {src} -> {dst} ({sz} B)")
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
    report.quarantined_files += 1
    report.quarantined_bytes += sz


def process_root(
    root: Path,
    *,
    quarantine_root: Path | None = None,
    stale_days: float = 3.0,
    delete_days: float = 7.0,
    keep_steps: int = 2,
    exclude_names: set[str] | None = None,
    dry_run: bool = False,
    now: float | None = None,
    report: RetentionReport | None = None,
) -> RetentionReport:
    if report is None:
        report = RetentionReport()
    if now is None:
        now = time.time()
    if not root.exists():
        return report

    qroot = quarantine_root or (root / ".quarantine")
    excludes = exclude_names or set()
    stale_cutoff = now - stale_days * 86400.0
    delete_cutoff = now - delete_days * 86400.0
    date_str = dt.datetime.fromtimestamp(now, tz=dt.timezone.utc).strftime("%Y-%m-%d")

    # 1. Walk directories to find run dirs and finished build dirs.
    for dp, dirnames, filenames in os.walk(root):
        cur = Path(dp)
        # Do not descend into .quarantine or excluded dirs
        dirnames[:] = sorted(
            d for d in dirnames
            if d != ".quarantine" and d not in excludes
        )
        if (cur / "KEEP").exists():
            report.skipped_keep += 1
            dirnames[:] = []
            continue

        # Check if this directory is a run dir (contains checkpoints)
        ckpts = [cur / fn for fn in filenames if is_checkpoint(cur / fn)]
        has_build_done = any(m in filenames for m in BUILD_DONE_MARKERS)

        if ckpts:
            latest_write = _dir_latest_mtime(cur)
            if latest_write >= stale_cutoff:
                report.skipped_active += 1
            else:
                step_ckpts = [p for p in ckpts if not is_protected_checkpoint(p.name)]
                step_ckpts.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
                for old_ckpt in step_ckpts[keep_steps:]:
                    try:
                        _quarantine_move(old_ckpt, root, qroot, date_str, dry_run, report)
                    except OSError as exc:
                        report.exceptions.append(f"quarantine {old_ckpt}: {exc}")

        if has_build_done:
            latest_write = _dir_latest_mtime(cur)
            if latest_write < stale_cutoff:
                for fn in filenames:
                    fp = cur / fn
                    if is_text_file(fp) or is_checkpoint(fp) or fn in BUILD_DONE_MARKERS:
                        continue
                    if fp.suffix.lower() in INTERMEDIATE_EXTS:
                        try:
                            _quarantine_move(fp, root, qroot, date_str, dry_run, report)
                        except OSError as exc:
                            report.exceptions.append(f"quarantine {fp}: {exc}")
                for d in list(dirnames):
                    if d.lower() in INTERMEDIATE_DIR_NAMES:
                        idir = cur / d
                        for idp, _, ifns in os.walk(idir):
                            for ifn in ifns:
                                ifp = Path(idp) / ifn
                                if is_text_file(ifp):
                                    continue
                                try:
                                    _quarantine_move(ifp, root, qroot, date_str, dry_run, report)
                                except OSError as exc:
                                    report.exceptions.append(f"quarantine {ifp}: {exc}")
                        dirnames.remove(d)

    # 2. Delete expired quarantine buckets older than delete_days
    if qroot.exists():
        for bucket in sorted(qroot.iterdir()):
            if not bucket.is_dir():
                continue
            try:
                bucket_dt = dt.datetime.strptime(bucket.name, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
                bucket_ts = bucket_dt.timestamp()
            except ValueError:
                bucket_ts = bucket.stat().st_mtime
            if bucket_ts <= delete_cutoff:
                b_files = 0
                b_bytes = 0
                for dp, _, fns in os.walk(bucket):
                    for fn in fns:
                        try:
                            b_bytes += os.path.getsize(os.path.join(dp, fn))
                            b_files += 1
                        except OSError:
                            pass
                report.actions.append(f"DELETE {bucket} ({b_files} files, {b_bytes} B)")
                if not dry_run:
                    try:
                        shutil.rmtree(bucket)
                    except OSError as exc:
                        report.exceptions.append(f"delete {bucket}: {exc}")
                        continue
                report.deleted_files += b_files
                report.deleted_bytes += b_bytes

    return report


def send_peer_mail(report: RetentionReport, peer_mail_bin: str) -> None:
    if report.deleted_bytes == 0 and report.quarantined_bytes == 0 and not report.exceptions:
        return
    parts = [
        f"t64-retention: quarantined={report.quarantined_files} ({report.quarantined_bytes} B)",
        f"freed={report.deleted_files} ({report.deleted_bytes} B)",
        f"exceptions={len(report.exceptions)}",
    ]
    if report.exceptions:
        parts.append("errs=" + "; ".join(report.exceptions[:5]))
    msg = " | ".join(parts)
    if Path(peer_mail_bin).exists():
        subprocess.run(
            [peer_mail_bin, "send", "--fyi", "--role", "tensor64-lead", "--sender", "t64-retention"],
            input=msg + "\n",
            text=True,
            check=False,
        )


def default_peer_mail() -> str:
    if sys.platform != "darwin" and Path("/usr/local/bin/peer-mail").exists():
        return "/usr/local/bin/peer-mail"
    return "/Volumes/NVM/AI_Coding_Projects/zagent/bin/peer-mail"


def default_roots() -> list[Path]:
    if sys.platform == "darwin":
        return [Path("/Volumes/Vault/Tensor64")]
    return [Path("/srv/wNVM/datasets/tensor64")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tensor64 storage retention and quarantine")
    ap.add_argument("--roots", nargs="+", type=Path, default=default_roots())
    ap.add_argument("--stale-days", type=float, default=3.0)
    ap.add_argument("--delete-days", type=float, default=7.0)
    ap.add_argument("--keep-steps", type=int, default=2)
    ap.add_argument("--exclude", nargs="*", default=["t64-kd-ce", "models"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--peer-mail", default=default_peer_mail())
    args = ap.parse_args(argv)

    report = RetentionReport()
    excludes = set(args.exclude)
    for root in args.roots:
        process_root(
            root,
            stale_days=args.stale_days,
            delete_days=args.delete_days,
            keep_steps=args.keep_steps,
            exclude_names=excludes,
            dry_run=args.dry_run,
            report=report,
        )

    for line in report.actions:
        print(line)
    print(
        f"summary dry_run={args.dry_run} quarantined={report.quarantined_files} ({report.quarantined_bytes} B) "
        f"freed={report.deleted_files} ({report.deleted_bytes} B) "
        f"skipped_keep={report.skipped_keep} skipped_active={report.skipped_active} "
        f"exceptions={len(report.exceptions)}"
    )
    if args.notify and not args.dry_run:
        send_peer_mail(report, args.peer_mail)
    return 1 if report.exceptions else 0


if __name__ == "__main__":
    raise SystemExit(main())
