#!/usr/bin/env python3
"""Tensor64 GitHub privacy gate and read-only asset inventory.

All historical capture payloads have been removed from rewritten main.
Reject new private payloads and old-history reintroduction.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PROTECTED = (
    "benchmarks/n64/results/physical-sc64/",
    "codesign/results/",
    "n64-reference/private/",
    "n64-reference/source-material/",
    "n64-reference/acquisition/downloads/",
    "n64-reference/acquisition/private/",
    "Tensor64-Private/",
)
EXCEPTIONS = frozenset()
MAX_NEW_BLOB = 20 * 1024 * 1024

def git(root, *args, check=True):
    proc = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    if check and proc.returncode:
        raise RuntimeError("git " + " ".join(args[:4]) + ": " + proc.stderr.decode(errors="replace")[:600])
    return proc.stdout

def prohibited(path):
    p = path.replace("\\", "/")
    return (any(p == x.rstrip("/") or p.startswith(x) for x in PROTECTED) and p not in EXCEPTIONS)

def validate_blob(root, revision, path):
    if prohibited(path):
        return f"private payload must not enter GitHub: {path}"
    size = int(git(root, "cat-file", "-s", (":" + path) if revision == ":" else (revision + ":" + path)))
    if size > MAX_NEW_BLOB and not path.startswith(".github/"):
        return f"new/modified Git blob exceeds 20 MiB: {path} ({size} bytes)"
    return None

def changed_paths(root, diffargs):
    raw = git(root, *diffargs)
    return [v.decode("utf-8", "surrogateescape") for v in raw.split(b"\0") if v]

def verify_staged(root):
    errors = []
    for path in changed_paths(root, ("diff", "--cached", "--name-only", "--diff-filter=AM", "-z")):
        issue = validate_blob(root, ":", path)
        if issue:
            errors.append(issue)
    return errors

def verify_history(root, base, head):
    # Scan EVERY new commit, not only the final diff: add-then-delete is unsafe.
    if not all(len(x)==40 and all(c in "0123456789abcdef" for c in x.lower()) for x in (base, head)):
        raise ValueError("base/head must be full SHA1 refs")
    errors = []
    commits = git(root, "rev-list", "--reverse", f"{base}..{head}").decode().splitlines()
    for commit in commits:
        for path in changed_paths(root, ("diff-tree", "--root", "--no-commit-id", "-r",
                                          "--name-only", "--diff-filter=AM", "-z", commit)):
            issue = validate_blob(root, commit, path)
            if issue:
                errors.append(commit[:12] + " " + issue)
    return errors

def verify_full_history(root):
    """Reject protected paths anywhere in reachable main, including add-then-delete."""
    errors = []
    raw = git(root, "rev-list", "--objects", "HEAD")
    for line in raw.splitlines():
        if b" " not in line:
            continue
        sha, rawpath = line.split(b" ", 1)
        path = rawpath.decode("utf-8", "surrogateescape")
        if prohibited(path):
            errors.append(f"reachable historical private asset: {path} ({sha.decode()[:12]})")
    return errors

def inventory(root):
    rows = {}
    tracked = set(changed_paths(root, ("ls-files", "-z")))
    for key in ("physical", "codesign", "reference"):
        rows[key] = {"tracked_files": 0, "tracked_bytes": 0,
                     "other_files": 0, "other_bytes": 0}
    prefixes = (
        ("physical", root / "benchmarks/n64/results/physical-sc64"),
        ("codesign", root / "codesign/results"),
        ("reference", root / "n64-reference"),
    )
    for key, base in prefixes:
        if not base.is_dir():
            continue
        for cur, dirs, files in os.walk(base, followlinks=False):
            dirs[:] = [d for d in dirs if not (Path(cur)/d).is_symlink()]
            for name in files:
                p = Path(cur) / name
                if not p.is_file() or p.is_symlink():
                    continue
                rel = p.relative_to(root).as_posix()
                is_tracked = rel in tracked
                label = "tracked" if is_tracked else "other"
                rows[key][label+"_files"] += 1
                rows[key][label+"_bytes"] += p.stat().st_size
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("inventory", "staged", "history", "full-history"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base")
    parser.add_argument("--head")
    args = parser.parse_args()
    root = args.repo.resolve()
    # Required before every Tensor64 repository operation.
    subprocess.run([str(root / "scripts/check_upstream_main_only.sh")],
                   cwd=root, check=True)
    if args.mode == "inventory":
        print(json.dumps(inventory(root), indent=2, sort_keys=True))
        return 0
    if args.mode == "full-history":
        errors = verify_full_history(root)
    elif args.mode == "history":
        if not args.base or not args.head:
            parser.error("history requires --base and --head")
        errors = verify_history(root, args.base, args.head)
    else:
        errors = verify_staged(root)
    for err in errors:
        print("DENIED: " + err, file=sys.stderr)
    if not errors:
        print("OK: no new private Git blobs detected")
    return bool(errors)

if __name__ == "__main__":
    raise SystemExit(main())
