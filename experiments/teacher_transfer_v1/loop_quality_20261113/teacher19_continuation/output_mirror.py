"""Exclusive byte-verified snapshot of a completed local attempt subtree.

The caller must first establish that destination_root is the actual canonical
private Mac NVM mount. This module cannot authenticate a mount, allocate a
GPU, preserve a still-changing tree, or authorize execution. Failed partial
snapshots are intentionally retained and must not be reused. Deadline checks
are cooperative; callers must also supervise this work in an owned subprocess
because filesystem operations can block.
"""
import hashlib
import os
from pathlib import Path
import stat
import time


def _deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('mirror deadline')


def _hash(path, deadline):
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError('not a regular file')
        while True:
            _deadline(deadline)
            block = f.read(1024 * 1024)
            if not block:
                return h.hexdigest()
            h.update(block)


def snapshot(source, destination_root, name, deadline):
    source, root = Path(source), Path(destination_root)
    if (not source.is_absolute() or not root.is_absolute()
            or source.resolve(strict=True) != source or root.resolve(strict=True) != root
            or not source.is_dir() or not root.is_dir()
            or source == root or source in root.parents or root in source.parents):
        raise ValueError('unsafe or overlapping mirror roots')
    if not name or name in ('.', '..') or '/' in name or '\\' in name:
        raise ValueError('invalid snapshot name')
    _deadline(deadline)
    dest = root / name
    dest.mkdir(mode=0o700)  # never reuse or overwrite a partial snapshot
    files, seen = {}, set()
    for current, dirs, names in os.walk(source, followlinks=False):
        _deadline(deadline)
        base = Path(current)
        if base.resolve(strict=True) != base:
            raise ValueError('unsafe source directory')
        for entry in sorted(dirs + names):
            path = base / entry
            rel = path.relative_to(source)
            key = str(rel).casefold()
            if key in seen:
                raise ValueError('case-insensitive path collision')
            seen.add(key)
            mode = path.lstat().st_mode
            target = dest / rel
            if stat.S_ISDIR(mode):
                target.mkdir(mode=0o700)
            elif stat.S_ISREG(mode):
                digest = hashlib.sha256()
                srcfd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                dstfd = None
                try:
                    if not stat.S_ISREG(os.fstat(srcfd).st_mode):
                        raise ValueError('unsafe source file')
                    dstfd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(srcfd, 'rb') as inp, os.fdopen(dstfd, 'wb') as out:
                        srcfd = dstfd = None
                        while True:
                            _deadline(deadline)
                            block = inp.read(1024 * 1024)
                            if not block:
                                break
                            digest.update(block)
                            out.write(block)
                        out.flush()
                        os.fsync(out.fileno())
                finally:
                    if srcfd is not None:
                        os.close(srcfd)
                    if dstfd is not None:
                        os.close(dstfd)
                sha = digest.hexdigest()
                if _hash(path, deadline) != sha or _hash(target, deadline) != sha:
                    raise ValueError('mirror byte mismatch or source changed')
                files[str(rel)] = sha
            else:
                raise ValueError('unsafe source entry')
    if not files:
        raise ValueError('empty mirror')
    return files


def main():
    import argparse
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('destination_root', type=Path)
    p.add_argument('name')
    p.add_argument('--deadline', type=float, required=True,
                   help='absolute monotonic deadline on this host')
    args = p.parse_args()
    print(json.dumps(snapshot(args.source, args.destination_root, args.name, args.deadline), sort_keys=True))


if __name__ == '__main__':
    main()
