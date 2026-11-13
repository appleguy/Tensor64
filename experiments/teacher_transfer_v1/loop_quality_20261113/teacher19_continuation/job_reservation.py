"""Exclusive single-pair reservation; this is not a lease or live-owner proof.

Caller supplies an already-authorized stable owner and retains the returned
reservation token in memory. No stale-lock takeover or automatic deletion is done.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import time

from destination_commands import GPU


def reserve(root, attempt, owner_file, seconds):
    root, owner = Path(root), Path(owner_file)
    if not root.is_absolute() or not owner.is_absolute() or root.resolve(strict=True) != root or owner.resolve(strict=True) != owner:
        raise ValueError('roots must exist and not traverse symlinks')
    if not root.is_dir() or not owner.is_file() or any(x in owner.parts for x in ('.lane-worktrees', 'worktrees')):
        raise ValueError('invalid root or unstable owner location')
    if not re.fullmatch('[a-z0-9]{8,24}', attempt) or not math.isfinite(seconds) or not 0 < seconds <= 43200:
        raise ValueError('invalid attempt or deadline budget')
    retired = root / 'retired'
    if retired.is_symlink() or not retired.is_dir():
        raise ValueError('existing retired directory required')
    archive = retired / attempt
    if archive.exists() or archive.is_symlink():
        raise FileExistsError('attempt already archived')
    h = hashlib.sha256()
    with owner.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    token = secrets.token_hex(16)
    lock = root / 'owner.lock'
    lock.mkdir(mode=0o700)  # atomic: only one attempt can own the pair
    record = {'attempt': attempt, 'pid': os.getpid(), 'gpu_uuid': GPU,
              'owner_path': str(owner), 'owner_sha256': h.hexdigest(),
              'deadline_epoch': time.time() + seconds, 'token': token}
    # Failure leaves the lock in place for explicit human inspection.
    fd = os.open(lock / 'owner.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(record, f, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    return record


def retire(root, record):
    root = Path(root)
    if not root.is_absolute() or root.resolve(strict=True) != root or record['pid'] != os.getpid():
        raise ValueError('not the reserving owner')
    lock = root / 'owner.lock'
    marker = lock / 'owner.json'
    if lock.is_symlink() or marker.is_symlink():
        raise ValueError('unsafe reservation')
    current = json.loads(marker.read_text())
    if current != record or not re.fullmatch('[a-z0-9]{8,24}', record['attempt']):
        raise ValueError('reservation mismatch')
    retired = root / 'retired'
    if retired.is_symlink() or not retired.is_dir():
        raise ValueError('unsafe archive directory')
    target = retired / record['attempt']
    if target.exists() or target.is_symlink():
        raise FileExistsError('archive collision')
    target.mkdir(mode=0o700)  # exclusive: a concurrent archive cannot be overwritten
    os.rename(lock, target / 'owner.lock')  # preserve the complete owner record
