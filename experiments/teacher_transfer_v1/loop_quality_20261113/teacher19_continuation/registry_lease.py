"""Read and compare a supervisor host-registry lease on the Mac, without mutations.

A matching current receipt alone is not a GPU go, UUID/vacancy proof, process
owner, or authorization. Caller must obtain keys and complete receipt from the
actual allocator and separately match the current grant and destination. Lease
expiry is an admission deadline, not an automatic release or process killer.
"""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import stat

from allocation_record import HOLDER, _instant

FIELDS = {'host', 'gpu', 'owner', 'token', 'release_condition', 'expires_at', 'acquired_at'}
CONDITION = 'b-tox.3.5 export/panels done'


def check(directory, acquired, *, now, deadline, holder=HOLDER):
    """Compare actual acquisition receipt with locked current record, read-only."""
    root = Path(directory)
    if (not root.is_absolute() or root == Path('/') or root.resolve(strict=True) != root
            or not root.is_dir() or not isinstance(acquired, dict) or set(acquired) != FIELDS):
        raise ValueError('invalid lease root or receipt')
    host, gpu = acquired['host'], acquired['gpu']
    if not all(isinstance(k, str) and re.fullmatch(r'[a-zA-Z0-9_-]+', k) for k in (host, gpu)):
        raise ValueError('invalid registry keys')
    if (acquired['owner'] != holder or acquired['release_condition'] != CONDITION
            or not isinstance(acquired['token'], str) or not re.fullmatch('[0-9a-f]{32}', acquired['token'])):
        raise ValueError('invalid registry lease identity')
    if (not isinstance(now, datetime) or not isinstance(deadline, datetime) or now.tzinfo is None
            or deadline.tzinfo is None or now.utcoffset() is None or deadline.utcoffset() is None):
        raise ValueError('lease time must be timezone-aware')
    start, end = _instant(acquired['acquired_at']), _instant(acquired['expires_at'])
    if not start <= now.astimezone(timezone.utc) < deadline.astimezone(timezone.utc) <= end:
        raise ValueError('lease window invalid or expired')
    path = root / (host + '--' + gpu + '.json')
    # Do not create the lock file or modify allocator state. Acquire/Release use
    # flock on this exact existing sibling; a missing lock is not a live lease.
    fd = os.open(str(path) + '.lock', os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('unsafe lease lock')
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        record_fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(record_fd, 'r', encoding='utf-8') as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise ValueError('unsafe lease record')
            data = f.read(16385)
            if len(data) > 16384:
                raise ValueError('oversized lease record')
            current = json.loads(data)
        if current != acquired:
            raise ValueError('registry lease mismatch')
    finally:
        os.close(fd)
    return {'current_record_matched': True, 'authorization': False}
