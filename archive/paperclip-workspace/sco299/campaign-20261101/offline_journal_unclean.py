"""UNCLEAN offline journal experiment; not approved for live provider use."""
import fcntl
import json
import os
import tempfile
from pathlib import Path
from campaign_guard_unclean import read_journal

def append_record(path, campaign, record):
    path = Path(path)
    if not path.parent.is_dir():
        raise ValueError('journal directory must already exist')
    lock_path = path.with_name(path.name + '.lock')
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    temp_path = None
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        old = path.read_bytes() if path.exists() else b''
        payload = old + json.dumps(record, sort_keys=True, allow_nan=False).encode('utf-8') + b'\n'
        temp_fd, temp_path = tempfile.mkstemp(prefix='.journal-', dir=path.parent)
        with os.fdopen(temp_fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        read_journal(temp_path, campaign)
        os.replace(temp_path, path)
        temp_path = None
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.unlink(temp_path)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
