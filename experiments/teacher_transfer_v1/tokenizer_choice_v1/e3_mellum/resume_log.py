"""Retain an E3 progress ledger prefix when resuming a durable checkpoint."""
import json
import os
import shutil
from pathlib import Path


def rewind_progress(path, step):
    path = Path(path)
    if not path.is_file():
        raise ValueError("E3 checkpoint has no progress ledger")
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    kept = []
    previous = 0
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index == len(lines) - 1 and not line.endswith(b'\n'):
                break
            raise ValueError("invalid E3 progress ledger")
        current = record.get('step')
        if type(current) is not int or current != previous + 1:
            raise ValueError("E3 progress ledger has a gap or duplicate step")
        previous = current
        if current <= step:
            kept.append(line if line.endswith(b'\n') else line + b'\n')
    if len(kept) != step:
        raise ValueError("E3 progress ledger does not reach checkpoint")
    if b''.join(kept) == data:
        return
    backup = path.with_name(path.name + f'.before-resume-{step}')
    number = 1
    while backup.exists():
        backup = path.with_name(path.name + f'.before-resume-{step}.{number}')
        number += 1
    shutil.copyfile(path, backup)
    tmp = path.with_name(path.name + '.resume.tmp')
    with tmp.open('wb') as handle:
        handle.writelines(kept)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
