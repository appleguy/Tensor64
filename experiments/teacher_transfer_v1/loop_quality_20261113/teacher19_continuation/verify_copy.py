#!/usr/bin/env python3
"""Verify a copied original inventory using zhash; never transfers or authorizes GPU work."""
import argparse
import json
from pathlib import Path
import re
import stat
import subprocess

from transfer_plan import inventory

ZHASH = '/Volumes/NVM/AI/Ops/bin/zhash'


def verify(root, entries, timeout=1800, executable=ZHASH):
    root = Path(root)
    if not root.is_absolute() or '\n' in str(root) or '\r' in str(root):
        raise ValueError('root must be an absolute single-line path')
    if root.resolve(strict=True) != root:
        raise ValueError('root must not traverse symlinks')
    files = {}
    for entry in entries:
        rel = entry['destination']
        parts = rel.split('/')
        if not parts or any(x in ('', '.', '..') or '\\' in x or '\n' in x or '\r' in x for x in parts):
            raise ValueError('invalid destination')
        expected = entry['sha256']
        if not re.fullmatch('[0-9a-f]{64}', expected):
            raise ValueError('invalid digest')
        path = root
        for i, part in enumerate(parts):
            path = path / part
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode) or (i < len(parts) - 1 and not stat.S_ISDIR(mode)):
                raise ValueError('unsafe destination component')
        if not stat.S_ISREG(mode):
            raise ValueError('destination is not a regular file')
        if str(path).casefold() in (x.casefold() for x in files):
            raise ValueError('duplicate destination')
        files[str(path)] = expected
    if not files:
        raise ValueError('empty inventory')
    # zhash receives absolute paths after --; no shell and no per-file process.
    result = subprocess.run([executable, '--nocache', '-j', '2', '--', *files], check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, timeout=timeout)
    seen = set()
    for line in result.stdout.splitlines():
        sha, sep, name = line.partition('  ')
        if not sep or name not in files or name in seen or sha != files[name]:
            raise ValueError('zhash output mismatch')
        seen.add(name)
    if seen != set(files):
        raise ValueError('incomplete zhash output')
    return {'verified_files': len(seen), 'manifest_scope': 'copied-original-inventory',
            'authorization': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original_manifest', type=Path)
    parser.add_argument('copy_root', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.copy_root, inventory(args.original_manifest.read_bytes())), sort_keys=True))


if __name__ == '__main__':
    main()
