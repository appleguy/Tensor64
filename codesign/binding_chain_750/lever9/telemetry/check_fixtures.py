#!/usr/bin/env python3
"""Fail closed when a lever9 baseline fixture is missing or not lock-pinned."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

LEVER = Path(__file__).resolve().parent.parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check(lock, root):
    errors = []
    for arm, item in lock['arms'].items():
        base = root / item['build']
        paths = [(base / 'x5v6_g5l2.z64', item['rom_sha256'])]
        source = base / 'source/benchmarks/n64/e2e_decoder_v1'
        paths += [(source / name, value) for name, value in item['compiled_source_sha256'].items()]
        for path, expected in paths:
            try:
                actual = digest(path)
            except OSError as exc:
                errors.append(f'{arm}: {path}: {exc.strerror}')
                continue
            if actual != expected:
                errors.append(f'{arm}: {path}: sha256 {actual} != {expected}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=LEVER,
                        help='read-only lever9 fixture root; lock remains in this checkout')
    args = parser.parse_args()
    lock = json.loads((LEVER / 'BUILD_LOCK.json').read_text())
    errors = check(lock, args.root)
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print('A/B ROM and compiled sources match BUILD_LOCK.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
