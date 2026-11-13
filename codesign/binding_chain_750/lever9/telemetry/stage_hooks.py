#!/usr/bin/env python3
"""Fail-closed staged chain observer injection; NOT a ROM builder/exporter.

The callback runs under the chain lock, from either main or PI IRQ. The caller
must distinguish contexts and use a safe publication protocol. This partial
stager intentionally cannot produce capture-ready builds.
"""
import argparse
import hashlib
import json
from pathlib import Path

NAMES = ('main.c', 'x5v6_ring_sched.h', 'x5v6_chain.h', 'e2e_core.c', 'e2e_core.h')
MARKER = '#ifndef W7_CHAIN_OBSERVE\n'
PROLOGUE = '''/* Partial staged telemetry hook: caller must define L9_CHAIN_HOOK. */
#ifndef L9_CHAIN_HOOK
#error "telemetry chain hook requires an explicitly wired producer"
#endif
#define L9_OBSERVE(event, id, detail) do { \\
    W7_CHAIN_OBSERVE(event, id, detail); \\
    L9_CHAIN_HOOK(event, id, detail); \\
} while (0)
'''


def transform(raw):
    if raw.count(MARKER) != 1 or 'L9_OBSERVE(' in raw:
        raise ValueError('chain hook anchor drift or already instrumented')
    lines = raw.splitlines(keepends=True)
    count = 0
    for i, line in enumerate(lines):
        if 'W7_CHAIN_OBSERVE(' in line and not line.lstrip().startswith('#define '):
            count += line.count('W7_CHAIN_OBSERVE(')
            lines[i] = line.replace('W7_CHAIN_OBSERVE(', 'L9_OBSERVE(')
    if count < 9:
        raise ValueError('chain event sites drifted')
    # The original observer macro is resolved at expansion time.
    return ''.join(lines).replace(MARKER, PROLOGUE + MARKER, 1)


def stage(source, target, lock, arm):
    if target.exists():
        raise ValueError('target already exists; preserve staged outputs')
    expected = json.loads(lock.read_text())['arms'][arm]['compiled_source_sha256']
    payload = {name: (source / name).read_bytes() for name in NAMES}
    for name, data in payload.items():
        if hashlib.sha256(data).hexdigest() != expected[name]:
            raise ValueError('source hash mismatch: ' + name)
    payload['x5v6_chain.h'] = transform(payload['x5v6_chain.h'].decode()).encode()
    target.mkdir(parents=True)
    for name, data in payload.items():
        (target / name).write_bytes(data)
    return {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--target', type=Path, required=True)
    p.add_argument('--lock', type=Path, required=True)
    p.add_argument('--arm', choices=('A', 'B'), required=True)
    args = p.parse_args()
    print(json.dumps({'capture_ready': False, 'arm': args.arm,
                      'sources': stage(args.source, args.target, args.lock, args.arm)}, indent=2))

if __name__ == '__main__':
    main()
