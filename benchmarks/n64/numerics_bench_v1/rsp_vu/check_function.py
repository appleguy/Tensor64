"""Compare supported VU cases against the existing host RSP interpreter.

This is a partial, non-independent software oracle, not silicon conformance.
Unsupported arithmetic, including reciprocal/sqrt, remains unchecked.
"""
import argparse
import json
from pathlib import Path
from cases import cases
from images import image  # Also adds the pairing interpreter directory to sys.path.
from oracle import execute
from verify import verify

SUPPORTED = frozenset(('vmudh', 'vmadh', 'vsar'))


def fixture():
    data = bytearray(4096)
    for i in range(128):
        value = 0 if i >= 124 else (((i * 109 + 17) & 65535) << 16) | ((i * 43 + 23) & 65535)
        data[4*i:4*i+4] = value.to_bytes(4, 'big')
    return data


def expected_output(case):
    dmem = execute(image(case.body), fixture()).dmem
    return (dmem[0x400:0x480] + dmem[0x500:0x530]).hex()


def check(raw):
    verify(raw)
    cs = cases()
    supported = {i: expected_output(c) for i, c in enumerate(cs)
                 if c.name.split('_', 1)[0] in SUPPORTED}
    checked = 0
    for line in raw.splitlines():
        if not line.startswith(b'T64VU,SAMPLE,'):
            continue
        fields = dict(field.split(b'=', 1) for field in line.split(b',')[2:])
        i, role = int(fields[b'id']), int(fields[b'role'])
        if role == 0 and i in supported:
            if fields[b'out'].decode() != supported[i]:
                raise ValueError(f'arithmetic mismatch: {cs[i].name}')
            checked += 1
    if checked != 7 * len(supported):
        raise ValueError('missing supported samples')
    return {'checked_rows': checked, 'supported_cases': [cs[i].name for i in supported],
            'unsupported_cases': [c.name for i, c in enumerate(cs) if i not in supported],
            'oracle': 'existing host RSP interpreter; not independent silicon conformance'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw_log', type=Path)
    print(json.dumps(check(p.parse_args().raw_log.read_bytes()), indent=2))


if __name__ == '__main__': main()
