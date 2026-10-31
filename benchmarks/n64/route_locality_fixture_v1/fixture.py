#!/usr/bin/env python3
"""HOST-only deterministic Q6-layout fixture; not a runnable ROM or PHYS result."""
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

TILE_BYTES = 8192
EXPERTS = 4
TILES_PER_EXPERT = 300
ROM_BYTES = 0x1000000
START = 0x300000
MUTABLE = (0x200000, 0x202000)
ACT = tuple((c * 173 + 41) % 4093 - 2046 for c in range(512))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def payload(route, tile):
    seed = f'tensor64-route-locality-v1:{route}:{tile}'.encode('ascii')
    return hashlib.shake_256(seed).digest(TILE_BYTES)


def oracle(data):
    """Independent scalar 32x512 signed INT4 dot; all group scales are 512."""
    if len(data) != TILE_BYTES:
        raise ValueError('tile length')
    result = []
    for row in range(32):
        total = 0
        for col in range(512):
            off = ((col // 64) * 4 + row // 8) * 256 + ((col % 64) // 4) * 16 + (row % 8) * 2
            word = (data[off] << 8) | data[off + 1]
            total += (((word >> ((col % 4) * 4)) & 15) - 8) * ACT[col]
        result.append(total)
    return struct.pack('>32i', *result)


def make_manifest():
    records = []
    for route in range(EXPERTS):
        for tile in range(TILES_PER_EXPERT):
            data = payload(route, tile)
            records.append(dict(route=route, tile=tile,
                                offset=START + (route * TILES_PER_EXPERT + tile) * TILE_BYTES,
                                bytes=TILE_BYTES, input_sha256=digest(data), output_sha256=digest(oracle(data))))
    clustered = [[r, t] for r in range(EXPERTS) for t in range(TILES_PER_EXPERT)]
    divergent = [[r, t] for t in range(TILES_PER_EXPERT) for r in range(EXPERTS)]
    return dict(schema='tensor64-route-locality-fixture-v1', domain='HOST', rom_bytes=ROM_BYTES,
                reserved=[list(MUTABLE)], tile_bytes=TILE_BYTES, scales=512,
                activation_sha256=digest(struct.pack('>512h', *ACT)),
                tiles=records, traces=dict(clustered=clustered, divergent=divergent))


def validate(manifest, get_payload=payload, check_oracle=True):
    if (manifest['schema'] != 'tensor64-route-locality-fixture-v1' or
            manifest['domain'] != 'HOST' or manifest['tile_bytes'] != TILE_BYTES or
            manifest['scales'] != 512 or
            manifest['activation_sha256'] != digest(struct.pack('>512h', *ACT)) or
            manifest['rom_bytes'] != ROM_BYTES or manifest['reserved'] != [list(MUTABLE)]):
        raise ValueError('ROM layout')
    seen, intervals, hashes = set(), [], set()
    for rec in manifest['tiles']:
        key = rec['route'], rec['tile']
        if key in seen or not (0 <= key[0] < EXPERTS and 0 <= key[1] < TILES_PER_EXPERT):
            raise ValueError('duplicate or invalid route/tile')
        seen.add(key)
        start, end = rec['offset'], rec['offset'] + rec['bytes']
        if rec['bytes'] != TILE_BYTES or start % TILE_BYTES or start < START or end > ROM_BYTES:
            raise ValueError('tile range')
        if start < MUTABLE[1] and MUTABLE[0] < end:
            raise ValueError('reserved overlap')
        expected_offset = START + (key[0] * TILES_PER_EXPERT + key[1]) * TILE_BYTES
        if start != expected_offset:
            raise ValueError('route/tile address mismatch or overlap')
        intervals.append((start, end))
        data = get_payload(*key)
        if len(data) != TILE_BYTES or digest(data) != rec['input_sha256']:
            raise ValueError('tile input mismatch')
        if rec['input_sha256'] in hashes:
            raise ValueError('aliased payload')
        hashes.add(rec['input_sha256'])
        if check_oracle and digest(oracle(data)) != rec['output_sha256']:
            raise ValueError('tile output mismatch')
    if len(seen) != EXPERTS * TILES_PER_EXPERT:
        raise ValueError('incomplete footprint')
    intervals.sort()
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError('tile overlap')
    traces = manifest['traces']
    if set(traces) != {'clustered', 'divergent'}:
        raise ValueError('trace names')
    expected = Counter({key: 1 for key in seen})
    if any(Counter(map(tuple, trace)) != expected for trace in traces.values()):
        raise ValueError('wrong route or work count')
    if (traces['clustered'] != [[r, t] for r in range(EXPERTS) for t in range(TILES_PER_EXPERT)] or
            traces['divergent'] != [[r, t] for t in range(TILES_PER_EXPERT) for r in range(EXPERTS)]):
        raise ValueError('trace order mismatch')
    return True


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path, help='create-only HOST manifest path')
    args = parser.parse_args()
    manifest = make_manifest()
    validate(manifest)
    with args.output.open('x') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write('\n')
    print(f"HOST: {len(manifest['tiles'])} tiles, {len(manifest['tiles']) * TILE_BYTES} unique bytes; {args.output}")
