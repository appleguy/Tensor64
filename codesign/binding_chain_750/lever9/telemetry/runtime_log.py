#!/usr/bin/env python3
"""Check the actual staged ROM's runtime lines; not a chronology certificate.

This is offline only. Passing it does not establish that input is physical, or
that CP0 epochs were sampled often enough to exclude missed wraps.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import experimental_log
import verify_build

HERE = Path(__file__).resolve().parent
LOCK = HERE.parent / 'BUILD_LOCK.json'
HARD_LIMIT = 8357228
HZ = 46875000


def fields(line, kind):
    prefix = 'T64BENCH,' + kind + ','
    if not line.startswith(prefix):
        raise ValueError('missing ' + kind)
    pairs = [item.split('=', 1) for item in line[len(prefix):].split(',')]
    if any(len(p) != 2 or not p[0] or not p[1] for p in pairs):
        raise ValueError('malformed ' + kind)
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError('duplicate fields in ' + kind)
    return values


def one(lines, prefix):
    found = [line for line in lines if line.startswith(prefix)]
    if len(found) != 1:
        raise ValueError('missing or duplicate ' + prefix)
    return found[0]


def expected_file(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('expected token file pin mismatch')
    rows = [line.split() for line in data.decode('ascii').splitlines() if line.strip()]
    if len(rows) != 128 or any(len(row) < 4 or not all(x.isdigit() for x in row[:3]) or
                               not re.fullmatch(r'[0-9a-fA-F]{8}', row[3]) or int(row[0]) != i
                               for i, row in enumerate(rows)):
        raise ValueError('invalid expected tokens')
    return rows


def parse(text, identity, expected, correctness_only=False):
    arm, mode = identity['arm'], identity['mode']
    if arm not in ('A', 'B') or mode not in ('null', 'stamp'):
        raise ValueError('arm/mode')
    lines = text.splitlines()
    if any(line.startswith(('ERROR,', 'STATUS,heldout_x5_v6,failed')) for line in lines):
        raise ValueError('runtime error')
    if one(lines, 'STATUS,heldout_x5_v6,passed') != 'STATUS,heldout_x5_v6,passed':
        raise ValueError('invalid terminal status')
    # Correctness-only inspection is independent of record capacity or CP0.
    # It still binds one exact identity emitted after chain quiescence, but does
    # not assert physical provenance or accept timing.
    if correctness_only:
        observed = [line for line in lines if line.startswith('L9IDENT,')]
        expected_ident = f'L9IDENT,id={identity["build_id"]},arm={arm},mode={mode}'
        if observed != [expected_ident]:
            raise ValueError('build identity mismatch')
        telemetry = None
    else:
        telemetry = experimental_log.decode(text, arm, identity['build_id'], mode)
        if telemetry.get('epoch_unverified') is not True:
            raise ValueError('expected epoch wire format')
        # Completion and readers may occur on either writer. Repeated eligibility
        # and polling are legal; this is coverage, not cross-writer ordering proof.
        groups = {}
        for row in telemetry['main'] + telemetry['irq']:
            if row['event'] in ('irq', 'irq_exit'):
                continue
            key = (row['token'], row['load'], row['phase'])
            groups.setdefault(key, set()).add(row['event'])
        phases_expected = ('shared', 'expert') if arm == 'A' else ('q', 't', 'expert')
        required_events = {'eligible', 'issue', 'done', 'final_reader', 'poll'}
        for token in (16, 17, 18, 19, 112, 113, 114, 115):
            for load in range(10):
                for phase in phases_expected:
                    if not required_events <= groups.get((token, load, phase), set()):
                        raise ValueError('missing phase observation')
    guard = fields(one(lines, 'T64BENCH,G3_MEMORY_GUARD,'), 'G3_MEMORY_GUARD')
    if guard != {'checks': '255', 'heap': 'ok', 'stack': 'ok'}:
        raise ValueError('runtime guard')
    token_lines = [line for line in lines if line.startswith('T64BENCH,G3_SUSTAINED_TOKEN,')]
    if len(token_lines) != 128 or len(expected) != 128:
        raise ValueError('token count')
    for i, (line, host) in enumerate(zip(token_lines, expected)):
        row = fields(line, 'G3_SUSTAINED_TOKEN')
        try:
            ok = (int(row['index']) == i == int(host[0]) and int(row['input']) == int(host[1])
                  and int(row['id']) == int(host[2]) and row['crc'].lower() == host[3].lower()
                  and int(row['ticks_per_sec']) == HZ and int(row['total_ticks']) > 0)
        except (KeyError, ValueError, IndexError):
            raise ValueError('malformed token') from None
        if not ok:
            raise ValueError('token or CRC mismatch at ' + str(i))
    done = fields(one(lines, 'T64BENCH,G3_SUSTAINED_DONE,'), 'G3_SUSTAINED_DONE')
    phases = 3 if arm == 'B' else 2
    required = {'tokens': 128, 'prompt': 128, 'kv_positions': 255,
                'synthetic': 0, 'transfers': 2550 * phases}
    try:
        if any(int(done[k]) != value for k, value in required.items()):
            raise ValueError('sustained completion mismatch')
        peak = int(done['rdram_highwater_bytes'])
    except (KeyError, ValueError):
        raise ValueError('invalid sustained completion') from None
    if not 0 < peak <= HARD_LIMIT:
        raise ValueError('runtime highwater')
    if arm == 'B':
        account = fields(one(lines, 'T64BENCH,G3_RING_RELEASE_ACCOUNT,'), 'G3_RING_RELEASE_ACCOUNT')
        checks = {'loads': 2550, 'transfers': 7650, 'pi_bytes': 255 * 13786880,
                  'max_in_flight': 1, 'in_flight': 0, 'front_slots': 3, 'tail_slots': 4,
                  'expert_slots': 3, 'front_bytes': 198144, 'tail_bytes': 685184,
                  'expert_bytes': 495360, 'ring_bytes': 4821248}
        try:
            if any(int(account[k]) != value for k, value in checks.items()):
                raise ValueError('release accounting mismatch')
        except (KeyError, ValueError):
            raise ValueError('invalid release accounting') from None
    return {'token_count': 128, 'guards': 255, 'highwater_bytes_reported': peak,
            'main_records': len(telemetry['main']) if telemetry is not None else None,
            'irq_records': len(telemetry['irq']) if telemetry is not None else None,
            'correctness_only': correctness_only, 'epoch_unverified': True,
            'physical_provenance_verified': False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log'); ap.add_argument('build'); ap.add_argument('expected_t75')
    ap.add_argument('--correctness-only', action='store_true',
                    help='ignore raw telemetry for correctness checks; never certify timing')
    args = ap.parse_args()
    identity = verify_build.verify(args.build)
    source = (Path(args.build) / verify_build.SOURCE / 'main.c').read_text()
    phases = 3 if identity['arm'] == 'B' else 2
    if ('chain.max_in_flight != 1 || chain.in_flight != 0' not in source or
            f'stream.transfers != stream.total_loads * {phases}u' not in source):
        raise ValueError('compiled source lacks required accounting checks')
    lock = json.loads(LOCK.read_text())
    expected = expected_file(args.expected_t75, lock['expected_t75_sha256'])
    print(json.dumps(parse(Path(args.log).read_text(), identity, expected, args.correctness_only), sort_keys=True))


if __name__ == '__main__':
    main()
