"""Validate a CPU probe transcript; this does not establish physical provenance."""
import argparse
import hashlib
import json
import re
import zlib
from pathlib import Path

from analysis import summarize
from gen_probe import SCHEMA, build_spec, canonical, order, roles


def fields(line, kind, names):
    prefix = f'T64CPU,{kind},'
    if not line.startswith(prefix) or not line.endswith('\n') or '\r' in line:
        raise ValueError('malformed or truncated record')
    parts = [x.split('=', 1) for x in line[len(prefix):-1].split(',')]
    if any(len(x) != 2 for x in parts):
        raise ValueError('malformed field')
    result = dict(parts)
    if len(result) != len(parts) or set(result) != set(names.split()):
        raise ValueError('missing, duplicate or unexpected field')
    return result


def number(value, base=10):
    if not re.fullmatch(r'[0-9]+' if base == 10 else r'[0-9a-f]{8}', value):
        raise ValueError('invalid integer')
    n = int(value, base)
    if n > 0xffffffff:
        raise ValueError('integer overflow')
    return n


def verify(raw, spec, build_id):
    if spec['schema'] != SCHEMA:
        raise ValueError('wrong case schema')
    lines = raw.decode('utf-8', errors='strict').splitlines(keepends=True)
    positions = [i for i, line in enumerate(lines) if line.startswith('T64CPU,')]
    if not positions or positions != list(range(positions[0], positions[-1] + 1)):
        raise ValueError('missing or interleaved transcript')
    records = lines[positions[0]:positions[-1] + 1]
    start = fields(records[0], 'START', 'schema build case_sha seed reps cases prid memory vi_off pi pi_end')
    digest = hashlib.sha256(canonical(spec)).hexdigest()
    if (start['schema'] != SCHEMA or start['build'] != build_id or start['case_sha'] != digest
            or number(start['seed']) != spec['seed'] or number(start['reps']) != spec['reps']
            or number(start['cases']) != len(spec['cases']) or number(start['memory']) != 8388608
            or start['vi_off'] != '1' or start['pi'] != start['pi_end']):
        raise ValueError('start metadata mismatch')
    number(start['prid'], 16)
    pi = start['pi'].split(':')
    if len(pi) != 4 or any(number(x) > limit for x, limit in zip(pi, (255, 255, 15, 3))):
        raise ValueError('invalid PI fields')
    expected = [(rep, ci, role) for rep in range(spec['reps'])
                for ci in order(rep, len(spec['cases'])) for role in roles(rep, ci)]
    if len(records) != len(expected) + 2:
        raise ValueError('sample count mismatch')
    values, addresses = {}, {}
    for seq, (rep, ci, role) in enumerate(expected):
        row = fields(records[seq + 1], 'SAMPLE', 'seq rep case role start end ticks value status pc data')
        if (number(row['seq']), number(row['rep']), number(row['case']), row['role']) != (seq, rep, ci, role):
            raise ValueError('sample order mismatch')
        begin, end, ticks = (number(row[k]) for k in ('start', 'end', 'ticks'))
        if ticks != ((end - begin) & 0xffffffff) or not 0 < ticks < 0x40000000:
            raise ValueError('invalid counter delta')
        case = spec['cases'][ci]
        if number(row['value']) != spec['kernels'][case[role]]['expected'] or row['status'] != '1':
            raise ValueError('guest oracle failure')
        pc, data = number(row['pc'], 16), number(row['data'], 16)
        if pc >> 29 != (5 if case['code'] == 'uncached' else 4) or data >> 29 != (5 if case['data'] == 'uncached' else 4):
            raise ValueError('wrong address segment')
        for key, address in ((case[role], pc & 0x1fffffff), ('data', data & 0x1fffffff)):
            if key in addresses and addresses[key] != address:
                raise ValueError('inconsistent address')
            addresses[key] = address
        values[rep, ci, role] = (begin, end)
    done = fields(records[-1], 'DONE', 'samples errors crc32')
    if number(done['samples']) != len(expected) or done['errors'] != '0':
        raise ValueError('guest reported failure')
    if number(done['crc32'], 16) != zlib.crc32(''.join(records[:-1]).encode()):
        raise ValueError('CRC mismatch')
    cases = []
    for case in spec['cases']:
        ci = case['id']
        stats = summarize([(values[rep, ci, 'null'], values[rep, ci, 'case'])
                           for rep in range(spec['reps'])])
        cases.append({'case': case['name'], 'paired_count_ticks': stats})
    return {'evidence': 'UNBOUND transcript; not physical calibration',
            'capture_sha256': hashlib.sha256(raw).hexdigest(), 'case_sha256': digest,
            'build_id': build_id, 'samples': len(expected), 'cases': cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--case-list', type=Path, required=True)
    parser.add_argument('--build-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.capture.read_bytes(), json.loads(args.case_list.read_bytes()), args.build_id)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, sort_keys=True)
        output.write('\n')
    print(f"validated {result['samples']} samples; provenance remains unbound")


if __name__ == '__main__':
    main()
