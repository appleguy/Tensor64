#!/usr/bin/env python3
"""Compare physical, teacher-forced SD rows/tokens against the full host replay."""
import argparse
from pathlib import Path


def records(text, prefix):
    result = []
    for line in text.splitlines():
        if line.startswith(prefix):
            result.append(dict(field.split('=', 1) for field in line[len(prefix):].split(',') if '=' in field))
    return sorted(result, key=lambda r: int(r.get('j', r.get('i', '-1'))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('telemetry', type=Path)
    p.add_argument('expected_rows', type=Path, help='4x8x34 rows independently extracted from the source bank')
    p.add_argument('replay', type=Path, help='full host decoder replay of those rows')
    a = p.parse_args()
    text = a.telemetry.read_text()
    rows = records(text, 'T64BENCH,X5_ENGRAM_ROWS,')
    toks = records(text, 'T64BENCH,E2E_TOK,')
    if len(rows) != 4 or len(toks) != 4:
        raise ValueError(f'expected four rows/tokens, got {len(rows)}/{len(toks)}')
    if b''.join(bytes.fromhex(r['rows']) for r in rows) != a.expected_rows.read_bytes():
        raise ValueError('physical SD rows differ from independent synthetic bank extraction')
    expected = [line.split() for line in a.replay.read_text().splitlines() if line.strip()]
    if len(expected) != 4 or any(len(e) != 7 for e in expected):
        raise ValueError('expected four host replay lines')
    for j, (r, t, e) in enumerate(zip(rows, toks, expected)):
        if int(r['j']) != j or int(t['i']) != j or int(t['id']) != int(e[0]) or t['crc'].lower() != e[1].lower():
            raise ValueError(f'token/logit CRC mismatch at {j}: guest={t}, host={e}')
        for field, want in zip(('x_before_crc', 'k_q6_crc', 'v_q6_crc', 'x_after_crc'), e[2:6]):
            if r[field].lower() != want.lower():
                raise ValueError(f'{field} mismatch at {j}: {r[field]} != {want}')
        print(f'{j}: id={t["id"]} logits_crc={t["crc"]} rows and intermediate CRCs match')
    print('PASS: synthetic/untrained, physical SD, teacher-forced ctx128 (not sustained generation)')


if __name__ == '__main__':
    main()
