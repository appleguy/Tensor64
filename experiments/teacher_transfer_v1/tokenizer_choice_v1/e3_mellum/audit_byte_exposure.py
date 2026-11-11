"""Compare complete paired progress ledgers against a predeclared byte dose."""
import argparse
import json
from pathlib import Path


def audit(left, right, expected_steps, expected_bytes, tolerance=0.01):
    if expected_steps <= 0 or expected_bytes <= 0 or not 0 <= tolerance <= .01:
        raise ValueError('invalid locked exposure or tolerance')
    if len(left) != expected_steps or len(right) != expected_steps:
        raise ValueError('missing or extra progress records')
    totals = [0, 0]
    for step, pair in enumerate(zip(left, right), 1):
        entries = []
        for i, row in enumerate(pair):
            if row['step'] != step:
                raise ValueError('progress must contain every step exactly once')
            e = row['e3v2']
            n = e['bytes']
            if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
                raise ValueError('invalid byte count')
            totals[i] += n
            if e['total_bytes'] != totals[i]:
                raise ValueError('invalid cumulative byte count')
            for key in ('update_document_sha256', 'document_stream_sha256'):
                digest = e[key]
                if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                    raise ValueError('invalid document digest')
            entries.append(e)
        if any(entries[0][key] != entries[1][key] for key in
               ('bytes', 'update_document_sha256', 'document_stream_sha256')):
            raise ValueError(f'paired exposure mismatch at step {step}')
    if abs(totals[0] - expected_bytes) > tolerance * expected_bytes:
        raise ValueError('byte dose outside locked tolerance')
    return totals[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('p16', type=Path)
    ap.add_argument('c16', type=Path)
    ap.add_argument('--expected-steps', type=int, required=True)
    ap.add_argument('--expected-bytes', type=int, required=True)
    args = ap.parse_args()
    def read(path):
        with path.open(encoding='utf8') as f:
            return [json.loads(line) for line in f if line.strip()]
    total = audit(read(args.p16), read(args.c16), args.expected_steps, args.expected_bytes)
    print(f'paired byte exposure passed: {total} bytes')


if __name__ == '__main__':
    main()
