#!/usr/bin/env python3
"""Compare the completed Ares SRAM token log to the native W8 oracle."""
import argparse
import hashlib
import json
import re
from pathlib import Path

TOKEN = re.compile(r'T64BENCH,FALCON_TOKEN,n=(\d+),id=(\d+),logits_crc=([0-9a-fA-F]{8})')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sram', type=Path, required=True)
    ap.add_argument('--expected', type=Path, required=True)
    ap.add_argument('--rom', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    data = args.sram.read_bytes()
    if len(data) != 32768 or data[:8] != b'T64LOG01':
        raise ValueError('not a Falcon SRAM log')
    size = int.from_bytes(data[8:12], 'big')
    if size > len(data) - 16:
        raise ValueError('invalid SRAM log length')
    log = data[16:16 + size].decode('utf-8', errors='replace')
    got = [(int(n), int(i), crc.lower()) for n, i, crc in TOKEN.findall(log)]
    want = [(int(row[0]), int(row[1]), row[2].lower())
            for line in args.expected.read_text().splitlines() if (row := line.split())][:32]
    if (len(want) != 32 or len(got) != 32 or
            [row[0] for row in got] != list(range(32)) or
            [row[0] for row in want] != list(range(32)) or
            'T64BENCH,SMOL_RUN_DONE,1' not in log):
        raise RuntimeError(f'run not complete: {len(got)} token rows; refusing partial result')
    first = next(({'index': i, 'expected': want[i], 'actual': got[i]}
                  for i in range(32) if got[i] != want[i]), None)
    with args.rom.open('rb') as rom:
        sha = hashlib.file_digest(rom, 'sha256').hexdigest()
    result = {'ids_match': sum(a[1] == b[1] for a, b in zip(got, want)),
              'crc_match': sum(a[2] == b[2] for a, b in zip(got, want)),
              'first_divergence': first, 'rom_sha256': sha}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    if first is not None:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
