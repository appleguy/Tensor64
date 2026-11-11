#!/usr/bin/env python3
"""Validate four sustained physical runs and summarize token observations."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path, help='directory containing runA1, runB1, runB2, runA2')
    ap.add_argument('output', type=Path, help='existing preparation JSON to update')
    args = ap.parse_args()
    report = json.loads(args.output.read_text())
    runs, reference, summaries = [], None, {}
    for tag in ('A1', 'B1', 'B2', 'A2'):
        root = args.root / ('run' + tag)
        result = json.loads((root / 'result.json').read_text())
        inputs = json.loads((root / 'inputs.json').read_text())
        tokens = result['tokens']
        if not result['passed'] or result['mismatches'] or result['errors'] or len(tokens) != 128:
            raise ValueError(f'{tag}: physical exactness failure')
        identity = [(row['index'], row['input'], row['id'], row['crc'].lower()) for row in tokens]
        if [int(row[0]) for row in identity] != list(range(128)):
            raise ValueError(f'{tag}: token order')
        if reference is None: reference = identity
        if identity != reference: raise ValueError(f'{tag}: token IDs or CRCs differ across builds')
        hz = {int(row['ticks_per_sec']) for row in tokens}
        if len(hz) != 1 or next(iter(hz)) <= 0: raise ValueError(f'{tag}: inconsistent clock')
        ticks = sum(int(row['total_ticks']) for row in tokens)
        record = {'run':tag, 'capture_path':str(root), 'rom_sha256':inputs['rom_sha256'],
                  'guest_log_sha256':sha(root/'guest_usb.log'), 'tokens_exact':128,
                  'total_ticks':ticks, 'ticks_per_second':next(iter(hz)),
                  'ms_per_token':ticks * 1000 / (128 * next(iter(hz)))}
        expected = report['builds']['instrumented' if tag[0]=='A' else 'plain']['rom_sha256']
        if record['rom_sha256'] != expected: raise ValueError(f'{tag}: unexpected ROM')
        if tag[0]=='A':
            trace, summary = root/'edge_trace.json', root/'token_summary.json'
            subprocess.run([sys.executable, str(Path(__file__).with_name('edge_trace.py')),
                            str(root/'guest_usb.log'), str(trace), '--require-complete',
                            '--token-summary', str(summary)], check=True)
            summaries[tag] = json.loads(summary.read_text())
            record['trace_sha256'] = sha(trace)
        runs.append(record)
    a = [r['ms_per_token'] for r in runs if r['run'].startswith('A')]
    b = [r['ms_per_token'] for r in runs if r['run'].startswith('B')]
    report.update(status='partial', console_reservation=None, runs=runs,
                  per_token_boundaries=summaries,
                  instrumented_vs_plain_ms_per_token={'instrumented_mean':sum(a)/2,
                      'plain_mean':sum(b)/2,'difference':sum(a)/2-sum(b)/2},
                  remaining=['RSP group and SP DMA execution boundaries',
                             'physical 8/128/256-byte and unmatched-stride SP DMA geometry probes'])
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__': main()
