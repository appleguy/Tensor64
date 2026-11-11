#!/usr/bin/env python3
"""Validate physical G3 in-situ probe captures and fit wall ticks per group."""
import argparse
from pathlib import Path
import hashlib
import json
import statistics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_capture(path):
    result = json.loads((path / 'result.json').read_text())
    if not result.get('passed') or len(result.get('tokens', [])) != 128 or result.get('errors'):
        raise ValueError(f'{path}: G3 token or CRC verification failed')
    inputs = json.loads((path / 'inputs.json').read_text())
    log = path / 'telemetry.txt'
    lines = log.read_text().splitlines()
    done = [x for x in lines if x.startswith('T64BENCH,G3_INSITU_DONE,')]
    if len(done) != 1:
        raise ValueError(f'{path}: missing probe completion')
    summary = dict(x.split('=', 1) for x in done[0].split(',')[2:])
    if int(summary['count']) != 32:
        raise ValueError(f'{path}: incomplete probe: {summary}')
    rows = []
    for line in lines:
        if not line.startswith('T64BENCH,G3_INSITU,'):
            continue
        r = {k: int(v) for k, v in (x.split('=', 1) for x in line.split(',')[2:])}
        i = len(rows)
        pair = i // 2
        expected_mode = (i + pair) & 1
        expected_repeat = 1 << ((pair // 2) & 3)
        if (r['index'] != i or r['mode'] != expected_mode or r['repeat'] != expected_repeat
                or r['groups'] != r['repeat'] * 128 or r['pass'] < 127 or r['errors']):
            raise ValueError(f'{path}: invalid sample {i}')
        if (r['pi_start'] != r['mode'] or r['pi_end'] != r['mode'] or
                (r['mode'] and r['transfers_start'] != r['transfers_end'])):
            raise ValueError(f'{path}: PI overlap not established for sample {i}')
        r['ticks'] = (r['end'] - r['start']) & 0xffffffff
        if not r['ticks']:
            raise ValueError(f'{path}: zero sample time')
        rows.append(r)
    if len(rows) != 32:
        raise ValueError(f'{path}: sample count {len(rows)}')
    return {'rom_sha256': inputs['rom_sha256'], 'inputs_sha256': sha(path / 'inputs.json'),
            'telemetry_sha256': sha(log), 'result_sha256': sha(path / 'result.json'),
            'capture_path': str(path), 'rejected': int(summary['rejected']), 'samples': rows}


def analyze(paths):
    runs = [read_capture(path) for path in paths]
    if len({r['rom_sha256'] for r in runs}) != 1:
        raise ValueError('captures use different ROMs')
    slopes = {'idle': [], 'stream': []}
    heldout = []
    for run, capture in enumerate(runs):
        by = {(r['mode'], r['repeat'], (r['index'] // 2) % 2): r for r in capture['samples']}
        for mode, name in enumerate(('idle', 'stream')):
            for trial in (0, 1):
                a, b = by[mode, 1, trial], by[mode, 8, trial]
                slope = (b['ticks'] - a['ticks']) / (b['groups'] - a['groups'])
                intercept = a['ticks'] - slope * a['groups']
                slopes[name].append(slope)
                for repeat in (2, 4):
                    row = by[mode, repeat, trial]
                    heldout.append({'run': run, 'mode': mode, 'trial': trial,
                                    'groups': row['groups'], 'measured_ticks': row['ticks'],
                                    'predicted_ticks': intercept + slope * row['groups']})
    means = {name: statistics.mean(values) for name, values in slopes.items()}
    return {'schema': 'tensor64-g3-insitu-gemv-pi-v1', 'evidence': 'PHYSICAL-CONSOLE-CAPTURE',
            'rom_sha256': runs[0]['rom_sha256'], 'capture_runs': runs,
            'mean_ticks_per_group': means, 'individual_ticks_per_group': slopes,
            'stream_minus_idle_ticks_per_group': means['stream'] - means['idle'],
            'heldout': heldout, 'isolated_legacy_ticks_per_group': 607.4505208333334,
            'scope': 'Live 512x512 paired G3 GEMV commands with live operands, repeated after the normal output is complete. CPU Count measures command wall time including SP DMA and queue overhead; it is not an exclusive resident-body or SP DMA occupancy measurement. Streaming samples require one uninterrupted runtime PI transfer; idle samples quiesce the runtime chain.'}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('capture', nargs=2, type=Path)
    args = ap.parse_args()
    print(json.dumps(analyze(args.capture), indent=2, sort_keys=True))
