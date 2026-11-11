"""Compare independently verified SP DMA curve captures in Count ticks.

These are end-to-end CPU issue/poll timings, not isolated DMA service times.
Differences from 8 bytes are differences of medians, not a zero-DMA baseline.
Idle-adjusted medians are paired within each repetition and are not DMA service.
"""
import json
import re
import sys
from pathlib import Path
from verify import verify


def compare(raw_captures):
    if len(raw_captures) < 2:
        raise ValueError('at least two captures required')
    captures = [verify(raw) for raw in raw_captures]
    keys = [(r['size'], r['direction']) for r in captures[0]]
    if any([(r['size'], r['direction']) for r in rows] != keys for rows in captures[1:]):
        raise ValueError('incompatible captures')
    baselines = [{r['direction']: r['median_count'] for r in rows if r['size'] == 8} for rows in captures]
    return [{'size': size, 'direction': direction,
             'median_counts': [rows[i]['median_count'] for rows in captures],
             'delta_vs_8b_median_counts': [rows[i]['median_count'] - base[direction]
                                           for rows, base in zip(captures, baselines)],
             'idle_control_median_counts': [rows[i]['baseline_median_count'] for rows in captures],
             'paired_idle_adjusted_median_counts': [rows[i]['paired_idle_adjusted_median_count'] for rows in captures],
             'sample_min_count': min(rows[i]['min_count'] for rows in captures),
             'sample_max_count': max(rows[i]['max_count'] for rows in captures)}
            for i, (size, direction) in enumerate(keys)]


def compare_sessions(paths):
    """Require successful receipts with the same *uploaded* ROM hash.

    Receipt hashes describe the uploaded file, not a console ROM readback.
    """
    if len(paths) < 2:
        raise ValueError('at least two sessions required')
    dirs = [Path(path) for path in paths]
    receipts = [json.loads((path / 'receipt.json').read_text()) for path in dirs]
    hashes = [r.get('rom_sha256') for r in receipts]
    if (any(r.get('status') != 'transcript_crc_verified' for r in receipts)
            or any(not isinstance(h, str) or not re.fullmatch(r'[0-9a-f]{64}', h) for h in hashes)
            or len(set(hashes)) != 1):
        raise ValueError('unsuccessful or incompatible session receipts')
    return {'rom_sha256': hashes[0], 'rom_readback': 'not established by comparison',
            'captures': [str(path) for path in dirs],
            'rows': compare([(path / 'raw.log').read_bytes() for path in dirs])}


if __name__ == '__main__':
    print(json.dumps(compare_sessions(sys.argv[1:]), indent=2))
