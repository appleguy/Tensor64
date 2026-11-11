"""Compare independently verified SP DMA curve captures in Count ticks.

These are end-to-end CPU issue/poll timings, not isolated DMA service times.
"""
import json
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
    return [{'size': size, 'direction': direction,
             'median_counts': [rows[i]['median_count'] for rows in captures],
             'sample_min_count': min(rows[i]['min_count'] for rows in captures),
             'sample_max_count': max(rows[i]['max_count'] for rows in captures)}
            for i, (size, direction) in enumerate(keys)]


if __name__ == '__main__':
    print(json.dumps(compare([Path(path).read_bytes() for path in sys.argv[1:]]), indent=2))
