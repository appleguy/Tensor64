"""Summarize observed DMA rates per Count tick, without assuming a clock.

PI completion is polled after the last SP DMA; the observed interval can
include one extra SP transfer. SP rates include CPU issue and polling costs.
"""
import argparse
import json
import statistics
from pathlib import Path
from verify import verify


def summarize(raw):
    rows = verify(raw)['samples']
    result = {}
    for mode in range(3):
        samples = [r for r in rows if r['mode'] == mode]
        pi = [65536 / r['pi_observed_count'] for r in samples]
        entry = {'pi_bytes_per_count_median': statistics.median(pi),
                 'pi_bytes_per_count_range': [min(pi), max(pi)]}
        if mode:
            sp = [4096 * r['sp_transfers'] / r['sp_count'] for r in samples]
            entry.update(sp_bytes_per_count_median=statistics.median(sp),
                         sp_bytes_per_count_range=[min(sp), max(sp)])
        result[str(mode)] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_log', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.raw_log.read_bytes()), indent=2))


if __name__ == '__main__':
    main()
