"""Fit the four v29 PROFILE intervals, and check an independent capture.

This models the profiled serial CPU wall intervals, not a full frame or
independent CPU, RSP and DMA service times. No optimization extrapolation to
other band counts, implementations or overlaps follows from these counters.
"""
import argparse
import json
import re
from pathlib import Path
from statistics import median

from .resource_dag import Task, schedule_tasks

FIELDS = ('macro', 'fine', 'texture', 'paint_flush')
PATTERN = re.compile(
    r'LIFE,PROFILE,frames=(\d+),bands=(\d+),macro_ticks_per_frame=(\d+),'
    r'fine_ticks_per_frame=(\d+),texture_ticks_per_frame=(\d+),'
    r'paint_flush_ticks_per_frame=(\d+)')


def read_profile(path, bands):
    rows = []
    for match in PATTERN.finditer(Path(path).read_text(errors='replace')):
        frame, count, *ticks = map(int, match.groups())
        if count == bands and frame >= 48:
            rows.append(ticks)
    if not rows:
        raise ValueError(f'no matching PROFILE records in {path}')
    return rows


def evaluate(train_path, heldout_path, bands=10):
    if Path(train_path).resolve() == Path(heldout_path).resolve():
        raise ValueError('training and held-out captures must differ')
    train, heldout = read_profile(train_path, bands), read_profile(heldout_path, bands)
    fitted = [round(median(row[i] for row in train)) for i in range(len(FIELDS))]
    tasks = [Task(name, fitted[i], ('cpu',), (() if i == 0 else (FIELDS[i-1],)))
             for i, name in enumerate(FIELDS)]
    prediction = schedule_tasks(tasks, {'cpu': 1}).makespan_ticks
    observations = [sum(row) for row in heldout]
    heldout_median = median(observations)
    if heldout_median <= 0:
        raise ValueError('held-out profiled duration must be positive')
    return {'evidence': 'SIM-CALIBRATED', 'scope': 'sum of four profiled wall intervals, not full frame',
            'physical_evidence': 'MEASURED-PHYS',
            'train_capture': str(train_path), 'heldout_capture': str(heldout_path),
            'bands': bands, 'train_windows': len(train), 'heldout_windows': len(heldout),
            'fitted_ticks': dict(zip(FIELDS, fitted)), 'tick_profiled_ticks_per_frame': prediction,
            'heldout_median_ticks_per_frame': heldout_median,
            'heldout_error_percent': (prediction - heldout_median) * 100 / heldout_median}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('heldout', type=Path)
    parser.add_argument('--bands', type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.train, args.heldout, args.bands), indent=2))


if __name__ == '__main__':
    main()
