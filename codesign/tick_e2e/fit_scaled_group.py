"""Fit the scaled-group stopwatch from two physical captures."""
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path('/Volumes/NVM/Tensor64-Private/working/rsp_scaled_group_probe/t64-probe-console-20261110')
ROM = Path(__file__).resolve().parents[2] / 'benchmarks/n64/rsp_scaled_group_probe/rsp_scaled_group_probe.z64'
SIZES = (64, 256, 1024)
# Independently checked in Ares against the ROM's CPU arithmetic oracle.
CRCS = ('3f45aabf', 'deafc5e4', '2d29806c', '3540aa07')


def read_capture(path):
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    digest = hashlib.sha256(ROM.read_bytes()).hexdigest()
    if text.count('ROM_SHA256=' + digest) != 1 or text.count('T64RSP,DONE,ok=1') != 1 or 'T64BENCH,CRASH,' in text:
        raise ValueError('bad digest or incomplete capture')
    expected = []
    for fixture in range(4):
        expected.extend((fixture, 0, length, 3, size) for length, size in enumerate(SIZES))
        for arm in (1, 2):
            for size in SIZES:
                expected.extend((fixture, arm, trial, variant, size) for trial, variant in enumerate((0, arm, arm, 0)))
    rows = []
    for line in text.splitlines():
        if not line.startswith('T64RSP,SAMPLE,'):
            continue
        row = dict(part.split('=', 1) for part in line.split(',')[2:])
        fixture, phase, trial, variant, size, ticks, errors = (int(row[k]) for k in ('fixture', 'phase', 'trial', 'variant', 'tiles', 'ticks', 'errors'))
        if fixture not in range(4) or variant not in range(4) or errors or ticks <= 0 or (variant != 3 and row['hash'] != CRCS[fixture]):
            raise ValueError('invalid sample or CRC')
        rows.append((fixture, phase, trial, variant, size, ticks))
    if [r[:5] for r in rows] != expected:
        raise ValueError('missing, duplicated or out-of-order sample')
    return rows, hashlib.sha256(raw).hexdigest()


def main():
    captures = [read_capture(ROOT / f'guest-{i}.log') for i in range(2)]
    def deltas(rows, fixture, size):
        base = median(r[5] for r in rows if r[0] == fixture and r[3] == 0 and r[4] == size)
        empty = median(r[5] for r in rows if r[0] == fixture and r[3] == 3 and r[4] == size)
        return base-empty
    # Train on fixture 0 and endpoints of run 0; compare unseen size/fixtures/runs.
    train = captures[0][0]
    lo, hi = deltas(train, 0, 64), deltas(train, 0, 1024)
    slope = (hi-lo)/960
    intercept = lo-64*slope
    held = []
    for run, (rows, _) in enumerate(captures):
        for fixture in range(4):
            for size in SIZES:
                if run == 0 and fixture == 0 and size in (64, 1024):
                    continue
                measured = deltas(rows, fixture, size)
                predicted = intercept+slope*size
                held.append({'run': run, 'fixture': fixture, 'iterations': size,
                             'measured_delta_ticks': measured, 'predicted_delta_ticks': predicted,
                             'absolute_error_ticks': abs(predicted-measured)})
    print(json.dumps({'schema': 'tensor64-scaled-group-v1', 'label': 'PHYSICAL-CONSOLE-CAPTURE',
                      'capture_path': str(ROOT), 'rom_sha256': hashlib.sha256(ROM.read_bytes()).hexdigest(),
                      'log_sha256': [x[1] for x in captures], 'training_iterations': [64, 1024],
                      'heldout_iterations': 256, 'intercept_ticks': intercept, 'ticks_per_group': slope,
                      'max_heldout_absolute_error_ticks': max(x['absolute_error_ticks'] for x in held), 'heldout': held,
                      'method': 'Full production-extracted scaled-i4 group body, four 8-row tiles per group; subtract empty control medians; fit endpoint sizes on first fixture and run.',
                      'limitation': 'Synthetic resident inputs; CPU Count wall time; excludes DMA, group setup, contention and interrupts.'}, indent=2, sort_keys=True))

if __name__ == '__main__':
    main()
