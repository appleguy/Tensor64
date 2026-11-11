"""Fit isolated cache invalidation primitive; not the G3 instrumented wrapper."""
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
from statistics import median

ROOT = Path('/Volumes/NVM/Tensor64-Private/working/g3_cache_tick_probe/run-1')
SIZES = (64, 128, 256, 512, 512, 256, 128, 64)
TRAIN = (64, 256, 512)
LINE = re.compile(r'T64BENCH,G3_CACHE,block=(\d+),n=(\d+),pattern=(\d+),rep=(\d+),ticks=(\d+)')


def read_capture(path):
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    if ('T64BENCH,G3_CACHE_DONE,1' not in text or 'T64BENCH,G3_CACHE_FAIL,' in text
            or 'T64BENCH,CRASH,' in text):
        raise ValueError('capture incomplete or failed')
    seen, values = set(), {}
    for m in LINE.finditer(text):
        block, n, pattern, rep, ticks = map(int, m.groups())
        key = (block, pattern, rep)
        if (block >= len(SIZES) or n != SIZES[block] or pattern not in (0, 1)
                or rep not in range(9) or ticks <= 0 or key in seen):
            raise ValueError('invalid sample')
        seen.add(key)
        if rep:
            values.setdefault((n, pattern), []).append(ticks)
    if len(seen) != 144:
        raise ValueError('incomplete sample set')
    return {key: Fraction(median(samples)) for key, samples in values.items()}, hashlib.sha256(raw).hexdigest()


def fit(nodes):
    n = len(nodes)
    xs, ys = list(nodes), list(nodes.values())
    slope = Fraction(n * sum(x*y for x, y in nodes.items()) - sum(xs)*sum(ys),
                     n * sum(x*x for x in xs) - sum(xs)**2)
    return (sum(ys) - slope * sum(xs)) / n, slope


def main():
    train, hash0 = read_capture(ROOT / 'guest-0.log')
    other, hash1 = read_capture(ROOT / 'guest-1.log')
    intercept, slope = fit({n: train[n, 0] for n in TRAIN})
    heldout = []
    for capture, values in (('guest-0', train), ('guest-1', other)):
        for (n, pattern), measured in sorted(values.items()):
            if capture == 'guest-0' and pattern == 0 and n in TRAIN:
                continue
            estimate = intercept + slope * n
            heldout.append({'capture': capture, 'bytes': n, 'pattern': pattern,
                            'measured_ticks': float(measured), 'predicted_ticks': float(estimate),
                            'relative_error': float(abs(estimate-measured)/measured)})
    print(json.dumps({'operation': 'cache_invalidate_primitive',
                      'train_log': str(ROOT / 'guest-0.log'), 'train_sha256': hash0,
                      'heldout_log': str(ROOT / 'guest-1.log'), 'heldout_sha256': hash1,
                      'training_sizes_bytes': TRAIN, 'heldout_size_bytes': 128,
                      'train_pattern': 0, 'model': 'affine least squares on warm per-size medians',
                      'intercept_ticks': float(intercept), 'slope_ticks_per_byte': float(slope),
                      'heldout': heldout,
                      'max_relative_error': max(row['relative_error'] for row in heldout),
                      'domain': 'isolated data_cache_hit_invalidate, cached clean lines; synthetic aligned buffer',
                      'limitation': 'includes clock-read overhead; excludes kernel_cache_inv telemetry wrapper, ISR and concurrent RSP DMA; not a full event service price'},
                     indent=2, sort_keys=True))

if __name__ == '__main__':
    main()
