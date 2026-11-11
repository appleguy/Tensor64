"""Fit a piecewise sampler service curve from two pinned physical captures."""
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
from statistics import median

ROOT = Path('/Volumes/NVM/Tensor64-Private/working/g3_sampler_tick_probe/run-2')
SIZES = (2048, 4096, 8192, 12288, 16384, 16384, 12288, 8192, 4096, 2048)
TRAIN = (2048, 4096, 8192, 12288, 16384)
PATTERN = re.compile(r'T64BENCH,G3_SAMPLER,block=(\d+),n=(\d+),pattern=(\d+),rep=(\d+),ticks=(\d+),winner=(\d+)')


def capture(path):
    data = path.read_bytes()
    text = data.decode('utf-8')
    if 'T64BENCH,G3_SAMPLER_DONE,1' not in text or 'T64BENCH,G3_SAMPLER_FAIL,' in text or 'T64BENCH,CRASH,' in text:
        raise ValueError('capture incomplete or failed')
    samples, seen = {}, set()
    for m in PATTERN.finditer(text):
        block, n, pattern, rep, ticks, winner = map(int, m.groups())
        key = block, pattern, rep
        if (block >= len(SIZES) or n != SIZES[block] or pattern not in (0, 1) or rep not in range(9)
                or ticks <= 0 or winner != n // 2 or key in seen):
            raise ValueError('invalid or duplicate sample')
        seen.add(key)
        if rep:
            samples.setdefault((n, pattern), []).append(ticks)
    if len(seen) != 180:
        raise ValueError('incomplete capture')
    return {key: Fraction(median(values)) for key, values in samples.items()}, hashlib.sha256(data).hexdigest()


def predict(nodes, n):
    if n in nodes:
        return nodes[n]
    sizes = sorted(nodes)
    for lo, hi in zip(sizes, sizes[1:]):
        if lo < n < hi:
            return nodes[lo] + (nodes[hi] - nodes[lo]) * Fraction(n - lo, hi - lo)
    raise ValueError('outside measured range')


def leave_one_out_prediction(nodes, n):
    remaining = {size: value for size, value in nodes.items() if size != n}
    sizes = sorted(remaining)
    if len(sizes) < 2:
        raise ValueError('leave-one-size-out needs at least two remaining nodes')
    if n < sizes[0]:
        lo, hi = sizes[:2]
    elif n > sizes[-1]:
        lo, hi = sizes[-2:]
    else:
        return predict(remaining, n)
    return remaining[lo] + (remaining[hi] - remaining[lo]) * Fraction(n - lo, hi - lo)


def main():
    first, sha0 = capture(ROOT / 'guest-0.log')
    second, sha1 = capture(ROOT / 'guest-1.log')
    nodes = {n: first[n, 0] for n in TRAIN}
    heldout = []
    # Refit uses all measured sizes in the first capture.  Pattern 1 was not
    # fitted, and the entire second capture is an independent repeat; the
    # intermediate sizes are no longer held out as sizes after this refit.
    for capture_name, data in (('guest-0', first), ('guest-1', second)):
        for (n, pattern), measured in sorted(data.items()):
            if capture_name == 'guest-0' and pattern == 0:
                continue
            estimate = predict(nodes, n)
            heldout.append({'capture': capture_name, 'vocab': n, 'pattern': pattern,
                            'measured_ticks': float(measured), 'predicted_ticks': float(estimate),
                            'relative_error': float(abs(estimate - measured) / measured)})
    # All patterns and both runs at the excluded size are validation-only.
    # Endpoint sizes require extrapolation from the nearest two nodes.
    size_cv = []
    for n in TRAIN:
        estimate = leave_one_out_prediction(nodes, n)
        for capture_name, data in (('guest-0', first), ('guest-1', second)):
            for pattern in (0, 1):
                measured = data[n, pattern]
                size_cv.append({'vocab': n, 'capture': capture_name, 'pattern': pattern,
                                'mode': 'extrapolation' if n in (TRAIN[0], TRAIN[-1]) else 'interpolation',
                                'measured_ticks': float(measured), 'predicted_ticks': float(estimate),
                                'relative_error': float(abs(estimate - measured) / measured)})
    size_cv_max = {str(n): max(x['relative_error'] for x in size_cv if x['vocab'] == n) for n in TRAIN}
    # Preserve the pre-refit out-of-size validation; these points now train
    # the replacement curve, so they cannot be presented as held out again.
    old_nodes = {n: first[n, 0] for n in (2048, 8192, 16384)}
    prior_size_holdout = []
    for n in (4096, 12288):
        for pattern in (0, 1):
            measured = second[n, pattern]
            estimate = predict(old_nodes, n)
            prior_size_holdout.append({'vocab': n, 'pattern': pattern,
                                       'relative_error': float(abs(estimate - measured) / measured)})
    out = {'operation': 'sampler', 'model': 'piecewise linear median, cold rep excluded',
           'training_log': str(ROOT / 'guest-0.log'), 'training_sha256': sha0,
           'heldout_log': str(ROOT / 'guest-1.log'), 'heldout_sha256': sha1,
           'train_pattern': 0, 'heldout_split': 'pattern 1 in guest-0 and both patterns in guest-1; no sizes held out', 'nodes': {str(n): float(nodes[n]) for n in TRAIN},
           'heldout': heldout, 'leave_one_size_out': size_cv, 'leave_one_size_out_max_relative_error': size_cv_max, 'prior_fit_heldout_sizes': prior_size_holdout, 'max_relative_error': max(x['relative_error'] for x in heldout),
           'domain': 'synthetic one positive winner, other logits nonpositive, approximately one-third seen; isolated CPU',
           'limitation': 'all probed sizes used for fit; held-out input patterns are similar; data-dependent branches; not a bound or validation on real logits/history'}
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
