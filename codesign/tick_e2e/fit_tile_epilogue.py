"""Fit isolated G3 tile unpack/scale using held-out 32-row measurements."""
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
from statistics import median
from .fit_cache_invalidate import fit

ROOT = Path('/Volumes/NVM/Tensor64-Private/working/g3_tile_epilogue_probe/run-1')
SIZES = (8, 16, 32, 64, 64, 32, 16, 8)
TRAIN = (8, 16, 64)
LINE = re.compile(r'T64BENCH,G3_EPI,block=(\d+),n=(\d+),pattern=(\d+),rep=(\d+),ticks=(\d+)')


def capture(path):
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    if 'T64BENCH,G3_EPI_DONE,1' not in text or 'T64BENCH,G3_EPI_FAIL,' in text or 'T64BENCH,CRASH,' in text:
        raise ValueError('capture incomplete or failed')
    seen, values = set(), {}
    for match in LINE.finditer(text):
        block, n, pattern, rep, ticks = map(int, match.groups())
        key = block, pattern, rep
        if (block >= len(SIZES) or n != SIZES[block] or pattern not in (0, 1) or
                rep not in range(9) or ticks <= 0 or key in seen):
            raise ValueError('invalid or duplicate sample')
        seen.add(key)
        if rep:
            values.setdefault((n, pattern), []).append(ticks)
    if len(seen) != 144:
        raise ValueError('incomplete capture')
    return {key: Fraction(median(v)) for key, v in values.items()}, hashlib.sha256(raw).hexdigest()


def main():
    train, sha0 = capture(ROOT / 'guest-0.log')
    second, sha1 = capture(ROOT / 'guest-1.log')
    intercept, slope = fit({n: train[n, 0] for n in TRAIN})
    heldout = []
    for run, values in (('guest-0', train), ('guest-1', second)):
        for n in SIZES[:4]:
            for pattern in (0, 1):
                if run == 'guest-0' and n in TRAIN and pattern == 0:
                    continue
                measured = values[n, pattern]
                predicted = intercept + slope * n
                heldout.append({'capture': run, 'rows': n, 'pattern': pattern,
                                'measured_ticks': float(measured), 'predicted_ticks': float(predicted),
                                'relative_error': float(abs(predicted - measured) / measured)})
    rom = ROOT / 'g3_tile_epilogue_probe.z64'
    rom_sha = hashlib.sha256(rom.read_bytes()).hexdigest()
    if rom_sha != (ROOT / 'rom_sha256.txt').read_text().strip():
        raise ValueError('ROM digest mismatch')
    repo = Path(__file__).resolve().parents[2]
    sources = ('benchmarks/n64/heldout_x5_v6/x5v6_common.h',
               'benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h')
    out = {'operation': 'tile_epilogue', 'train_log': str(ROOT / 'guest-0.log'), 'train_sha256': sha0,
           'heldout_log': str(ROOT / 'guest-1.log'), 'heldout_sha256': sha1,
           'rom_path': str(rom), 'rom_sha256': rom_sha,
           'source_sha256': {p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in sources},
           'training_rows': TRAIN, 'heldout_rows': 32, 'train_pattern': 0,
           'model': 'affine least squares on warm per-size medians',
           'intercept_ticks': float(intercept), 'slope_ticks_per_row': float(slope),
           'heldout': heldout, 'max_relative_error': max(x['relative_error'] for x in heldout),
           'domain': 'isolated tile unpack/float-scale, cold aligned synthetic input; two simple exact scales',
           'limitation': 'includes clock-read overhead; synthetic inputs, code layout and isolated CPU; excludes concurrent RSP DMA, ISR and cache invalidation'}
    print(json.dumps(out, indent=2, sort_keys=True))

if __name__ == '__main__':
    main()
