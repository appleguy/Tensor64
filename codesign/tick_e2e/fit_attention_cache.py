"""Fit the physical G3 cache wrapper, with held-out 1024-byte inputs."""
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
from statistics import median
from .fit_cache_invalidate import fit

ROOT = Path('/Volumes/NVM/Tensor64-Private/working/g3_attention_cache_probe/run-1')
SIZES = (512, 1024, 2048, 4096, 4096, 2048, 1024, 512)
TRAIN = (512, 2048, 4096)
LINE = re.compile(r'T64BENCH,G3_ATTNCACHE,block=(\d+),n=(\d+),pattern=(\d+),mode=(\d+),rep=(\d+),ticks=(\d+)')


def capture(path):
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    if 'T64BENCH,G3_ATTNCACHE_DONE,1' not in text or 'T64BENCH,G3_ATTNCACHE_FAIL,' in text or 'T64BENCH,CRASH,' in text:
        raise ValueError('capture incomplete or failed')
    seen, values = set(), {}
    for match in LINE.finditer(text):
        block, n, pattern, mode, rep, ticks = map(int, match.groups())
        key = block, pattern, mode, rep
        if (block >= len(SIZES) or n != SIZES[block] or pattern not in (0, 1) or mode not in (0, 1)
                or rep not in range(9) or ticks <= 0 or key in seen):
            raise ValueError('invalid or duplicate sample')
        seen.add(key)
        if rep:
            values.setdefault((n, pattern, mode), []).append(ticks)
    if len(seen) != 288:
        raise ValueError('incomplete capture')
    return {key: Fraction(median(v)) for key, v in values.items()}, hashlib.sha256(raw).hexdigest()


def main():
    train, sha0 = capture(ROOT / 'guest-0.log')
    second, sha1 = capture(ROOT / 'guest-1.log')
    models = {}
    for mode in (0, 1):
        for pattern in (0, 1):
            intercept, slope = fit({n: train[n, pattern, mode] for n in TRAIN})
            heldout = []
            for run, values in (('guest-0', train), ('guest-1', second)):
                for n in SIZES[:4]:
                    if run == 'guest-0' and n in TRAIN:
                        continue
                    measured = values[n, pattern, mode]
                    predicted = intercept + slope * n
                    heldout.append({'capture': run, 'bytes': n, 'measured_ticks': float(measured),
                                    'predicted_ticks': float(predicted),
                                    'relative_error': float(abs(predicted - measured) / measured)})
            models[f'{mode}:{pattern}'] = {'intercept_ticks': float(intercept),
                                         'slope_ticks_per_byte': float(slope),
                                         'heldout': heldout,
                                         'max_relative_error': max(x['relative_error'] for x in heldout)}
    source = Path(__file__).resolve().parents[2] / 'benchmarks/n64/heldout_x5_v6/x5v6_main.c'
    rom = ROOT / 'g3_attention_cache_probe.z64'
    rom_sha = hashlib.sha256(rom.read_bytes()).hexdigest()
    if rom_sha != (ROOT / 'rom_sha256.txt').read_text().strip():
        raise ValueError('ROM digest mismatch')
    out = {'operation': 'kernel_cache_inv', 'rom_path': str(rom), 'rom_sha256': rom_sha,
           'wrapper_source': 'benchmarks/n64/heldout_x5_v6/x5v6_main.c',
           'wrapper_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'train_log': str(ROOT / 'guest-0.log'), 'train_sha256': sha0,
           'heldout_log': str(ROOT / 'guest-1.log'), 'heldout_sha256': sha1,
           'training_sizes_bytes': TRAIN, 'heldout_size_bytes': 1024,
           'model': 'affine least squares on warm per-size medians; independent mode/cache-state models',
           'patterns': {'0': 'clean lines invalid before call', '1': 'clean lines present before call'},
           'modes': {'0': 'x5t off', '1': 'x5t on'}, 'models': models,
           'domain': 'isolated production kernel_cache_inv code, synthetic aligned buffer and trace state',
           'limitation': 'includes clock-read overhead; synthetic buffer/trace layout; excludes concurrent RSP DMA and ISR; cache state must be selected explicitly'}
    print(json.dumps(out, indent=2, sort_keys=True))

if __name__ == '__main__':
    main()
