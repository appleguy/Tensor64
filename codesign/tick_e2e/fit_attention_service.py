"""Fit physical attention service probe; 128 iterations and second run held out."""
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
from statistics import median
from .fit_cache_invalidate import fit

ROOT = Path('/Volumes/NVM/Tensor64-Private/working/rsp_attention_service_probe/t64-probe-console-20261110-r2')
SIZES = (32, 64, 128, 256, 256, 128, 64, 32)
TRAIN = (32, 64, 256)
LINE = re.compile(r'T64BENCH,ATTNSVC,block=(\d+),n=(\d+),pattern=(\d+),arm=(\d+),rep=(\d+),ticks=(\d+),crc=([0-9a-f]{8})')


def read_capture(path):
    import zlib
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    if 'T64BENCH,ATTNSVC_DONE,1' not in text or 'T64BENCH,ATTNSVC_FAIL,' in text or 'T64BENCH,CRASH,' in text:
        raise ValueError('capture incomplete or failed')
    values, seen = {}, set()
    for match in LINE.finditer(text):
        b, n, p, a, r, ticks = map(int, match.groups()[:6])
        crc = int(match.group(7), 16)
        key = b, p, a, r
        if b >= len(SIZES) or n != SIZES[b] or p not in range(2) or a not in range(5) or r not in range(9) or ticks <= 0 or key in seen:
            raise ValueError('invalid sample')
        expected = (bytes((i*13+p*47+1)&255 for i in range(128)) if a == 1 else bytes(256) if a == 2 else bytes((i*7+p*31+3)&255 for i in range(256 if a == 3 else 512)) if a >= 3 else bytes(512))
        if zlib.crc32(expected) != crc:
            raise ValueError('output CRC mismatch')
        seen.add(key)
        if r:
            values.setdefault((n, p, a), []).append(ticks)
    if len(seen) != 720:
        raise ValueError('incomplete sample set')
    return {k: Fraction(median(v)) for k, v in values.items()}, hashlib.sha256(raw).hexdigest()


def main():
    captures = [read_capture(ROOT / f'guest-{i}.log') for i in range(2)]
    rom_sha = hashlib.sha256((ROOT / 'rsp_attention_service_probe.z64').read_bytes()).hexdigest()
    if rom_sha != (ROOT / 'rom_sha256.txt').read_text().strip():
        raise ValueError('ROM digest mismatch')
    arms = {}
    for arm, name in enumerate(('ka_vector_load', 'ko_init', 'output_256', 'output_512'), 1):
        train = captures[0][0]
        intercept, slope = fit({n: train[n, 0, arm] - train[n, 0, 0] for n in TRAIN})
        held = []
        for run, (values, _) in enumerate(captures):
            for n in sorted(set(SIZES)):
                for pattern in range(2):
                    if run == 0 and pattern == 0 and n in TRAIN:
                        continue
                    measured = values[n, pattern, arm] - values[n, pattern, 0]
                    predicted = intercept + slope*n
                    held.append({'run': run, 'iterations': n, 'pattern': pattern, 'measured_delta_ticks': float(measured), 'predicted_delta_ticks': float(predicted), 'absolute_error_ticks': float(abs(predicted-measured))})
        arms[name] = {'intercept_ticks': float(intercept), 'ticks_per_iteration': float(slope), 'heldout': held, 'max_heldout_absolute_error_ticks': max(x['absolute_error_ticks'] for x in held)}
    print(json.dumps({'schema': 'tensor64-attention-service-v1', 'label': 'PHYSICAL-CONSOLE-CAPTURE; isolated blocking wall time', 'capture_path': str(ROOT), 'rom_sha256': rom_sha, 'log_sha256': [x[1] for x in captures], 'training_iterations': TRAIN, 'heldout_iterations': 128, 'method': 'Affine fit of warm medians after subtracting control medians, run 0 pattern 0; run 1 and other pattern held out.', 'limitation': 'CP0 Count wall time; synthetic isolated operations. Blocking DMA includes issue and wait, not exclusive DMA occupancy; no concurrency or interrupt calibration.', 'arms': arms}, indent=2, sort_keys=True))

if __name__ == '__main__':
    main()
