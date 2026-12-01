#!/usr/bin/env python3
"""HOST / UNCLEAN: source-bound, CPU-only CE Engram row compatibility scan."""
import hashlib
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '2'
import numpy as np
import torch
import export_tile_bits_v2 as ex

HERE = Path(__file__).resolve().parent
CHECKPOINT = Path('/Volumes/NVM/Tensor64-Private/sco340/ce-final-0fffd9c7.pt')
EXPECTED = '0fffd9c7f16ea7e369e140fd2a2ff0478c467dc55e3883c752bb3d08d8608983'
EXPORT_HASH = '3365160aef72157575aaf73040acfcf44718da6a4293239732adc3e712a1d457'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    source = HERE / 'export_tile_bits_v2.py'
    own_hash = sha(Path(__file__))
    if sha(CHECKPOINT) != EXPECTED or sha(source) != EXPORT_HASH:
        raise RuntimeError('input hash mismatch')
    ck = torch.load(CHECKPOINT, map_location='cpu', weights_only=True, mmap=True)
    tables = {k: v for k, v in ck['model_state_dict'].items() if k.startswith('engram.tables.')}
    if len(tables) != 8:
        raise ValueError('expected eight tables')
    result = {}
    for name, tensor in sorted(tables.items()):
        if len(tensor.shape) != 2 or tensor.shape[1] != 64 or tensor.dtype != torch.float32:
            raise ValueError(f'unexpected table shape or dtype: {name}')
        counts = dict(rows=0, normal=0, subnormal_nonzero=0, subnormal_zero=0,
                      zero_scale_zero_codes=0)
        for start in range(0, tensor.shape[0], 4096):
            data = tensor[start:start + 4096].numpy()
            packed = np.frombuffer(ex.pack_rows_int4_fp16(data), np.uint8).reshape(-1, 34)
            bits = (packed[:, 32].astype(np.uint16) << 8) | packed[:, 33].astype(np.uint16)
            nonzero = np.any(packed[:, :32] != 0x88, axis=1)
            sub = (bits > 0) & (bits < 0x400)
            counts['rows'] += len(bits)
            counts['normal'] += int(np.count_nonzero((bits >= 0x400) & (bits < 0x7c00)))
            counts['subnormal_nonzero'] += int(np.count_nonzero(sub & nonzero))
            counts['subnormal_zero'] += int(np.count_nonzero(sub & ~nonzero))
            counts['zero_scale_zero_codes'] += int(np.count_nonzero((bits == 0) & ~nonzero))
        if sum(counts[k] for k in counts if k != 'rows') != counts['rows']:
            raise RuntimeError(f'unclassified row in {name}')
        result[name] = counts
        print(name, counts, flush=True)
    if sha(CHECKPOINT) != EXPECTED or sha(source) != EXPORT_HASH or sha(Path(__file__)) != own_hash:
        raise RuntimeError('input changed during scan')
    output = {'label': 'HOST / UNCLEAN; exporter row scan, not decoder or target execution',
              'checkpoint_sha256': EXPECTED, 'exporter_sha256': EXPORT_HASH,
              'scanner_sha256': own_hash, 'tables': result}
    path = HERE / 'engram_scale_distribution_v2.json'
    with path.open('x') as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write('\n')

if __name__ == '__main__':
    main()
