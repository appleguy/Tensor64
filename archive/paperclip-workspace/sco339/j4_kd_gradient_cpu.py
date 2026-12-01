"""UNCLEAN: CPU exercise of original shard reader and actual KD loss on train rows."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

root = Path(r'E:\Tensor64\sco165\source_v2')
sys.path.insert(0, str(root))
from experiments.t64_quality.kd_shards_v1 import KDShardCache
from experiments.t64_quality.kd_loss_v1 import kd_mixed_loss

manifest = Path(r'E:\Tensor64\cache\sco139\lightning16k_seed1996_snapshot_v1.json')
replay = Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay')
out = Path(r'E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_GRADIENT_CPU_V1.json')
if out.exists():
    raise FileExistsError(out)
cache = KDShardCache(manifest, 32, 256)
if cache.manifest_sha256 != 'f00bbabb8bd2e18406cd3552286b89af5570191392709fcd6432bbd2ad2ab634':
    raise ValueError('manifest drift')
xs = np.load(replay / 'x.npy', mmap_mode='r', allow_pickle=False)
ys = np.load(replay / 'y.npy', mmap_mode='r', allow_pickle=False)
x = torch.from_numpy(np.asarray(xs[0], dtype=np.int64))
labels = np.asarray(ys[0], dtype=np.int64)
y = torch.from_numpy(np.where(labels == 65535, -100, labels))
ids, q, tail, valid = cache.get(0, x)
positions = (valid & (y != -100)).nonzero()[:8]
if len(positions) != 8:
    raise ValueError('insufficient valid representative rows')
b, s = positions[:, 0], positions[:, 1]
torch.manual_seed(339)
logits = torch.randn(8, cache.meta['student_vocab'], requires_grad=True)
target = y[b, s]
mixed, kd, coverage = kd_mixed_loss(logits, target, ids[b, s], q[b, s], tail[b, s], valid[b, s], 0.5)
ce = F.cross_entropy(logits, target)
grad_kd = torch.autograd.grad(mixed, logits, retain_graph=True)[0]
grad_ce = torch.autograd.grad(ce, logits)[0]
delta = float(torch.linalg.vector_norm(grad_kd - grad_ce))
if not torch.isfinite(mixed) or not torch.isfinite(kd) or delta <= 0 or float(coverage) != 1.0:
    raise ValueError('invalid KD gradient test')
bad = x.clone()
bad[0, 0] = (bad[0, 0] + 1) % cache.meta['student_vocab']
try:
    cache.get(0, bad)
except ValueError as exc:
    if 'replay mismatch' not in str(exc):
        raise
else:
    raise AssertionError('changed replay accepted')
if torch.cuda.is_initialized():
    raise AssertionError('CUDA initialized')
result = {'label': 'UNCLEAN', 'role': 'train', 'manifest_sha256': cache.manifest_sha256,
          'microbatch': 0, 'representative_rows': 8, 'lambda': 0.5,
          'ce': float(ce), 'mixed': float(mixed), 'kd': float(kd),
          'gradient_difference_l2': delta, 'changed_replay_rejected': True,
          'cuda_initialized': False, 'residuals': cache.meta['residuals'],
          'limits': 'Eight actual target rows with synthetic logits, not a model step or proof of full-run dose.'}
with out.open('x', encoding='utf-8') as f:
    json.dump(result, f, indent=2)
    f.write('\n')
    f.flush()
    os.fsync(f.fileno())
print(json.dumps({'path': str(out), 'sha256': hashlib.sha256(out.read_bytes()).hexdigest(), 'result': result}))
