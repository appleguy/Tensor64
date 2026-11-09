"""CPU-only, immutable recording of a pinned G2-B ProductionReplay stream."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.g2b_sft_design.production_replay import ProductionReplay, load_bundle
from experiments.t64_quality.kd_loss_v1 import micro_sha
from experiments.t64_quality.train_t64cs import _LightTokenizer, resolve_arch_overrides, validate_g2b_production_arch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig


def make_sampler(bundle_path, tokenizer_path, arch_path, seed):
    digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    binding = load_bundle(bundle_path, digest, tokenizer_path)
    tok = _LightTokenizer(tokenizer_path)
    overrides, provenance = resolve_arch_overrides(None, arch_path, len(tok), 512)
    if provenance['design_sha256'] != binding['architecture_sha256']:
        raise ValueError('architecture hash differs from production bundle')
    validate_g2b_production_arch(overrides, len(tok))
    cfg = T64CSConfig(vocab_size=len(tok), max_seq_len=512, **overrides)
    left = max(2, max(cfg.engram_v2.get('orders', (2, 3))) - 1) if cfg.engram_v2 else 2
    schedule = binding['schedule']
    if (schedule['batch_size'], schedule['grad_accum'], schedule['seq_len']) != (16, 32, 256) or seed not in schedule['seeds']:
        raise ValueError('unexpected production schedule or seed')
    return ProductionReplay(binding, tok._t, 256, seed=seed, left_len=left), digest


def record(sampler, out, steps, digest, seed, val_seqs):
    out.mkdir(parents=True, exist_ok=False)
    n = steps * 32
    shape = (n, 16, 256)
    xs = np.lib.format.open_memmap(out / 'x.npy', mode='w+', dtype=np.uint16, shape=shape)
    ys = np.lib.format.open_memmap(out / 'y.npy', mode='w+', dtype=np.uint16, shape=shape)
    lens = np.zeros(shape[:2], dtype=np.uint16)
    shas = np.zeros((n, 8), dtype=np.uint8)
    lefts = None
    for i in range(n):
        x, y, left = sampler.batch(16, torch.device('cpu'))
        xa, ya = x.numpy().astype(np.uint16), y.numpy()
        xs[i] = xa
        ys[i] = np.where(ya < 0, 65535, ya).astype(np.uint16)
        if left is not None:
            la = left.numpy().astype(np.uint16)
            if lefts is None:
                lefts = np.lib.format.open_memmap(out / 'left.npy', mode='w+', dtype=np.uint16, shape=(n, *la.shape))
            lefts[i] = la
        lens[i] = [int(np.nonzero(r != -100)[0].max()) + 1 if (r != -100).any() else 0 for r in ya]
        shas[i] = np.frombuffer(micro_sha(xa), dtype=np.uint8)
        if (i + 1) % 500 == 0:
            print(f'record {i+1}/{n}', flush=True)
    xs.flush(); ys.flush()
    if lefts is not None:
        lefts.flush()
    np.save(out / 'y_len.npy', lens); np.save(out / 'sha.npy', shas)
    arrs = {}
    for name in sampler.val:
        parts = list(sampler.val_batches(name, val_seqs, 16, torch.device('cpu')))
        for index, suffix in enumerate(('x', 'y', 'left')):
            if parts and parts[0][index] is not None:
                arrs[name + '_' + suffix] = np.concatenate([p[index].numpy() for p in parts]).astype(np.int64)
    if not arrs:
        raise ValueError('production sampler has no validation windows')
    np.savez(out / 'val.npz', **arrs)
    meta = dict(n_micro=n, start_step=0, B=16, S=256, steps=steps, grad_accum=32, seed=seed,
                mix={'general': 1.0}, v2_training_contract=None, production_bundle_sha256=digest)
    (out / 'record_meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    print('record complete', flush=True)


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main():
    ap = argparse.ArgumentParser()
    for opt in ('bundle', 'tokenizer', 'arch'):
        ap.add_argument('--' + opt, type=Path, required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--out', type=Path)
    group.add_argument('--verify-checkpoint', type=Path)
    ap.add_argument('--steps', type=int, default=190)
    ap.add_argument('--seed', type=int, default=1996)
    ap.add_argument('--val-seqs', type=int, default=128)
    a = ap.parse_args()
    sampler, digest = make_sampler(a.bundle, a.tokenizer, a.arch, a.seed)
    if a.out:
        record(sampler, a.out, a.steps, digest, a.seed, a.val_seqs)
    else:
        ck = torch.load(a.verify_checkpoint, map_location='cpu', weights_only=False)
        if ck['step'] != 338 or ck.get('g2b_production_bundle_sha256') != digest:
            raise ValueError('checkpoint is not step 338 of this bundle')
        for i in range(338 * 32):
            sampler.batch(16, torch.device('cpu'))
            if (i + 1) % 500 == 0:
                print(f'verify {i+1}/{338*32}', flush=True)
        if not same(sampler.state(), ck['sampler_state']):
            raise ValueError('production checkpoint sampler state differs')
        print('checkpoint sampler state MATCH', flush=True)


if __name__ == '__main__':
    main()
