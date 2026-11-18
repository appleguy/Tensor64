"""Opt-in execution record for sft_open.py (stdlib only; never touches the random module or torch RNG).

Layout under the trainer --out dir (all private; counts, digests and file identities only, no text/tokens/ids):
  execution_start.json    created exclusively before optimization: argv, config, runtime, source/input identities
  execution_batches.jsonl exclusive-created, appended during the run: 'attempt' (before step) then 'complete' (after opt.step)
  execution_failed.json   written on exception: completed vs attempted-only counts; never a success marker
  execution_record.json   written exclusively AFTER final.pt: only success marker; binds final.pt sha256 + start sha256.
final.pt embeds run_id + sha256(execution_start.json); the final record holds sha256(final.pt) (no circular hash).
Not historical authentication: it only describes runs started with --execution-record.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
import uuid
from pathlib import Path

START, BATCHES, FAILED, FINAL = 'execution_start.json', 'execution_batches.jsonl', 'execution_failed.json', 'execution_record.json'
STALE = (START, BATCHES, FAILED, FINAL, 'final.pt', 'latest.pt', 'sft_log.jsonl')
ENV_ALLOW = ('CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'TORCHINDUCTOR_CACHE_DIR', 'PYTORCH_CUDA_ALLOC_CONF')
UNBOUND = ['python interpreter/stdlib', 'torch (version recorded, files not hashed)', 'tokenizers (version recorded)',
           'CUDA/driver/GPU firmware', 'compiled kernels (torch.compile/inductor caches)', 'OS libraries']


def file_sha(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(bufsize), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode()); h.update(b'\0')
    return h.hexdigest()


def check_fresh(out):
    out = Path(out)
    hit = [n for n in STALE if (out / n).exists()]
    if hit:
        raise FileExistsError('execution record refuses reused output dir; existing: ' + ','.join(hit))


def input_identity(path):
    """Hash before loading and retain metadata for a change check before optimization.

    This detects ordinary replacement/in-place writes, not an adversarial writer or
    an immutable snapshot. In particular the large base is not hashed twice.
    """
    if path is None:
        return None
    path = Path(path)
    before = path.stat()
    sha = file_sha(path)
    after = path.stat()
    fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    stat = lambda s: {k: getattr(s, k) for k in fields}
    if stat(before) != stat(after):
        raise RuntimeError('execution input changed while hashing: ' + str(path))
    return {'sha256': sha, 'bytes': after.st_size, 'stat': stat(after)}


def verify_input(path, identity):
    if identity is not None and any(getattr(Path(path).stat(), k) != v for k, v in identity['stat'].items()):
        raise RuntimeError('execution input changed during loading: ' + str(path))


def _write_excl(path, text):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w', encoding='utf8') as f:
        f.write(text)
        f.flush(); os.fsync(f.fileno())


def source_identities(root):
    """On-disk identities of imported repo modules; not proof of their loaded bytes."""
    root = str(Path(root).resolve())
    out = {}
    for name, m in sorted(sys.modules.items()):
        p = getattr(m, '__file__', None)
        # Some extension-created modules advertise synthetic relative names
        # (e.g. '_classes.py'); joining those to cwd invents repo provenance.
        if isinstance(p, str) and os.path.isabs(p) and p.endswith('.py'):
            resolved = os.path.realpath(p)
            if resolved.startswith(root + os.sep):
                out[name] = file_sha(resolved)
    return out


def runtime_identity(device):
    import torch
    try:
        import tokenizers
        tv = tokenizers.__version__
    except Exception:
        tv = None
    r = {'python': sys.version.split()[0], 'platform': platform.platform(), 'machine': platform.machine(), 'torch': torch.__version__,
         'tokenizers': tv, 'device': str(device), 'torch_threads': torch.get_num_threads(),
         'env': {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}, 'unbound_external': UNBOUND}
    if device.type == 'cuda':
        r.update({'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(device)})
    return r


class Recorder:
    def __init__(self, out, run_id=None):
        self.out = Path(out)
        self.run_id = run_id or uuid.uuid4().hex
        self.started = False
        self.attempted = self.completed = 0
        self.chain = digest(['sft-order-v1', self.run_id])
        self.mult = {}
        self.t_main = {'rows': 0, 'labels': 0, 'tokens': 0}
        self.t_extra = {'rows': 0, 'labels': 0, 'tokens': 0}
        self.epochs = {}
        self._pending = None
        self.start_sha = None
        self.log = None

    def start(self, argv, config, inputs, sources, runtime, train, extra_ids):
        """Write the start record before any optimization. train: windows list; extra_ids: set of id(window) from --extra-records."""
        self.out.mkdir(parents=True, exist_ok=True)
        check_fresh(self.out)
        self.extra_ids = extra_ids
        self.nominal = len(train)
        self.nominal_labels = sum(w['labels'] for w in train)
        rec = {'schema': 'sft_execution_start_v1', 'run_id': self.run_id, 'argv': argv, 'config': config, 'inputs': inputs,
               'sources': sources, 'runtime': runtime, 'nominal_train_rows': self.nominal, 'nominal_train_labels': self.nominal_labels,
               'nominal_extra_rows': len(extra_ids), 'scope': 'future opt-in runs only; no historical hypothetical15-18 authentication',
               'identity_limits': 'inputs hashed before loading and metadata checked before optimization, not immutable snapshots; '
                                  'source hashes identify on-disk imported modules, not loaded bytecode'}
        text = json.dumps(rec, sort_keys=True, indent=1)
        _write_excl(self.out / START, text)
        self.start_sha = hashlib.sha256(text.encode()).hexdigest()
        self.log = open(self.out / BATCHES, 'x', encoding='utf8')
        self.started = True
        self._emit({'ev': 'start', 'run_id': self.run_id, 'start_sha256': self.start_sha})
        return self.start_sha

    def _emit(self, d):
        self.log.write(json.dumps(d, sort_keys=True) + '\n'); self.log.flush()

    def epoch_begin(self, epoch):
        self.epochs[epoch] = {'batches': 0, 'rows': 0, 'seen': set()}
        self._epoch = epoch

    def attempt(self, step, epoch, batch):
        if self._pending is not None:
            raise RuntimeError('attempt before previous update completed')
        ids = [w['id'] for w in batch]
        bd = digest(ids)
        self._pending = {'step': step, 'epoch': epoch, 'bd': bd, 'ids': ids, 'batch': batch}
        self.attempted += 1
        self._emit({'ev': 'attempt', 'step': step + 1, 'epoch': epoch, 'rows': len(batch), 'batch_digest': bd})

    def complete(self, step):
        p = self._pending
        if p is None or p['step'] != step:
            raise RuntimeError('complete without matching attempt')
        batch = p['batch']
        self._pending = None
        self.completed += 1
        self.chain = digest([self.chain, step + 1, p['bd']])
        ep = self.epochs[p['epoch']]
        ep['batches'] += 1; ep['rows'] += len(batch)
        main = {'rows': 0, 'labels': 0, 'tokens': 0}; extra = {'rows': 0, 'labels': 0, 'tokens': 0}
        for w in batch:
            t = extra if id(w) in self.extra_ids else main
            t['rows'] += 1; t['labels'] += w['labels']; t['tokens'] += w['tokens']
            self.mult[w['id']] = self.mult.get(w['id'], 0) + 1
            ep['seen'].add(id(w))
        for tot, t in ((self.t_main, main), (self.t_extra, extra)):
            for k in tot:
                tot[k] += t[k]
        self._emit({'ev': 'complete', 'step': step + 1, 'epoch': p['epoch'], 'main': main, 'extra': extra, 'chain': self.chain})

    def summary(self):
        hist = {}
        for c in self.mult.values():
            hist[c] = hist.get(c, 0) + 1
        eps = {str(e): {'batches': v['batches'], 'rows_yielded': v['rows'], 'dropped_rows': self.nominal - len(v['seen'])}
               for e, v in sorted(self.epochs.items())}
        return {'attempted_updates': self.attempted, 'completed_updates': self.completed, 'order_chain': self.chain,
                'main': self.t_main, 'extra': self.t_extra, 'unique_record_ids_trained': len(self.mult),
                'multiplicity_hist': {str(k): v for k, v in sorted(hist.items())}, 'epochs': eps,
                'multiplicity_digest': digest(sorted((k, c) for k, c in self.mult.items()))}

    def binding(self):
        return {'execution_run_id': self.run_id, 'execution_start_sha256': self.start_sha}

    def fail(self, exc):
        if not self.started:
            return
        s = self.summary()
        s.update({'schema': 'sft_execution_failed_v1', 'run_id': self.run_id, 'start_sha256': self.start_sha,
                  'exception': type(exc).__name__, 'success': False,
                  'attempted_not_completed': self.attempted - self.completed})
        try:
            if self.log is not None and not self.log.closed:
                self._emit({'ev': 'failed', 'exception': type(exc).__name__, 'completed': self.completed})
                self.log.close()
        except (OSError, ValueError):
            pass
        try:
            _write_excl(self.out / FAILED, json.dumps(s, sort_keys=True, indent=1))
        except OSError:
            pass

    def finish(self, nominal_updates):
        """After final.pt is saved. Refuses success if any attempted update did not complete."""
        if self._pending is not None or self.attempted != self.completed or self.completed != nominal_updates:
            raise RuntimeError('incomplete update; refusing success record')
        s = self.summary()
        final = self.out / 'final.pt'
        s.update({'schema': 'sft_execution_record_v1', 'run_id': self.run_id, 'start_sha256': self.start_sha, 'success': True,
                  'nominal_updates': nominal_updates, 'final_pt_sha256': file_sha(final), 'final_pt_bytes': final.stat().st_size,
                  'finished_unix': int(time.time())})
        self._emit({'ev': 'final', 'completed': self.completed})
        os.fsync(self.log.fileno())
        self.log.close()
        s['batches_sha256'] = file_sha(self.out / BATCHES)
        _write_excl(self.out / FINAL, json.dumps(s, sort_keys=True, indent=1))
        return s
