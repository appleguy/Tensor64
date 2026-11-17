#!/usr/bin/env python3
"""t-train.33: retokenize the frozen-8K D640 mix bins for an LFM3-matched tokenizer (4K or 8K).

Decode each [BOS]+ids+[EOS] document with the frozen D640 8K tokenizer, re-encode with the target, rewrap in BOS/EOS.
Bins are uint16; documents keep their source order; every source is cut at a document boundary at its share of --total-tokens
(source tokens), so mix proportions stay 0.17/0.53/0.30. Writes train_*.bin, val_*.bin (full) and retok_manifest.json (sha256s).
usage: retok_mix.py --tokenizer F --out DIR [--total-tokens 800000000] [--workers 20]"""
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

SRC = Path('/Volumes/Vault/Tensor64/b-913l8-d640/mix8k')
FROZEN = Path('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
FROZEN_SHA = '27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611'
SHARES = {'fineweb': 0.17, 'tinystories': 0.53, 'instruct': 0.30}
BOS, EOS = 0, 1
_T = {}


def sha(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _init(tgt):
    _T['f'] = Tokenizer.from_file(str(FROZEN))
    _T['t'] = Tokenizer.from_file(tgt)


def work(args):
    """args: (path, [(start, end), ...] doc slices excluding BOS/EOS) -> (uint16 array, n_docs, n_bytes, n_bad)"""
    path, spans = args
    m = np.memmap(path, dtype=np.uint16, mode='r')
    f, t = _T['f'], _T['t']
    out, nb, bad = [], 0, 0
    for s, e in spans:
        text = f.decode([int(i) for i in m[s:e]], skip_special_tokens=False)
        ids = t.encode(text, add_special_tokens=False).ids
        if not ids or max(ids) > 65535:
            bad += 1
            continue
        nb += len(text.encode('utf-8'))
        out.append(np.array([BOS, *ids, EOS], dtype=np.uint16))
    return (np.concatenate(out) if out else np.zeros(0, np.uint16)), len(out), nb, bad


def doc_spans(path, limit):
    m = np.memmap(path, dtype=np.uint16, mode='r')
    n = len(m)
    bos = np.flatnonzero(np.asarray(m) == BOS)
    eos = np.flatnonzero(np.asarray(m) == EOS)
    # documents are strictly [BOS ... EOS]; pair each BOS with the next EOS
    j = np.searchsorted(eos, bos)
    ok = j < len(eos)
    bos, ends = bos[ok], eos[j[ok]]
    keep = ends + 1 <= limit
    return [(int(b) + 1, int(e)) for b, e in zip(bos[keep], ends[keep])], n


def convert(src, dst, tgt, limit, workers, chunk_docs=2000):
    spans, n = doc_spans(src, limit)
    jobs = [(str(src), spans[i:i + chunk_docs]) for i in range(0, len(spans), chunk_docs)]
    ntok = ndoc = nbytes = nbad = 0
    with Pool(workers, initializer=_init, initargs=(tgt,)) as pool, open(dst, 'wb') as fo:
        for arr, d, nb, bad in pool.imap(work, jobs):
            fo.write(arr.tobytes())
            ntok += len(arr); ndoc += d; nbytes += nb; nbad += bad
    return {'src_tokens_used': int(sum(e - s + 2 for s, e in spans)), 'docs': ndoc, 'tokens': ntok, 'text_bytes': nbytes,
            'bad_docs': nbad, 'sha256': sha(dst), 'file_bytes': dst.stat().st_size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--total-tokens', type=int, default=800_000_000, help='source (frozen-8K) tokens across train sources')
    ap.add_argument('--workers', type=int, default=20)
    a = ap.parse_args()
    if sha(FROZEN) != FROZEN_SHA:
        sys.exit('frozen tokenizer sha mismatch')
    a.out.mkdir(parents=True, exist_ok=True)
    man = {'tokenizer': a.tokenizer, 'tokenizer_sha256': sha(a.tokenizer), 'source_dir': str(SRC), 'frozen_sha256': FROZEN_SHA,
           'total_tokens_requested': a.total_tokens, 'files': {}}
    t0 = time.time()
    for name, share in SHARES.items():
        r = convert(SRC / f'train_{name}.bin', a.out / f'train_{name}.bin', a.tokenizer, int(a.total_tokens * share), a.workers)
        r['source_sha256'] = None
        man['files'][f'train_{name}.bin'] = r
        print(name, r, f'{time.time() - t0:.0f}s', flush=True)
    for name in SHARES:
        r = convert(SRC / f'val_{name}.bin', a.out / f'val_{name}.bin', a.tokenizer, 1 << 62, a.workers, 200)
        man['files'][f'val_{name}.bin'] = r
        print('val', name, r, flush=True)
    (a.out / 'retok_manifest.json').write_text(json.dumps(man, indent=1))
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
