"""Audit retained LFM3 GGUF head-ID metadata and cached padding incidence (CPU only)."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from experiments.teacher_transfer_v1.loop_quality_20261113.provenance_retention.gguf_metadata import (
    number, read, string, value,
)


def header(f):
    if read(f, 4) != b'GGUF' or number(f, 'I') != 3:
        raise ValueError('expected GGUF v3')
    tensors, fields = number(f, 'Q'), number(f, 'Q')
    keys, meta, shapes = set(), {}, {}
    keep = {'tokenizer.ggml.' + k for k in ('tokens', 'token_type', 'eos_token_id',
                                          'bos_token_id', 'padding_token_id')}
    keep.update(('general.architecture', 'general.file_type'))
    for _ in range(fields):
        key, typ = string(f).decode(), number(f, 'I')
        if key in keys:
            raise ValueError('duplicate metadata field')
        keys.add(key)
        if key in keep and key in ('tokenizer.ggml.tokens', 'tokenizer.ggml.token_type'):
            if typ != 9:
                raise ValueError('expected tokenizer array')
            sub, n = number(f, 'I'), number(f, 'Q')
            if sub != (8 if key.endswith('.tokens') else 5) or not 0 < n <= 1_000_000:
                raise ValueError('invalid tokenizer array')
            meta[key] = [value(f, sub, True) for _ in range(n)]
        else:
            v = value(f, typ, key in keep)
            if key in keep:
                meta[key] = v.decode() if isinstance(v, bytes) else v
    for _ in range(tensors):
        key, ndim = string(f).decode(), number(f, 'I')
        if key in shapes or not 1 <= ndim <= 4:
            raise ValueError('unexpected tensor declaration')
        shape = [number(f, 'Q') for _ in range(ndim)]
        shapes[key] = shape
        read(f, 12)  # tensor type and offset; never read tensor payload
    return meta, shapes, f.tell()


def reconcile(meta, shapes, tok, config):
    n_vocab = config['vocab_size']
    pieces = meta['tokenizer.ggml.tokens']
    types = meta['tokenizer.ggml.token_type']
    expected = {i: s for s, i in tok['model']['vocab'].items()}
    for t in tok['added_tokens']:
        if t['id'] in expected and expected[t['id']] != t['content']:
            raise ValueError('conflicting model and added-token IDs')
        expected[t['id']] = t['content']
    first_pad = len(expected)
    if (set(expected) != set(range(first_pad)) or len(types) != len(pieces)
            or len(pieces) != n_vocab):
        raise ValueError('incomplete declared domains')
    mismatches = sum(pieces[i] != s.encode() for i, s in expected.items())
    if mismatches:
        raise ValueError(f"GGUF differs from HF on {mismatches} declared pieces")
    if any(pieces[i] != f'[PAD{i}]'.encode() or types[i] != 5 for i in range(first_pad, n_vocab)):
        raise ValueError('unclassified GGUF suffix')
    if (shapes.get('token_embd.weight') != [config['hidden_size'], n_vocab]
            or shapes.get('output.weight', shapes['token_embd.weight']) != shapes['token_embd.weight']
            or ('output.weight' not in shapes and not config['tie_word_embeddings'])):
        raise ValueError('declared head width differs from tensor dimensions')
    semantic = {}
    for role in ('bos', 'eos', 'pad'):
        key = 'padding' if role == 'pad' else role
        hf = config[f'{role}_token_id']
        gguf = meta[f'tokenizer.ggml.{key}_token_id']
        if hf != gguf or not 0 <= gguf < first_pad or types[gguf] != 3:
            raise ValueError(f'control metadata mismatch: {role}')
        semantic[role] = gguf
    return {'head_width': n_vocab, 'hf_id_count': first_pad, 'hf_piece_mismatch_count': mismatches,
            'synthetic_suffix_count': n_vocab - first_pad, 'synthetic_suffix_gguf_type': 5,
            'gguf_tied_output': 'output.weight' not in shapes, 'control_ids': semantic,
            'architecture': meta['general.architecture']}


def scan(path, layout, first_pad, n_vocab):
    counts: dict[str, Counter] = {}
    digest = sha256()
    with path.open('rb') as f:
        for line in f:
            digest.update(line)
            doc = json.loads(line)
            if layout == 'answer':
                if doc['answer_mode'] != 'span' or doc['finish'] not in ('eos', 'limit'):
                    raise ValueError('unexpected answer cohort')
                group = doc['finish']
                ids, logs = doc['top']
            else:
                group = 'fineweb'
                ids, logs = doc['top_ids'], doc['top_lp']
            c = counts.setdefault(group, Counter())
            i, lp, observed = np.asarray(ids), np.asarray(logs), np.asarray(doc['ids'])
            if (i.ndim != 2 or i.shape[1] != 32 or lp.shape != i.shape
                    or observed.shape != (len(i),) or i.dtype.kind not in 'iu'
                    or observed.dtype.kind not in 'iu' or np.any(i < 0) or np.any(i >= n_vocab)
                    or np.any(observed < 0) or np.any(observed >= n_vocab)):
                raise ValueError('invalid native cache row')
            selected = i >= first_pad
            c.update(documents=1, rows=len(i), suffix_listed_rows=int(selected.any(axis=1).sum()),
                     suffix_listed_slots=int(selected.sum()), suffix_observed_ids=int((observed >= first_pad).sum()))
    return {'sha256': digest.hexdigest(), 'cohorts': {k: dict(v) for k, v in counts.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('gguf', 'tokenizer', 'config', 'answer', 'fineweb'):
        ap.add_argument('--' + key, type=Path, required=True)
    a = ap.parse_args()
    with a.gguf.open('rb') as f:
        meta, shapes, end = header(f)
        f.seek(0)
        model_header_sha256 = sha256(read(f, end)).hexdigest()
    r = reconcile(meta, shapes, json.loads(a.tokenizer.read_bytes()), json.loads(a.config.read_bytes()))
    for name in ('tokenizer', 'config'):
        with getattr(a, name).open('rb') as f:
            r[name + '_sha256'] = file_digest(f, 'sha256').hexdigest()
    r['model_header_sha256'] = model_header_sha256
    for layout in ('answer', 'fineweb'):
        r[layout] = scan(getattr(a, layout), layout, r['hf_id_count'], r['head_width'])
    print(json.dumps(r, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
