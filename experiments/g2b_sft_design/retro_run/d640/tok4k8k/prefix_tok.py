#!/usr/bin/env python3
"""Strict merge-rank prefix of a BPE tokenizer.json (t-train.10.6 control for matched 2K/4K tokenizers).

Keeps the first K merges whose distinct result-token count gives the target vocab (several merges can yield
the same string, so distinct results are counted, not merges). Specials and byte ids are unchanged; merged
tokens are renumbered contiguously in rank order. normalizer/pre_tokenizer/decoder/ignore_merges unchanged.

usage: prefix_tok.py SRC_tokenizer.json OUTDIR_BASE [--sizes 2048 4096]   -> OUTDIR_BASE/<size>/tokenizer.json
"""
import argparse, json
from pathlib import Path


def merge_pair(m):
    return tuple(m.split(' ')) if isinstance(m, str) else tuple(m)


def build_prefix(tj, size):
    """Return a new tokenizer dict with exactly `size` vocab ids."""
    model = tj['model']
    vocab = model['vocab']
    base = [s for s, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    nspec = len(tj['added_tokens'])
    assert all(t['id'] < nspec for t in tj['added_tokens']), 'specials must be ids 0..n-1'
    base_ids = {s: i for s, i in vocab.items()}
    nbyte = sum(1 for s in base if len(s) == 1)
    first = nspec + nbyte                      # first merged-token id
    assert size > first
    seen, kept, order = set(base[:first]), [], []
    assert len(vocab) == len(set(vocab)) and all(vocab[s] == i for i, s in enumerate(base))
    for m in model['merges']:
        a, b = merge_pair(m)
        r = a + b
        if r not in seen:
            if first + len(order) == size:
                break
            seen.add(r); order.append(r)
        kept.append(m)
    assert first + len(order) == size, (first, len(order), size)
    new = json.loads(json.dumps(tj))
    nv = {s: i for s, i in vocab.items() if i < first}
    nv.update({r: first + k for k, r in enumerate(order)})
    new['model']['vocab'], new['model']['merges'] = nv, kept
    # the 8K merge list is not creation-ordered (e.g. 'Ġ'+'the' at rank 12, 'the' made later): a merge whose
    # operand is outside the prefix vocab cannot fire in the prefix tokenizer, so drop it (HF rejects it)
    k = len(kept)
    new['model']['merges'] = [m for m in kept if all(x in nv for x in (*merge_pair(m), ''.join(merge_pair(m))))]
    return new, k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--sizes', type=int, nargs='+', default=[2048, 4096])
    a = ap.parse_args()
    tj = json.loads(a.src.read_text())
    for size in a.sizes:
        new, k = build_prefix(tj, size)
        d = a.out / str(size)
        d.mkdir(parents=True, exist_ok=True)
        (d / 'tokenizer.json').write_text(json.dumps(new, ensure_ascii=False, indent=2))
        print(f'{size}: K={k} merges ({len(new["model"]["merges"])} effective), vocab={len(new["model"]["vocab"])} -> {d}/tokenizer.json')


if __name__ == '__main__':
    main()
