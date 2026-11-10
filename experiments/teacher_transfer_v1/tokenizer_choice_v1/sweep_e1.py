#!/usr/bin/env python3
"""E1 CPU tokenizer sweep. The current implementation builds the BPE arms only.

The fixed input hashes are checked before writing any candidate artifacts. This is
not yet the complete E1 screen; see the lane RESULT for remaining work.
"""
import argparse
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'g2b_tokenizer'))
from train import build_from_iterator, file_sha

DATA = Path('/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v2')
OUT = Path('/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v3')
FIT_SHA = 'c002bf0f22fe715ee505040c805f04f810a24c8b32fd656c0d524bdf0f2b4a19'
PANEL_SHA = '3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957'


def normalize(text):
    """NFKD transliteration for decomposable accents; drop remaining non-ASCII."""
    return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')


def corpus(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            yield normalize(json.loads(line)['text'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', nargs='+', type=int, default=[4096, 8192, 12288, 16384, 24576, 32768])
    args = parser.parse_args()
    fit, panel = DATA / 'fit.jsonl', DATA / 'lockbox.jsonl'
    if file_sha(fit) != FIT_SHA or file_sha(panel) != PANEL_SHA:
        raise ValueError('pinned fit or panel hash mismatch')
    OUT.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        dest = OUT / f'bpe-{size}'
        if dest.exists():
            receipt = json.loads((dest / 'receipt.json').read_text())
            if (receipt['input'] != {'fit_sha256': FIT_SHA, 'normalizer': 'NFKD-ascii-ignore'}
                    or receipt['vocab_size'] != size
                    or receipt['tokenizer_sha256'] != file_sha(dest / 'tokenizer.json')):
                raise ValueError(f'existing candidate failed provenance checks: {dest}')
            print(f'verified {dest}', flush=True)
            continue
        print(f'building {dest}', flush=True)
        build_from_iterator(corpus(fit), dest,
                            {'fit_sha256': FIT_SHA, 'normalizer': 'NFKD-ascii-ignore'}, size)
        if file_sha(fit) != FIT_SHA:
            raise ValueError('fit changed during training')


if __name__ == '__main__':
    main()
