#!/usr/bin/env python3
"""Measure lossless compression of arbitrary tokenizers on factory pair labels/input."""
import argparse
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer
from choice import load_texts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pairs', type=Path, required=True)
    p.add_argument('--p1', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    p1 = Tokenizer.from_file(str(a.p1))
    outputs = list(load_texts(a.pairs, a.p1))
    inputs = []
    with a.pairs.open() as f:
        for line in f:
            row = json.loads(line)
            inputs.append(p1.decode([x for x, y in zip(row['input_ids'], row['labels']) if y == -100], skip_special_tokens=True))
    tok = Tokenizer.from_file(str(a.tokenizer))
    tok.encode_special_tokens = True
    def measure(texts):
        tokens = 0
        for text in texts:
            ids = tok.encode(text, add_special_tokens=False).ids
            if tok.decode(ids, skip_special_tokens=False) != text: raise ValueError('roundtrip failed')
            tokens += len(ids)
        size = sum(len(t.encode()) for t in texts)
        return dict(documents=len(texts), bytes=size, tokens=tokens, bytes_per_token=size/tokens if tokens else None)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result = dict(schema='tokenizer-choice-compression-v1', pairs_sha256=sha(a.pairs), p1_sha256=sha(a.p1), tokenizer_sha256=sha(a.tokenizer), outputs=measure(outputs), inputs=measure(inputs))
    a.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))

if __name__ == '__main__': main()
