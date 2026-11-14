#!/usr/bin/env python3
"""Compare first-answer prompt windows; reads pinned inputs, never scores models."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

PINS = (
    '3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957',
    '21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c',
    'cb3f7457546e9428971eacca16bed3a334be7a782944fb154469877dd4dcb48b',
)

def audit(panel, tokenizer_paths):
    paths = (panel, *tokenizer_paths)
    if tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths) != PINS:
        raise ValueError('input digest mismatch')
    tokenizers = [Tokenizer.from_file(str(p)) for p in tokenizer_paths]
    for tokenizer in tokenizers:
        tokenizer.encode_special_tokens = True  # match the scorer's load_tokenizer
    rows = [json.loads(line) for line in panel.read_text(encoding='utf-8').splitlines() if line.strip()]
    clipped = [0, 0]
    mismatches = []
    for index, row in enumerate(rows):
        visible = []
        for arm, tokenizer in enumerate(tokenizers):
            prompt = row['prompt']
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            # score_row puts two controls before the prompt and two after it;
            # its left_ctx supplies two additional tokens preceding the window.
            start = max(0, len(ids) + 4 - 256)
            prompt_start = min(len(ids), max(0, start - 2))
            clipped[arm] += start > 0
            suffix = tokenizer.decode(ids[prompt_start:], skip_special_tokens=False)
            if tokenizer.decode(ids, skip_special_tokens=False) != prompt or not prompt.endswith(suffix):
                raise ValueError(f'prompt round-trip or suffix mismatch at row {index}, arm {arm}')
            visible.append(suffix.encode('utf-8'))
        if visible[0] != visible[1]:
            mismatches.append({'index': index, 'p1_16k_bytes': len(visible[0]), 'refit_12k_bytes': len(visible[1])})
    return {'input_sha256': list(PINS), 'rows': len(rows), 'clipped_counts': clipped,
            'first_answer_prompt_suffix_mismatches': mismatches,
            'scope': 'Reconstructed first-answer prompt suffix, including the two left-context tokens; not execution authentication or later answer windows.'}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('panel', type=Path)
    p.add_argument('p1_16k', type=Path)
    p.add_argument('refit_12k', type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.panel, [args.p1_16k, args.refit_12k]), indent=2))

if __name__ == '__main__':
    main()
