#!/usr/bin/env python3
"""Exploratory exclusion of the three mismatched first-answer prompt windows."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from experiments.teacher_transfer_v1.tokenizer_choice_v1.compare_answer_bpb import compare

OMIT = (108, 345, 797)
PANEL = '3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957'
P1 = '21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c'
T12 = 'cb3f7457546e9428971eacca16bed3a334be7a782944fb154469877dd4dcb48b'

def main():
    parser = argparse.ArgumentParser()
    for flag in ('p1-1996', 'p1-1997', 't12-1996', 't12-1997'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    paths = (args.p1_1996, args.p1_1997, args.t12_1996, args.t12_1997)
    raw = [p.read_bytes() for p in paths]
    docs = [json.loads(data) for data in raw]
    full = compare(docs)  # Validate the original reports before filtering.
    if any(d['panel_sha256'] != PANEL for d in docs) or [d['tokenizer_sha256'] for d in docs] != [P1, P1, T12, T12]:
        raise ValueError('panel or tokenizer identity mismatch')
    if any(d['rows'] != 1107 or any(d['per_prompt'][i]['prompt_clipped'] is not True for i in OMIT) for d in docs):
        raise ValueError('expected three clipped rows in the 1107-row panel')
    filtered = copy.deepcopy(docs)
    for d in filtered:
        d['per_prompt'] = [r for r in d['per_prompt'] if r['index'] not in OMIT]
        for index, row in enumerate(d['per_prompt']):
            row['index'] = index
        d['rows'] = len(d['per_prompt'])
    result = {'source_sha256': [hashlib.sha256(data).hexdigest() for data in raw],
              'excluded_original_indices': list(OMIT), 'original': full,
              'exploratory_1104_rows': compare(filtered),
              'scope': 'Post-hoc sensitivity, not a replacement preregistered result; source execution remains unauthenticated.'}
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
