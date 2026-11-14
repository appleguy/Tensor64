#!/usr/bin/env python3
"""Validate two complete blind reviews; report agreement and paired descriptions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

DIMENSIONS = ('responsiveness', 'coherence', 'repetition')
VALUES = {'yes', 'no', 'unclear'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def read_review(path, expected):
    result = {}
    for row in rows(path):
        item = row.get('item_id')
        if item in result or item not in expected:
            raise ValueError('duplicate or unknown item_id')
        if any(row.get(d) not in VALUES for d in DIMENSIONS):
            raise ValueError('missing or invalid rating')
        if set(row) - {'item_id', *DIMENSIONS, 'comment'}:
            raise ValueError('unexpected review fields')
        if 'comment' in row and not isinstance(row['comment'], str):
            raise ValueError('invalid comment')
        result[item] = row
    if set(result) != expected:
        raise ValueError('review is incomplete')
    return result


def calculate(mapping, reviews):
    # Readers remain separate: report both rather than invent an adjudication.
    agreement = {}
    for dim in DIMENSIONS:
        a, b = reviews
        pairs = Counter((a[i][dim], b[i][dim]) for i in mapping)
        agreement[dim] = {'exact_agreement': sum(n for (x, y), n in pairs.items() if x == y),
                          'total': len(mapping),
                          'confusion': {f'{x}/{y}': pairs[(x, y)] for x in sorted(VALUES) for y in sorted(VALUES)}}
    descriptions = []
    for reader_index, review in enumerate(reviews, 1):
        grouped = defaultdict(Counter)
        for item, key in mapping.items():
            run = key['run']
            for dim in DIMENSIONS:
                grouped[(run, dim)][review[item][dim]] += 1
        for seed in range(11, 19):
            ce, mix = f'sqce{seed}', f'sqmix{seed}'
            for dim in DIMENSIONS:
                c, m = grouped[(ce, dim)], grouped[(mix, dim)]
                if sum(c.values()) != 95 or sum(m.values()) != 95:
                    raise ValueError('incomplete run cohort')
                descriptions.append({'reader': reader_index, 'seed': seed, 'dimension': dim,
                                     'sqce': dict(c), 'sqmix': dict(m),
                                     'difference_yes_count_mix_minus_ce': m['yes'] - c['yes'],
                                     'denominator_per_arm': 95})
    return {'agreement': agreement, 'per_reader_seed': descriptions,
            'interpretation': 'Descriptive development-set review only; unclear is retained; no correctness, significance, equivalence or teacher decision.'}


def analyze(packet, key, review1, review2):
    manifest = json.loads((key / 'manifest.json').read_text())
    if digest(packet / 'items.jsonl') != manifest['review_sha256'] or digest(key / 'mapping.jsonl') != manifest['mapping_sha256']:
        raise ValueError('packet or mapping digest mismatch')
    if digest(packet / 'PROTOCOL.md') != manifest['protocol_sha256']:
        raise ValueError('protocol digest mismatch')
    items = rows(packet / 'items.jsonl')
    ids = [x['item_id'] for x in items]
    maps = rows(key / 'mapping.jsonl')
    mapping = {x['item_id']: x for x in maps}
    if len(ids) != 1520 or len(set(ids)) != 1520 or len(maps) != 1520 or set(mapping) != set(ids):
        raise ValueError('packet or mapping cohort mismatch')
    cells = Counter((x['run'], x['question_id']) for x in maps)
    runs = {f'{arm}{seed}' for arm in ('sqce', 'sqmix') for seed in range(11, 19)}
    if len(cells) != 1520 or any(n != 1 for n in cells.values()) or {x[0] for x in cells} != runs:
        raise ValueError('run/question mapping mismatch')
    question_sets = [{question for run, question in cells if run == r} for r in runs]
    if any(len(q) != 95 or q != question_sets[0] for q in question_sets):
        raise ValueError('run question mismatch')
    if os.path.samefile(review1, review2):
        raise ValueError('same review file supplied twice')
    result = calculate(mapping, [read_review(review1, set(ids)), read_review(review2, set(ids))])
    result['input_sha256'] = {'packet': manifest['review_sha256'], 'mapping': manifest['mapping_sha256'],
                              'protocol': manifest['protocol_sha256'], 'reader1': digest(review1), 'reader2': digest(review2)}
    result['independence'] = 'Declared by operators; not established by file checks.'
    result['identical_review_file_content'] = digest(review1) == digest(review2)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--key', type=Path, required=True)
    p.add_argument('--reader1', type=Path, required=True)
    p.add_argument('--reader2', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = analyze(args.packet, args.key, args.reader1, args.reader2)
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(result, f, indent=2, sort_keys=True); f.write('\n')


if __name__ == '__main__':
    main()
