#!/usr/bin/env python3
"""Freeze a blind, descriptive review of the existing fixed-95 generations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets

ARMS = ('sqce', 'sqmix')
SEEDS = range(11, 19)
FROZEN_PROTOCOL_SHA256 = 'd47ada5dc38a2941a5ee168c4673d7bbc0048bfb25c9fbeccb20c26efb7b8ec3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_frozen_protocol(path):
    protocol = path.read_bytes()
    if hashlib.sha256(protocol).hexdigest() != FROZEN_PROTOCOL_SHA256:
        raise ValueError('frozen review protocol digest mismatch')
    return protocol


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def collect(root, references, expected, arms=ARMS, seeds=SEEDS):
    refs = read_jsonl(references)
    questions = {r['question']: r['id'] for r in refs}
    if len(refs) != 95 or len(questions) != 95 or len(set(questions.values())) != 95:
        raise ValueError('reference question or ID duplication/count')
    records = []
    for arm in arms:
        for seed in seeds:
            run = f'{arm}{seed}'
            path = root / f'loop-{run}' / 'generations.jsonl'
            if sha(path) != expected[run]:
                raise ValueError(f'generation digest mismatch: {run}')
            rows = [r for r in read_jsonl(path) if r['kind'] == 'evalq']
            prompts = [r['prompt'] for r in rows]
            if len(rows) != 95 or len(set(prompts)) != 95 or set(prompts) != set(questions):
                raise ValueError(f'question join mismatch: {run}')
            for row in rows:
                if not isinstance(row['gen'], str):
                    raise ValueError(f'invalid generation: {run}')
                records.append((run, questions[row['prompt']], row['prompt'], row['gen']))
    return records


def write_packet(out, records, inputs, protocol):
    protocol_sha = hashlib.sha256(protocol).hexdigest()
    if protocol_sha != FROZEN_PROTOCOL_SHA256 or inputs.get('protocol_sha256') != protocol_sha:
        raise ValueError('frozen review protocol digest mismatch')
    # New private directory and exclusive files avoid replacing an existing blind.
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    (out / 'review').mkdir(mode=0o700)
    (out / 'key').mkdir(mode=0o700)
    rng = secrets.SystemRandom()
    rng.shuffle(records)
    review, key = [], []
    for run, question_id, prompt, response in records:
        item = secrets.token_hex(16)
        review.append({'item_id': item, 'question': prompt, 'response': response})
        key.append({'item_id': item, 'run': run, 'question_id': question_id})
    if len({r['item_id'] for r in key}) != len(key):
        raise ValueError('random item collision')
    def save(path, obj, lines=False):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as f:
            if lines:
                for row in obj:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
            else:
                json.dump(obj, f, indent=2, sort_keys=True); f.write('\n')
    def save_bytes(path, data):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
    packet = out / 'review' / 'items.jsonl'
    save_bytes(out / 'review' / 'PROTOCOL.md', protocol)
    save(packet, review, True)
    save(out / 'key' / 'mapping.jsonl', key, True)
    save(out / 'key' / 'manifest.json', {**inputs, 'items': len(records), 'review_sha256': sha(packet), 'mapping_sha256': sha(out / 'key' / 'mapping.jsonl')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--references', type=Path, required=True)
    p.add_argument('--readiness', type=Path, help='manifest of generation digests (required for the default sqce/sqmix cohort)')
    p.add_argument('--arms', help='comma-separated arms (default sqce,sqmix); non-default cohorts digest the loop-*/generations.jsonl found under --root')
    p.add_argument('--seeds', help='first-last seed range, e.g. 11-14 (default 11-18)')
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    protocol = read_frozen_protocol(args.protocol)
    protocol_sha = hashlib.sha256(protocol).hexdigest()
    arms = tuple(args.arms.split(',')) if args.arms else ARMS
    seeds = range(*(lambda a, b: (a, b + 1))(*map(int, args.seeds.split('-')))) if args.seeds else SEEDS
    if (arms, seeds) == (ARMS, SEEDS):
        if not args.readiness:
            raise ValueError('--readiness is required for the default cohort')
        state = json.loads(args.readiness.read_text())
        expected = state['generations']['sha256']
        required = {f'{a}{s}' for a in ARMS for s in SEEDS}
        if set(expected) != required:
            raise ValueError('generation manifest does not describe the full fixed cohort')
        readiness_sha = sha(args.readiness)
    else:  # new cohort: digests are taken from the files as found and recorded in the key manifest
        expected = {f'{a}{s}': sha(args.root / f'loop-{a}{s}' / 'generations.jsonl') for a in arms for s in seeds}
        readiness_sha = None
    # Pin the source-recovered reference bundle, used only to join IDs.
    refs_sha = sha(args.references)
    if refs_sha != '1679373d1f996bc21c05c3c06c133988717a0151f4f2edf450e172ab1227eac4':
        raise ValueError('reference bundle digest mismatch')
    records = collect(args.root, args.references, expected, arms, seeds)
    write_packet(args.out, records, {'references_sha256': refs_sha, 'readiness_sha256': readiness_sha, 'protocol_sha256': protocol_sha, 'generations_sha256': expected, 'scope': 'prior-used development; references unverified; descriptive ratings only'}, protocol)
    print(f'Prepared {len(records)} blinded items in {args.out / "review"}; key retained separately.')


if __name__ == '__main__':
    main()
