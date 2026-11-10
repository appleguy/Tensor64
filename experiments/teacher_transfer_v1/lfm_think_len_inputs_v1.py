#!/usr/bin/env python3
"""Select the fixed closed-book question set from private Tensor64 inputs."""
import argparse
import hashlib
import json
import random
from pathlib import Path

KEPT = Path('/Volumes/NVM/Tensor64-Private/working/tokenizer_control_v1/ce-kept-v2/kept.jsonl')
SHARD2 = Path('/Volumes/NVM/Tensor64-Private/working/qa-pilot/shard2-run-v3/units')
SEED = 641314


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_kept(path):
    grouped = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            users = [m['content'].strip() for m in row['messages'] if m.get('role') == 'user']
            if not users or not row.get('unit'):
                continue
            grouped.setdefault(row['unit'], []).append((row, users[-1]))
    rng = random.Random(SEED)
    units = sorted(grouped)
    chosen_units = sorted(rng.sample(units, 120))
    result = []
    for i, unit in enumerate(chosen_units):
        rows = grouped[unit]
        row, question = rows[rng.randrange(len(rows))]
        result.append({'id': f'k{i:03d}', 'source': 'kept', 'document': unit,
                       'bundle': row.get('bundle'), 'question': question})
    return result


def load_persona(root):
    items = []
    for path in sorted(root.glob('s2-p-*/receipt.json')):
        doc = json.loads(path.read_text(encoding='utf-8'))
        response = doc.get('result', {}).get('response', '')
        try:
            pairs = json.loads(response).get('pairs', [])
        except (json.JSONDecodeError, AttributeError):
            continue
        if len(pairs) != 3:
            continue
        questions = [p.get('question', '').strip() for p in pairs]
        if all(questions):
            items.append((path.parent.name, questions))
    if len(items) < 10:
        raise ValueError(f'Need 10 persona receipt batches (30 questions), found {len(items)}')
    rng = random.Random(SEED + 1)
    selected = rng.sample(sorted(items), 10)
    return [{'id': f'p{i:03d}', 'source': 'shard2-persona', 'document': unit,
             'question': question}
            for i, (unit, question) in enumerate(
                (item for unit, questions in selected for item in ((unit, q) for q in questions)))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('/Volumes/NVM/Tensor64-Private/working/lfm-think-len/prompts.jsonl'))
    args = p.parse_args()
    questions = load_kept(KEPT) + load_persona(SHARD2)
    if len(questions) != 150 or len({q['id'] for q in questions}) != 150:
        raise ValueError('Question set must contain 120 kept and 30 persona questions.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(f'Refusing to overwrite prompt set: {args.out}')
    with args.out.open('x', encoding='utf-8') as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False, separators=(',', ':')) + '\n')
    print(json.dumps({'path': str(args.out), 'count': len(questions),
                      'kept_sha256': digest(KEPT), 'persona_receipts': len(
                          list(SHARD2.glob('s2-p-*/receipt.json'))),
                      'seed': SEED}, sort_keys=True))


if __name__ == '__main__':
    main()
