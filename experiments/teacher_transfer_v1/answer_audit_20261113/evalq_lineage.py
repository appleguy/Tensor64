#!/usr/bin/env python3
"""Recover the fixed-95 loop panel's source IDs/references, without scoring answers.

The source references are not independently verified human gold. Keep the
recovered text bundle private; only aggregate hashes/counts are printed.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

PANELS = {
    'gate_panel': (20, '3851eb81335519921b70c281eb11b2a99d737e6a08119526e4039e704fcaaa53'),
    'diagnostic_panel': (20, '58cfd3ceabb1ec88475cb187a0d356a2be685c6d7c070973e4fd5164a13e0c18'),
    'reserve_retry_panel': (20, '5beb32f45ab8a7143bc42167336ebc7af0586fdf71efff0b79ff9956d4fc9064'),
    'sampler_selection_panel': (20, '65385895f919830bd144e9043a5cc923f8aa6a97f9492a711b83e01ae275ef0a'),
    'should_terminate_eos': (15, 'bb562527db7d595d18399a96178a7e5f73a25aaa3fb27575c093109dd6b103e5'),
}
LOOP_SHA = '8679799943be14d1127b0a8d119332e68bf3d0c04fbfb040ac5adfa8eb533aa6'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(path, pin):
    data = Path(path).read_bytes()
    if digest(data) != pin:
        raise ValueError('source hash mismatch: ' + Path(path).name)
    rows = [json.loads(line) for line in data.decode('utf8').splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError('source row must be an object')
    return rows


def recover(panels, loop):
    baseline = read_pinned(loop, LOOP_SHA)
    if (len(baseline) != 400 or Counter(r.get('kind') for r in baseline) != {'evalq': 95, 'trainq': 305}
            or any(set(r) != {'question', 'kind'} or not isinstance(r['question'], str)
                   or not r['question'].strip() for r in baseline)
            or len({r['question'] for r in baseline}) != 400):
        raise ValueError('unexpected fixed-400 question panel')
    result, seen_questions, seen_ids = [], set(), set()
    for name, (count, pin) in PANELS.items():
        rows = read_pinned(Path(panels) / (name + '.jsonl'), pin)
        if len(rows) != count:
            raise ValueError('source panel count mismatch: ' + name)
        for line, row in enumerate(rows, 1):
            for key in ('id', 'question', 'neutral_reference', 'ultra_reference'):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError('missing source identity/reference: ' + name)
            if row['question'] in seen_questions or row['id'] in seen_ids:
                raise ValueError('ambiguous source question or ID')
            seen_questions.add(row['question'])
            seen_ids.add(row['id'])
            result.append({
                'id': row['id'], 'question': row['question'],
                'question_sha256': digest(row['question'].encode('utf8')),
                'neutral_reference': row['neutral_reference'], 'ultra_reference': row['ultra_reference'],
                'source_panel': name, 'source_line': line, 'source_sha256': pin,
            })
    # Replay the actual five-file concatenation order; fuzzy/text-normalized joins
    # would hide a different source or prompt transformation.
    if [(r['kind'], r['question']) for r in baseline[:95]] != [('evalq', r['question']) for r in result]:
        raise ValueError('fixed-95 order or exact source question mismatch')
    if any(r['kind'] != 'trainq' for r in baseline[95:]):
        raise ValueError('training questions interleaved with evalq')
    payload = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in result).encode('utf8')
    receipt = {
        'schema': 'tensor64-fixed95-source-lineage-v1', 'loop_questions_sha256': LOOP_SHA,
        'source_panels': {name: {'rows': count, 'sha256': pin} for name, (count, pin) in PANELS.items()},
        'matched_questions': len(result), 'unique_source_ids': len(seen_ids),
        'exact_order_match': True, 'references_per_question': 2,
        'private_references_sha256': digest(payload),
        'independent_human_verification': False,
        'reference_author_provenance': 'not established by this source join',
        'training_and_selection_exposure': 'unresolved; G2-B panels include sampler-selection and retry sets',
        'historical_generation_execution_authenticated': False,
        'quality_scored': False, 'teacher_selected': False,
    }
    return payload, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panels', type=Path, required=True)
    parser.add_argument('--loop', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new private output directory')
    args = parser.parse_args()
    payload, receipt = recover(args.panels, args.loop)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, data in (
        ('references.jsonl', payload),
        ('receipt.json', (json.dumps(receipt, indent=2, sort_keys=True) + '\n').encode('utf8')),
    ):
        path = args.out / name
        with path.open('xb') as stream:
            path.chmod(0o600)
            stream.write(data)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == '__main__':
    main()
