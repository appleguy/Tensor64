#!/usr/bin/env python3
"""Make local review chunks from a completed grounded generation and its kept input."""
import argparse
import json
from pathlib import Path
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.generate_seqkd_grounded import KEPT_SHA, classify, digest, grounded_prompt


def make_chunks(kept, generated, manifest, out, size=10):
    if size < 1 or size > 100:
        raise ValueError('chunk size must be 1..100')
    if digest(kept.read_bytes()) != KEPT_SHA:
        raise ValueError('kept hash mismatch')
    metadata = json.loads(manifest.read_text(encoding='utf-8'))
    if metadata.get('kept_sha256') != KEPT_SHA or metadata.get('output_sha256') != digest(generated.read_bytes()) or metadata.get('max_tokens') != 160:
        raise ValueError('generation manifest mismatch')
    rows = [json.loads(x) for x in kept.read_text(encoding='utf-8').splitlines()]
    answers = [json.loads(x) for x in generated.read_text(encoding='utf-8').splitlines()]
    if len(rows) != 2133 or len(answers) != len(rows) or metadata.get('rows') != len(rows):
        raise ValueError('membership count mismatch')
    selected, seen = [], set()
    for row, answer in zip(rows, answers):
        key = (row['candidate_id'], row['candidate_sha256'])
        if key in seen or key != (answer['candidate_id'], answer['candidate_sha256']) or answer['context_sha256'] != digest(grounded_prompt(row).encode('utf-8')):
            raise ValueError('candidate or context mismatch')
        seen.add(key)
        status = classify(answer)
        if answer.get('status') != status:
            raise ValueError('status mismatch')
        if status == 'pending_review':
            selected.append({'candidate_id': row['candidate_id'], 'answer_sha8': digest(answer['answer'].encode('utf-8'))[:8], 'context': row['messages'][:-1], 'reviewed_reference': row['messages'][-1]['content'], 'generated_answer': answer['answer']})
    if len({(x['candidate_id'], x['answer_sha8']) for x in selected}) != len(selected):
        raise ValueError('ambiguous review binding')
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f'grounded-{i//size+1:03d}.json' for i in range(0, len(selected), size)]
    if any(p.exists() for p in paths):
        raise FileExistsError('chunk already exists')
    for path, i in zip(paths, range(0, len(selected), size)):
        with path.open('x', encoding='utf-8') as f:
            json.dump(selected[i:i+size], f, ensure_ascii=False, indent=1)
    return len(selected), len(paths)


def main():
    p = argparse.ArgumentParser()
    for name in ('kept', 'generated', 'manifest', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--size', type=int, default=10)
    a = p.parse_args()
    rows, chunks = make_chunks(a.kept, a.generated, a.manifest, a.out, a.size)
    print(f'rows={rows} chunks={chunks}')

if __name__ == '__main__':
    main()
