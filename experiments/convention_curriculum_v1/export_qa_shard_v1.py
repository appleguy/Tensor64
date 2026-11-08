"""Compile, qualify and pair-deduplicate factory runs into one screened shard."""
import argparse
import json
import sys
from pathlib import Path

from experiments.convention_curriculum_v1.compile_qa_diagnostic_v1 import PRIVATE, sha
from experiments.convention_curriculum_v1.compile_p2_qa_v1 import compile_run
from experiments.convention_curriculum_v1.qualify_p2_qa_v1 import P2_ROOT, qualify, select_complete_pairs
from experiments.g2b_sft_design import chat_leakage_receipt as leakage, chat_rights_receipt as rights
from experiments.g2b_sft_design.source_manifest import read_manifest


def write_json(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write('\n')


def deduplicate_pairs(records):
    """Keep first complete pair only if both supervised targets are globally new."""
    groups = {}
    complete = select_complete_pairs(records)
    if len(complete) != len(records):
        raise ValueError('duplicate or incomplete pair identity in qualified runs')
    for row in complete:
        groups.setdefault(row['pair_id'], []).append(row)
    selected, seen, dropped = [], set(), 0
    for rows in groups.values():
        keys = []
        for row in rows:
            target = [n for n in row['labels'] if n != -100]
            if not target or target[-1] != 1 or len(target) != row['supervised_tokens']:
                raise ValueError('invalid assistant/EOS target')
            keys.append(sha(json.dumps(target, separators=(',', ':')).encode()))
        if len(set(keys)) != 2 or any(k in seen for k in keys):
            dropped += 1
            continue
        seen.update(keys)
        selected.extend(rows)
    return selected, dropped


def export(runs, out):
    out = out.resolve()
    if not out.is_relative_to(PRIVATE) or out == PRIVATE or out.exists():
        raise ValueError('output must be a new private directory')
    out.mkdir(parents=True, mode=0o700)
    all_rows = []
    for index, (plan, root) in enumerate(runs, 1):
        rows = compile_run(plan, root)
        work = out / f'run-{index}'
        work.mkdir(mode=0o700)
        source = work / 'pilot-source.jsonl'
        with source.open('x', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
        manifest = {'version': 1, 'role': 'TRAIN', 'phase': 'sft',
                    'train_source_families': sorted({r['source_family'] for r in rows}),
                    'sources': [{'source_id': 'p2-qa-pilot', 'path': source.name,
                                 'sha256': sha(source.read_bytes()), 'kind': 'chat'}]}
        candidate = work / 'pilot-manifest.json'
        write_json(candidate, manifest)
        result = qualify(candidate, sha(candidate.read_bytes()), work / 'qualified', plan, root)
        all_rows.extend(read_manifest(Path(result['manifest']), result['manifest_sha256'], 'TRAIN')['records'])
    chosen, dropped = deduplicate_pairs(all_rows)
    if not chosen:
        raise ValueError('no complete pairs after deduplication')
    source = out / 'deduplicated-pairs.jsonl'
    with source.open('x', encoding='utf-8') as f:
        for row in chosen:
            clean = {k: v for k, v in row.items() if k not in ('source_id', 'kind')}
            f.write(json.dumps(clean, ensure_ascii=False, sort_keys=True) + '\n')
    manifest = {'version': 1, 'role': 'TRAIN', 'phase': 'sft',
                'train_source_families': sorted({r['source_family'] for r in chosen}),
                'sources': [{'source_id': 'p2-qa-shard', 'path': source.name,
                             'sha256': sha(source.read_bytes()), 'kind': 'chat'}]}
    candidate = out / 'before-final-screen.json'
    write_json(candidate, manifest)
    final = out / 'manifest.json'
    result = leakage.build(candidate, sha(candidate.read_bytes()), final, out / 'leakage-receipt.json', P2_ROOT, sys.argv[1:])
    if result['status'] != 'PASS' or result['dropped_records'] or result['remaining_records'] != len(chosen):
        raise ValueError('merged final leakage check failed')
    verdict = rights.build(final, sha(final.read_bytes()), P2_ROOT, sys.argv[1:])
    write_json(out / 'rights-receipt.json', verdict)
    if verdict['status'] != 'PASS':
        raise ValueError('merged final rights check failed')
    return {'manifest': str(final), 'manifest_sha256': sha(final.read_bytes()),
            'pairs': len(chosen)//2, 'duplicate_pairs_dropped': dropped,
            'unique_labels': sum(r['supervised_tokens'] for r in chosen), 'status': 'PASS'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', nargs=2, action='append', required=True, metavar=('PLAN', 'ROOT'))
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export([(Path(p), Path(r)) for p, r in args.run], args.out_dir)))


if __name__ == '__main__':
    main()
