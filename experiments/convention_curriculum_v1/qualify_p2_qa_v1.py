"""Screen and rights-check compiled P2 pairs before marking them accepted."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from experiments.convention_curriculum_v1.compile_qa_diagnostic_v1 import PRIVATE, sha
from experiments.convention_curriculum_v1.compile_p2_qa_v1 import compile_run
from experiments.g2b_sft_design import chat_leakage_receipt as leakage, chat_rights_receipt as rights
from experiments.g2b_sft_design.source_manifest import read_manifest

P2_ROOT = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')


def select_complete_pairs(survivors):
    groups = defaultdict(list)
    for r in survivors:
        groups[r['pair_id']].append(r)
    selected = []
    for rows in groups.values():
        if len(rows) != 2:
            continue
        if {r['voice'] for r in rows} != {'neutral', 'ultra'} or rows[0]['p2_doc_ids'] != rows[1]['p2_doc_ids']:
            raise ValueError('invalid paired survivor')
        selected.extend(rows)
    return selected

def verify_compiled_records(records, expected):
    stripped = [{k: v for k, v in row.items() if k not in ('source_id', 'kind')} for row in records]
    if stripped != expected:
        raise ValueError('manifest records do not match recompiled Forge review, P2 sources, NAR context and native tokenizer')


def qualify(manifest, digest, out, plan, run_root):
    out = out.resolve()
    if not out.is_relative_to(PRIVATE) or out == PRIVATE or out.exists():
        raise ValueError('qualification output must be a new Tensor64-Private directory')
    original = read_manifest(manifest, digest, 'TRAIN', allow_unaccepted=True)
    records = original['records']
    verify_compiled_records(records, compile_run(plan, run_root))
    if any(r.get('accepted_for_training') is not False or r.get('call_context') != 'no-guidance-reported' or r.get('critic_family') != 'same-family' for r in records):
        raise ValueError('only explicitly unaccepted, no-Guidance-reported same-family records can be qualified')
    out.mkdir(parents=True, mode=0o700)
    screened = out / 'screened-candidates.json'
    screen_receipt = out / 'candidate-leakage.json'
    # The screen correctly reports FAIL for unaccepted candidates, but its
    # filtered manifest retains precisely the records that survived screening.
    screen = leakage.build(manifest, digest, screened, screen_receipt, P2_ROOT, sys.argv[1:])
    if not screen['remaining_records']:
        raise ValueError('no records survived lexical screening')
    screened_sha = sha(screened.read_bytes())
    check = rights.build(screened, screened_sha, P2_ROOT, sys.argv[1:])
    (out / 'candidate-rights.json').write_text(json.dumps(check, indent=2, sort_keys=True) + '\n')
    bad = [b for b in check['offending_records'] if b['reasons'] != ['not_accepted_for_training']]
    if bad:
        raise ValueError('rights check found disallowed citations')
    survivors = read_manifest(screened, screened_sha, 'TRAIN', allow_unaccepted=True)['records']
    selected = select_complete_pairs(survivors)
    if not selected:
        raise ValueError('no complete pairs survived lexical screening')
    # The pinned rights check and lexical screen have already succeeded for
    # each selected pair; only now mark accepted under the lead's rule.
    source = out / 'accepted-pairs.jsonl'
    with source.open('x') as f:
        for r in selected:
            row = {k: v for k, v in r.items() if k not in ('source_id', 'kind')}
            row['accepted_for_training'] = True
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    source_obj = json.loads(Path(manifest).read_bytes())
    source_obj['sources'] = [{'source_id': 'p2-qa-accepted', 'path': source.name, 'sha256': sha(source.read_bytes()), 'kind': 'chat'}]
    source_obj['train_source_families'] = sorted({r['source_family'] for r in selected})
    provisional = out / 'accepted-before-recheck.json'
    provisional.write_text(json.dumps(source_obj, indent=2, sort_keys=True) + '\n')
    final = out / 'manifest.json'
    final_screen = leakage.build(provisional, sha(provisional.read_bytes()), final, out / 'leakage-receipt.json', P2_ROOT, sys.argv[1:])
    if final_screen['status'] != 'PASS' or final_screen['remaining_records'] != len(selected) or final_screen['dropped_records']:
        raise ValueError('final leakage recheck failed')
    final_rights = rights.build(final, sha(final.read_bytes()), P2_ROOT, sys.argv[1:])
    (out / 'rights-receipt.json').write_text(json.dumps(final_rights, indent=2, sort_keys=True) + '\n')
    if final_rights['status'] != 'PASS':
        raise ValueError('final rights recheck failed')
    return {'manifest': str(final), 'manifest_sha256': sha(final.read_bytes()), 'pairs': len(selected)//2,
            'supervised_tokens': sum(r['supervised_tokens'] for r in selected), 'screen_dropped_records': len(screen['dropped_records']),
            'critic_family': 'same-family', 'status': 'PASS'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(qualify(a.manifest, a.manifest_sha256, a.out_dir, a.plan, a.run_root)))

if __name__ == '__main__':
    main()
