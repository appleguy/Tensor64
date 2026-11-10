"""Build a source-citation rights receipt; this does not review factual grounding.

Each TRAIN chat record must have a nonempty ``p2_doc_ids`` list. All citations
must be admitted TRAIN document IDs, absent from DEV, EVAL and EXCLUDED. The
pinned P2 admission's rights restrictions continue to apply to derived text.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from experiments.g2b_sft_design.production_p2_binding import P2_RECEIPT
from experiments.g2b_sft_design.source_manifest import read_manifest


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_records(records, roles):
    bad = []
    for record in records:
        ids = record.get('p2_doc_ids')
        reasons = []
        if record.get('accepted_for_training') is not True:
            reasons.append('not_accepted_for_training')
        if record.get('kind') != 'chat':
            reasons.append('not_chat')
        if not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x for x in ids):
            reasons.append('missing_or_invalid_p2_doc_ids')
        else:
            for doc_id in ids:
                if doc_id not in roles['TRAIN']:
                    reasons.append('not_admitted_train:' + doc_id)
                for role in ('DEV', 'EVAL', 'EXCLUDED'):
                    if doc_id in roles[role]:
                        reasons.append('forbidden_' + role.lower() + ':' + doc_id)
                if doc_id in roles['TRAIN'] and not roles['TRAIN'][doc_id]:
                    reasons.append('train_rights_invalid:' + doc_id)
        if reasons:
            bad.append({'record_id': record['record_id'], 'reasons': sorted(set(reasons))})
    return bad


def build(manifest, manifest_sha, root, argv):
    manifest, root = Path(manifest), Path(root)
    chat = read_manifest(manifest, manifest_sha, 'TRAIN', allow_unaccepted=True, allow_empty_sft=True)
    receipt_path = root / 'receipt.json'
    if sha(receipt_path) != P2_RECEIPT:
        raise ValueError('P2 receipt hash mismatch')
    admission = json.loads(receipt_path.read_text())
    inputs = {str(receipt_path.resolve()): P2_RECEIPT, str(manifest.resolve()): manifest_sha}
    obj = json.loads(manifest.read_text())
    for source in obj['sources']:
        inputs[str((manifest.parent / source['path']).resolve())] = source['sha256']
    roles = {'TRAIN': {}, 'DEV': set(), 'EVAL': set(), 'EXCLUDED': set()}
    # Only retain cited TRAIN IDs; still inspect every pinned role file.
    wanted = {i for r in chat['records'] for i in (r.get('p2_doc_ids') if isinstance(r.get('p2_doc_ids'), list) else []) if isinstance(i, str)}
    for role in roles:
        path = root / (role + '.jsonl')
        digest = sha(path)
        if digest != admission['output_files'][path.name]['sha256']:
            raise ValueError('P2 ' + role + ' hash mismatch')
        inputs[str(path.resolve())] = digest
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                doc_id = row['doc_id']
                if doc_id not in wanted:
                    continue
                if role == 'TRAIN':
                    rights = row.get('rights', {})
                    roles[role][doc_id] = (row.get('split') == 'TRAIN' and row.get('role') == 'train'
                        and row.get('exclusion') is None and rights.get('status') == 'not_flagged_by_pinned_gate'
                        and rights.get('private_research_only_release_unreviewed') is False)
                else:
                    roles[role].add(doc_id)
    bad = check_records(chat['records'], roles)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    return {'schema': 't64-g2b-chat-rights-v1', 'status': 'FAIL' if bad else 'PASS', 'role': 'TRAIN',
            'manifest_sha256': manifest_sha, 'tool_commit': commit, 'arguments': argv,
            'inputs_sha256': inputs, 'offending_records': bad, 'records_checked': len(chat['records']),
            'rights': 'P2 TRAIN inherited; private research use; no release clearance claimed'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--p2-root', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    result = build(args.manifest, args.manifest_sha256, args.p2_root, sys.argv[1:])
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(result['status'])
    return 0 if result['status'] == 'PASS' else 1

if __name__ == '__main__':
    raise SystemExit(main())
