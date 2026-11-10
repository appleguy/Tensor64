"""Screen chat turns with the pinned P2 Screens and emit a filtered manifest.

The output is a lexical screen, not semantic review, source rights or admission.
All accepted records retain their original fields and source identity; screened
records are listed in the receipt and never appear in the output manifest.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

from experiments.g2b_sft_design.chat_rights_receipt import sha
from experiments.g2b_sft_design.production_p2_binding import P2_RECEIPT
from experiments.g2b_sft_design.source_manifest import read_manifest


def filter_records(records, screen):
    kept, dropped = [], []
    for record in records:
        if record.get('kind') != 'chat':
            raise ValueError('leakage input must contain only chat')
        hits = []
        # Screen both the complete dialogue and each turn independently. The
        # latter avoids hiding whole-document overlap by concatenation.
        texts = ['\n'.join(turn[1] for turn in record['turns'])] + [turn[1] for turn in record['turns']]
        for index, text in enumerate(texts):
            reason, detail = screen.scan(text)
            if reason:
                hits.append({'part': 'dialogue' if index == 0 else f'turn_{index - 1}', 'reason': reason, 'detail': detail})
        if hits:
            dropped.append({'record_id': record['record_id'], 'hits': hits})
        else:
            kept.append(record)
    return kept, dropped


def screen_status(obj, original_records, kept):
    """An explicit empty SFT is a skip, never a filtered-away chat PASS."""
    empty_sft = (obj.get('phase') == 'sft' and obj.get('empty_sft') is True
                 and obj.get('sources') == [] and not original_records)
    return ('PASS' if empty_sft or (kept and all(r.get('accepted_for_training') is True for r in kept)) else 'FAIL', empty_sft)


def build(manifest, manifest_sha, output_manifest, output_receipt, p2_root, argv):
    manifest, root, output_manifest, output_receipt = map(Path, (manifest, p2_root, output_manifest, output_receipt))
    if root.resolve() != Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1').resolve():
        raise ValueError('P2 checker has a fixed original-data root')
    chat = read_manifest(manifest, manifest_sha, 'TRAIN', allow_unaccepted=True, allow_empty_sft=True)
    admission_path = root / 'receipt.json'
    if sha(admission_path) != P2_RECEIPT:
        raise ValueError('P2 receipt hash mismatch')
    admission = json.loads(admission_path.read_text())
    inputs = {str(admission_path.resolve()): P2_RECEIPT, str(manifest.resolve()): manifest_sha}
    for n in ('admission_lib.py', 'extend_train.py', 'admit_v2.py', 'pass1.py', 'DEV.jsonl', 'EVAL.jsonl'):
        path = root / n
        digest = sha(path)
        if digest != admission['output_files'][n]['sha256']:
            raise ValueError('P2 checker input hash mismatch: ' + n)
        inputs[str(path.resolve())] = digest
    sys.path.insert(0, str(root))
    from extend_train import Screens
    screen = Screens()
    panel_manifest = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_evaluation_v1/MANIFEST.sha256')
    inputs[str(panel_manifest.resolve())] = sha(panel_manifest)
    expected = {line.split(None, 1)[1].strip(): line.split(None, 1)[0] for line in panel_manifest.read_text().splitlines() if line.strip()}
    for path in screen.paths:
        digest = sha(path)
        if path.parent == panel_manifest.parent and digest != expected.get(path.name):
            raise ValueError('panel hash mismatch: ' + path.name)
        inputs[str(path.resolve())] = digest
    for row in screen.hold:
        path = Path(row['original_utf8']['path'])
        if str(path.resolve()) not in inputs:
            digest = sha(path)
            if digest != admission['output_files'][row['split'] + '.utf8.bin']['sha256']:
                raise ValueError('P2 holdout bytes hash mismatch')
            inputs[str(path.resolve())] = digest
    obj = json.loads(manifest.read_text())
    for source in obj['sources']:
        path = (manifest.parent / source['path']).resolve()
        inputs[str(path)] = source['sha256']
    kept, dropped = filter_records(chat['records'], screen)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    if output_manifest.exists() or output_receipt.exists():
        raise FileExistsError('output already exists')
    by_source = {s['source_id']: [] for s in obj['sources']}
    for row in kept:
        by_source[row['source_id']].append({k: v for k, v in row.items() if k not in ('source_id', 'kind')})
    sources = []
    for i, source in enumerate(obj['sources']):
        rows = by_source[source['source_id']]
        if not rows:
            continue
        file = output_manifest.parent / f'{output_manifest.stem}.source-{i}.jsonl'
        with file.open('x') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
        sources.append({'source_id': source['source_id'], 'path': file.name, 'kind': 'chat', 'sha256': sha(file)})
    obj['sources'] = sources
    output_manifest.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    out_sha = sha(output_manifest)
    # An explicitly empty SFT is a bound skip, not admission of empty decay or
    # a PASS when screening removed all nonempty inputs. The pinned screen and
    # holdout checks above still execute for this zero-record case.
    status, empty_sft = screen_status(obj, chat['records'], kept)
    result = {'schema': 't64-g2b-chat-leakage-v1', 'status': status, 'role': 'TRAIN',
              'manifest_sha256': out_sha, 'input_manifest_sha256': manifest_sha,
              'checks': ['13gram', 'minhash', 'dev', 'eval', 'panels', 'references'],
              'tool_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'arguments': argv, 'inputs_sha256': inputs, 'dropped_records': dropped,
              'input_records': len(chat['records']), 'remaining_records': len(kept), 'empty_sft': empty_sft,
              'limitations': 'P2 lexical thresholds only; not semantic review, rights or admission'}
    output_receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--p2-root', required=True)
    p.add_argument('--output-manifest', required=True)
    p.add_argument('--output-receipt', required=True)
    a = p.parse_args()
    result = build(a.manifest, a.manifest_sha256, a.output_manifest, a.output_receipt, a.p2_root, sys.argv[1:])
    print(result['status'], result['remaining_records'], 'remaining')
    return 0 if result['status'] == 'PASS' else 1

if __name__ == '__main__':
    raise SystemExit(main())
