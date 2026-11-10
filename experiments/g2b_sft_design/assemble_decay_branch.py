"""Assemble an admitted, supply-limited G2-B decay draft (no training).

Inputs are qa-filter kept TSV and explicitly named, already-qualified manifests.
It never promotes raw critic output. A thin-supply SFT is bound to empty_sft;
if supply could support 16 updates, stop instead of silently discarding SFT.
"""
import argparse
import json
from pathlib import Path
import sqlite3

from experiments.g2b_sft_design import chat_leakage_receipt as leakage
from experiments.g2b_sft_design import chat_rights_receipt as rights
from experiments.g2b_sft_design.chat_token_store import build_manifest_chat_store
from experiments.g2b_sft_design.source_manifest import read_manifest

TOKENIZER_SHA = '21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c'
P2 = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')
PRIVATE = Path('/Volumes/NVM/Tensor64-Private').resolve()
CHECKS = {'13gram', 'minhash', 'dev', 'eval', 'panels', 'references'}


def dump_new(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, sort_keys=True, indent=2)
        f.write('\n')


def selected(kept, manifests):
    wanted = set()
    for line in kept.read_text().splitlines():
        fields = line.split('\t')
        if len(fields) != 5:
            raise ValueError('invalid filter row')
        _, _, _, cid, digest = fields
        wanted.add((cid, digest))
    found, provenance = {}, []
    for manifest in manifests:
        digest = rights.sha(manifest)
        for name in ('rights', 'leakage'):
            receipt = json.loads((manifest.parent / (name + '-receipt.json')).read_text())
            if (receipt.get('schema') != 't64-g2b-chat-' + name + '-v1'
                or receipt.get('status') != 'PASS' or receipt.get('role') != 'TRAIN'
                or receipt.get('manifest_sha256') != digest
                or (name == 'leakage' and not CHECKS.issubset(receipt.get('checks', [])))):
                raise ValueError('invalid source ' + name + ' receipt: ' + str(manifest))
        doc = read_manifest(manifest, digest, 'TRAIN')
        provenance.append({'manifest': str(manifest), 'sha256': digest})
        for row in doc['records']:
            rid, candidate_sha = row['record_id'], row.get('candidate_sha256')
            if (rid, candidate_sha) not in wanted:
                continue
            clean = {k: v for k, v in row.items() if k not in ('source_id', 'kind')}
            if rid in found and found[rid] != clean:
                raise ValueError('qualified source identity conflict: ' + rid)
            found[rid] = clean
    return [found[k] for k in sorted(found)], len(wanted), provenance


def assemble(kept, manifests, output, stable_sha, tokenizer):
    output = output.resolve()
    if not output.is_relative_to(PRIVATE) or output == PRIVATE or output.exists():
        raise ValueError('output must be a new private directory')
    if len(stable_sha) != 64 or any(c not in '0123456789abcdef' for c in stable_sha):
        raise ValueError('expected staged stable bundle SHA256')
    rows, wanted, provenance = selected(kept, manifests)
    if not rows:
        raise ValueError('no independently qualified kept records')
    # One complete record occupies one window. This is a safe upper bound even
    # before pairing and prior exposure restrictions; stable was general-only.
    if len(rows) * 4 // 512 >= 16:
        raise ValueError('SFT may reach 16 updates: perform full paired SFT planning, do not empty-skip')
    output.mkdir(mode=0o700)
    source = output / 'input.jsonl'
    with source.open('x') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    families = sorted({r['source_family'] for r in rows})
    base = {'version': 1, 'role': 'TRAIN', 'train_source_families': families}
    input_manifest = output / 'decay-input.json'
    dump_new(input_manifest, {**base, 'phase': 'decay', 'sources': [
        {'source_id': 'filter-qualified', 'path': source.name, 'sha256': rights.sha(source), 'kind': 'chat'}]})
    decay = output / 'decay.json'
    leak = output / 'decay-leakage.json'
    report = leakage.build(input_manifest, rights.sha(input_manifest), decay, leak, P2, ['assemble_decay_branch'])
    if report['status'] != 'PASS' or report['remaining_records'] != len(rows):
        raise ValueError('decay leakage failed or removed records; inspect receipt')
    dr = rights.build(decay, rights.sha(decay), P2, ['assemble_decay_branch'])
    dump_new(output / 'decay-rights.json', dr)
    if dr['status'] != 'PASS':
        raise ValueError('decay rights failed; inspect receipt')
    empty_in = output / 'empty-input.json'
    dump_new(empty_in, {**base, 'phase': 'sft', 'empty_sft': True, 'sources': []})
    empty = output / 'empty-sft.json'
    er = leakage.build(empty_in, rights.sha(empty_in), empty, output / 'empty-leakage.json', P2, ['assemble_decay_branch'])
    if er['status'] != 'PASS' or not er['empty_sft'] or er['remaining_records']:
        raise ValueError('empty SFT leakage failed')
    er = rights.build(empty, rights.sha(empty), P2, ['assemble_decay_branch'])
    dump_new(output / 'empty-rights.json', er)
    if er['status'] != 'PASS' or er['records_checked'] != 0:
        raise ValueError('empty SFT rights failed')
    receipt = json.loads((P2 / 'receipt.json').read_text())
    dev_sha = receipt['output_files']['DEV.jsonl']['sha256']
    store = output / 'decay.sqlite'
    build_manifest_chat_store(decay, rights.sha(decay), tokenizer, TOKENIZER_SHA, dev_sha, 256, store)
    with sqlite3.connect(store) as db:
        count, labels = db.execute('SELECT count(*),sum(n_labels) FROM chat').fetchone()
    def ref(name):
        return {'path': name, 'sha256': rights.sha(output / name)}
    draft = {'schema': 't64-g2b-branch-bundle-v1', 'stable_bundle_sha256': stable_sha,
             'decay': {'manifest': ref('decay.json'), 'rights': ref('decay-rights.json'),
                       'leakage': ref('decay-leakage.json'), 'chat_store': ref('decay.sqlite')},
             'sft': {'manifest': ref('empty-sft.json'), 'rights': ref('empty-rights.json'),
                     'leakage': ref('empty-leakage.json'), 'chat_store': ref('decay.sqlite')}}
    dump_new(output / 'draft-branch.json', draft)
    capacity = {'status': 'bounded_not_realized', 'filter_rows': wanted, 'qualified_kept': count,
                'unique_chat_targets': labels, 'max_chat_targets_at_four_uses': 4 * labels,
                'max_chat_windows': 4 * count, 'sft_updates': 0, 'sft_reason': 'upper bound below 16 updates',
                'decay_target_ratio': [61, 120], 'unavailable_chat': 'substitute admitted general',
                'general_window_upper_bound': 21900 * 512, 'general_window_four_use_capacity': 4 * 2969499,
                'note': 'actual decay valid targets depend on hold sampler state and replay; not realized counts',
                'source_manifests': provenance, 'filter_sha256': rights.sha(kept),
                'draft_sha256': rights.sha(output / 'draft-branch.json')}
    dump_new(output / 'capacity.json', capacity)
    return capacity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kept', type=Path, required=True)
    p.add_argument('--qualified-manifest', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stable-sha', required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(assemble(a.kept, a.qualified_manifest, a.output, a.stable_sha, a.tokenizer), sort_keys=True))

if __name__ == '__main__':
    main()
