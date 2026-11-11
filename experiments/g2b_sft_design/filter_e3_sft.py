"""Quarantine Q&A overlapping pinned E3 answer and SeqKD reference panels."""
import argparse
import hashlib
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from experiments.g2b_sft_design.build_filter_v3_sft import pair, sha
from experiments.g2b_sft_design.source_manifest import read_manifest

P2 = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')
ANSWER_SHA = '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1'
SEQKD_SHA = 'f3d14657583c5ca6028a4629a0854b9c9fa306634bc59b7fc55e5756cc6b1491'


def read_jsonl(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def partition(records, index, units, exact_index=None):
    kept, dropped = [], []
    for record in records:
        hits = []
        for turn in record['turns']:
            found = list(index.scan(turn[1]))
            for unit_id in (exact_index or {}).get(normalized(turn[1]), ()):
                found.append({'unit': unit_id, 'methods': ['exact_normalized_text']})
            for hit in found:
                unit = units[hit['unit']]
                hits.append({'set': unit['set'], 'item': unit['item'], 'field': unit['field'],
                             'methods': hit['methods']})
        if hits:
            dropped.append({'record_id': record['record_id'], 'hits': hits})
        else:
            kept.append({k: v for k, v in record.items() if k not in ('source_id', 'kind', 'pair_id', 'voice')})
    return kept, dropped


def build(manifest, manifest_sha, answers, seqkd, output):
    if sha(answers) != ANSWER_SHA or sha(seqkd) != SEQKD_SHA:
        raise ValueError('E3 panel SHA mismatch')
    if output.exists():
        raise FileExistsError('output already exists')
    src = read_manifest(manifest, manifest_sha, 'TRAIN')
    answer_rows, seq_rows = read_jsonl(answers), read_jsonl(seqkd)
    if len(answer_rows) != 391 or len(seq_rows) != 2133:
        raise ValueError('unexpected E3 panel size')
    sys.path.insert(0, str(P2))
    from admission_lib import PanelIndex
    units = []
    for i, row in enumerate(answer_rows):
        for field in ('prompt', 'answer'):
            units.append({'set': 'answer391', 'item': str(i), 'field': field, 'text': row[field]})
    for i, row in enumerate(seq_rows):
        for message in row['messages']:
            units.append({'set': 'seqkd2133_superset', 'item': str(i), 'field': message['role'], 'text': message['content']})
    index = PanelIndex(units)
    exact_index = defaultdict(list)
    for i, unit in enumerate(units):
        exact_index[normalized(unit['text'])].append(i)
    kept, dropped = partition(src['records'], index, units, exact_index)
    if not kept:
        raise ValueError('E3 screen removed every record')
    stats = pair(kept)
    output.mkdir(parents=True, mode=0o700)
    source = output / 'screened-e3.jsonl'
    source.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in kept), encoding='utf8')
    doc = {'version': 1, 'role': 'TRAIN', 'phase': 'sft',
           'train_source_families': sorted({r['source_family'] for r in kept}),
           'sources': [{'source_id': 'qa-filter-v3-e3-screened', 'path': source.name,
                        'kind': 'chat', 'sha256': sha(source)}]}
    out_manifest = output / 'input.json'
    out_manifest.write_text(json.dumps(doc, sort_keys=True, indent=2) + '\n', encoding='utf8')
    receipt = {'status': 'PASS', 'input_manifest_sha256': manifest_sha, 'manifest_sha256': sha(out_manifest),
               'answer_panel_sha256': ANSWER_SHA, 'seqkd_panel_sha256': SEQKD_SHA,
               'records_checked': len(src['records']), 'records_remaining': len(kept),
               'dropped_records': dropped, 'pairing': stats,
               'limitations': 'P2 lexical and near-window overlap; not semantic leakage clearance'}
    (output / 'e3-screen.json').write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n', encoding='utf8')
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'answers', 'seqkd', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    a = p.parse_args()
    r = build(a.manifest, a.manifest_sha256, a.answers, a.seqkd, a.output)
    print(json.dumps({k: r[k] for k in ('records_checked', 'records_remaining', 'pairing', 'manifest_sha256')}))


if __name__ == '__main__':
    main()
