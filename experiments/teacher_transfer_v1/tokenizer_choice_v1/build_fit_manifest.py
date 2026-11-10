#!/usr/bin/env python3
"""Snapshot the tokenizer fit inputs and rebuild the legacy fit with row provenance."""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working')
VAULT = Path('/Volumes/Vault/Agentic/Tensor64/working')
V2 = VAULT / 'tokenizer_choice_v2'
V3 = VAULT / 'tokenizer_choice_v3'
QA_PATTERNS = (
    'shard1-w*/run/units/*/*/reviewed-v*.json',
    'shard1-w*/run/units/*/*/drafts-v*.json',
    'shard1-redo-notes/run/units/*/*/drafts-v*.json',
    'p2-luna-terra*/units/*/*/drafts-v*.json',
)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def snapshot_file(src, dest, entries):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    digest = sha(dest)
    entries.append((dest.relative_to(V3 / 'sources').as_posix(), digest, dest.stat().st_size))
    dest.chmod(0o444)

def make_snapshot():
    root = V3 / 'sources'
    if root.exists():
        verify_snapshot(root)
        current = sha(Path(__file__).with_name('bakeoff_v2.py'))
        pinned = next((row['sha256'] for row in csv.DictReader(
            (root / 'SHA256SUMS.tsv').open(), delimiter='\t') if row['source_file'] == 'builder/bakeoff_v2.py'), None)
        if current != pinned:
            raise ValueError('builder differs from the immutable snapshot; start a new versioned source snapshot')
        return root
    root.mkdir(parents=True)
    entries = []
    for name in ('TRAIN.jsonl', 'EVAL.jsonl'):
        src = PRIVATE / 'g2b_tokenizer_t50/p1-views-v1' / name
        snapshot_file(src, root / 'p1' / name, entries)
    for name in ('TRAIN.jsonl', 'EVAL.jsonl'):
        snapshot_file(PRIVATE / 'corpus_admission_p1_v1' / name,
                      root / 'admission' / name, entries)
    qasrc = PRIVATE / 'qa-pilot'
    for rel in ('filter-v1/kept.tsv',):
        snapshot_file(qasrc / rel, root / 'qa' / rel, entries)
    for pattern in QA_PATTERNS:
        for src in sorted(qasrc.glob(pattern)):
            snapshot_file(src, root / 'qa' / src.relative_to(qasrc), entries)
    snapshot_file(VAULT / 't64-corpus/public_domain_literature_diagnostic_20261011/clean/pg11.txt',
                  root / 'alice' / 'pg11.txt', entries)
    # The hand-authored panel is in the original builder; retain its exact code with the sources.
    snapshot_file(Path(__file__).with_name('bakeoff_v2.py'), root / 'builder' / 'bakeoff_v2.py', entries)
    index = root / 'SHA256SUMS.tsv'
    with index.open('w', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(('source_file', 'sha256', 'byte_count'))
        w.writerows(sorted(entries))
    index.chmod(0o444)
    for directory, _, _ in os.walk(root, topdown=False):
        Path(directory).chmod(0o555)
    return root

def verify_snapshot(root):
    with (root / 'SHA256SUMS.tsv').open(newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            path = root / row['source_file']
            if sha(path) != row['sha256'] or path.stat().st_size != int(row['byte_count']):
                raise ValueError(f'snapshot changed: {path}')

def validate_rows(fit_rows, manifest_rows, root):
    if len(fit_rows) != len(manifest_rows):
        raise ValueError(f'fit/manifest row mismatch: {len(fit_rows)} vs {len(manifest_rows)}')
    source_hashes = {}
    for i, (fit, row) in enumerate(zip(fit_rows, manifest_rows)):
        if row['row_id'] != str(i) or fit['sha256'] != row['row_sha256'] or sha_text(fit['text']) != fit['sha256']:
            raise ValueError(f'row mapping mismatch at {i}')
        if len(fit['text'].encode('utf-8')) != int(row['byte_count']):
            raise ValueError(f'byte count mismatch at {i}')
        source = row['source_file']
        if source not in source_hashes:
            source_hashes[source] = sha(root / source)
        if source_hashes[source] != row['source_file_sha256']:
            raise ValueError(f'source hash mismatch at {i}')

def main():
    root = make_snapshot()
    verify_snapshot(root)
    run = V3 / 'build'
    if not run.exists():
        env = os.environ.copy()
        env.update(T64_TOKENIZER_SOURCE_ROOT=str(root), T64_TOKENIZER_OUTPUT_DIR=str(run),
                   T64_TOKENIZER_FIT_ONLY='1')
        builder = Path(__file__).with_name('bakeoff_v2.py')
        subprocess.run([sys.executable, str(builder)], check=True, env=env, cwd=ROOT)
    elif not ((run / 'fit.jsonl').exists() or (V3 / 'fit_v3.jsonl').exists()) or not (run / '_fit-provenance.tsv').exists():
        raise FileExistsError(f'Incomplete build output already exists: {run}')
    verify_snapshot(root)
    if (run / 'fit.jsonl').exists():
        (run / 'fit.jsonl').replace(V3 / 'fit_v3.jsonl')
    raw = run / '_fit-provenance.tsv'
    manifest = V3 / 'manifest.tsv'
    if not manifest.exists():
        with raw.open(newline='') as rf, manifest.open('w', newline='') as mf:
            rows = csv.DictReader(rf, delimiter='\t')
            w = csv.writer(mf, delimiter='\t', lineterminator='\n')
            w.writerow(('row_id', 'row_sha256', 'source_file', 'source_file_sha256', 'source_family', 'category', 'byte_count'))
            for row in rows:
                source = Path(row['source_file'])
                try:
                    source_name = source.relative_to(root).as_posix()
                except ValueError:
                    raise ValueError(f'row source outside immutable snapshot: {source}')
                w.writerow((row['row_id'], row['row_sha256'], source_name, row['source_file_sha256'],
                            row['source_family'], row['category'], row['byte_count']))
        manifest.chmod(0o444)

    # Assert exact row coverage and source pins, then publish the family inventory.
    fit_rows = [json.loads(line) for line in (V3 / 'fit_v3.jsonl').open()]
    with manifest.open(newline='') as f:
        mr = list(csv.DictReader(f, delimiter='\t'))
    validate_rows(fit_rows, mr, root)

    families = defaultdict(Counter)
    category = Counter(); sources = Counter(); source_rows = Counter()
    for row in mr:
        families[row['source_family']][row['category']] += 1
        category[row['category']] += int(row['byte_count'])
        sources[row['source_file']] += int(row['byte_count'])
        source_rows['p1_train' if row['source_file'] == 'p1/TRAIN.jsonl' else 'qa-drafts'] += 1
    old_category = {'answers':1476152,'conversation':10753093,'general':26463124,'visitor_markdown':1318244}
    category_delta = {k: category[k] - old_category[k] for k in old_category}
    old = [json.loads(line) for line in (V2 / 'fit.jsonl').open()]
    old_hashes = {r['sha256'] for r in old}; new_hashes = {r['sha256'] for r in fit_rows}
    family_path = V3 / 'FAMILIES.md'
    with family_path.open('w') as f:
        f.write('# Tokenizer fit v3 source families\n\n')
        f.write(f'Fit rows: {len(fit_rows)}; manifest rows: {len(mr)}; all rows map one-to-one by row_id and row SHA-256.\n\n')
        f.write(f'`fit_v3.jsonl` SHA-256 `{sha(V3 / "fit_v3.jsonl")}`; `manifest.tsv` SHA-256 `{sha(manifest)}`.\n\n')
        f.write('Declared family list (family → category row counts). A `|` joins membership labels; split it and apply containment checks independently to each label (for example, factory cluster and generator):\n')
        for family in sorted(families):
            f.write(f'- `{family}`: ' + ', '.join(f'{k}={v}' for k, v in sorted(families[family].items())) + '\n')
        f.write('\nUTF-8 byte totals by category: ' + json.dumps(dict(sorted(category.items())), sort_keys=True) + '\n')
        f.write('Category byte delta vs v2 NOTE (v3 − v2): ' + json.dumps(dict(sorted(category_delta.items())), sort_keys=True) + '\n')
        f.write(f'Rows by source: {json.dumps(dict(sorted(source_rows.items())), sort_keys=True)}; old NOTE counts were p1_train=9225, qa-drafts=8376.\n')
        f.write(f'Row-set difference vs v2 fit: old-only={len(old_hashes - new_hashes)}, new-only={len(new_hashes - old_hashes)}; old={len(old)}, new={len(fit_rows)}.\n')
        f.write(f'Unique source files: {len(sources)}. Per-source byte totals are in `build-summary.json`; files and SHA-256 pins are in `sources/SHA256SUMS.tsv`.\n')
    report = {
        'old_rows': len(old), 'new_rows': len(fit_rows),
        'old_only_rows': len(old_hashes - new_hashes), 'new_only_rows': len(new_hashes - old_hashes),
        'old_category_bytes_NOTE': old_category,
        'new_category_bytes': dict(sorted(category.items())),
        'category_byte_delta': dict(sorted(category_delta.items())),
        'old_source_counts_NOTE': {'p1_train': 9225, 'qa-drafts': 8376},
        'new_source_counts': dict(sorted(source_rows.items())),
        'new_source_bytes': dict(sorted(sources.items())),
        'manifest_sha256': sha(manifest), 'fit_v3_sha256': sha(V3/'fit_v3.jsonl'),
        'families': len(families), 'source_files': len(sources),
    }
    (V3 / 'build-summary.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(json.dumps(report, indent=2, sort_keys=True))

def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

if __name__ == '__main__':
    main()
