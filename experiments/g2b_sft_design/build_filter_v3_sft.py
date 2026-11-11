"""Resolve filter-v3 reviewed Q&A into a pinned private SFT source manifest."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from experiments.convention_curriculum_v1.forge import check_seal


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(kept):
    rows, cache, identities = [], {}, set()
    for line in kept.read_text(encoding='utf8').splitlines():
        root, group, voice, cid, expected = line.split('\t')
        if voice not in ('neutral', 'ultra'):
            raise ValueError('invalid voice')
        directory = Path(root) / 'units' / group / voice
        if '/shard1-' in root:
            review = directory / 'qa-critic-reviewed.json'
        else:
            candidates = [p for p in directory.glob('reviewed-v*.json') if re.fullmatch(r'reviewed-v\d+\.json', p.name)]
            if not candidates:
                raise ValueError('missing numbered review')
            review = max(candidates, key=lambda p: int(re.search(r'v(\d+)', p.name).group(1)))
        if review not in cache:
            obj = json.loads(review.read_text(encoding='utf8'))
            check_seal(obj, 'review_bundle_sha256')
            cache[review] = (obj, sha(review))
        obj, review_sha = cache[review]
        matches = [c for c in obj['drafts']['candidates'] if c['candidate_id'] == cid]
        reviews = [r for r in obj['reviews'] if r['candidate_id'] == cid]
        if len(matches) != 1 or len(reviews) != 1:
            raise ValueError('ambiguous candidate or review')
        candidate, verdict = matches[0], reviews[0]
        check_seal(candidate, 'candidate_sha256')
        if candidate['candidate_sha256'] != expected or verdict['candidate_sha256'] != expected or verdict['verdict'] != 'accept':
            raise ValueError('candidate hash or acceptance mismatch')
        identity = (cid, expected)
        if identity in identities:
            raise ValueError('duplicate candidate and hash')
        identities.add(identity)
        msgs = candidate['messages']
        if len(msgs) != 2 or [m['role'] for m in msgs] != ['user', 'assistant']:
            raise ValueError('expected single question and answer')
        sources = obj['drafts']['packet']['sources']
        by_id = {source['source_id']: source for source in sources}
        cited = sorted(set(candidate['source_ids']))
        if not cited or any(i not in by_id or by_id[i].get('p2', {}).get('doc_id') != i for i in cited):
            raise ValueError('missing P2 grounding identity')
        families = {by_id[i]['p2']['source_family'] for i in cited}
        if len(families) != 1:
            raise ValueError('multiple source families need explicit policy')
        rows.append({'record_id': cid + ':' + expected, 'role': 'TRAIN', 'accepted_for_training': True,
                     'source_family': next(iter(families)), 'p2_doc_ids': cited,
                     'turns': [[m['role'], m['content']] for m in msgs],
                     'candidate_id': cid, 'candidate_sha256': expected, 'filter_voice': voice,
                     'filter_group': group, 'review_path': str(review), 'review_sha256': review_sha})
    return rows


def pair(rows):
    groups = defaultdict(lambda: {'neutral': [], 'ultra': []})
    for row in rows:
        key = (row['filter_group'], row['turns'][0][1], row['source_family'], tuple(row['p2_doc_ids']))
        groups[key][row['filter_voice']].append(row)
    paired = 0
    for voices in groups.values():
        n = sorted(voices['neutral'], key=lambda r: r['record_id'])
        u = sorted(voices['ultra'], key=lambda r: r['record_id'])
        for neutral, ultra in zip(n, u):
            pair_id = hashlib.sha256((neutral['record_id'] + '\0' + ultra['record_id']).encode()).hexdigest()
            for row in (neutral, ultra):
                row.update(pair_id=pair_id, voice=row['filter_voice'])
            paired += 1
    counts = Counter(r['filter_voice'] for r in rows if 'pair_id' not in r)
    return {'pairs': paired, 'unpaired': dict(counts)}


def build(kept, output):
    if output.exists():
        raise FileExistsError('output already exists')
    rows = resolve(kept)
    if not rows:
        raise ValueError('empty filtered set')
    report = pair(rows)
    output.mkdir(parents=True, mode=0o700)
    source = output / 'reviewed.jsonl'
    source.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in rows), encoding='utf8')
    manifest = {'version': 1, 'role': 'TRAIN', 'phase': 'sft',
                'train_source_families': sorted({r['source_family'] for r in rows}),
                'sources': [{'source_id': 'qa-filter-v3', 'path': source.name, 'kind': 'chat', 'sha256': sha(source)}]}
    path = output / 'manifest.json'
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n', encoding='utf8')
    report.update(records=len(rows), filter_sha256=sha(kept), manifest_sha256=sha(path),
                  source_sha256=sha(source), status='reviewed_not_admitted')
    (output / 'resolution.json').write_text(json.dumps(report, sort_keys=True, indent=2) + '\n', encoding='utf8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kept', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(build(args.kept, args.output), sort_keys=True))


if __name__ == '__main__':
    main()
