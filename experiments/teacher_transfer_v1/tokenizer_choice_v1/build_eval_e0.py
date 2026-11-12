#!/usr/bin/env python3
"""Inventory the Q&A factory's full source documents for E0 containment.

This is only the source-inventory stage: it does not build or certify an eval set.
"""
import argparse
import csv
import hashlib
import json
import io
import re
import tarfile
import unicodedata
from pathlib import Path

QA = Path('/Volumes/NVM/Tensor64-Private/working/qa-pilot')
STORE = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1/TRAIN.utf8.bin')


def add_source(sources, doc_id, digest, offset, length, family):
    if not isinstance(doc_id, str) or not doc_id or not isinstance(digest, str) or len(digest) != 64:
        raise ValueError('missing document identity or digest')
    if not isinstance(offset, int) or offset < 0 or not isinstance(length, int) or length <= 0 or not family:
        raise ValueError(f'invalid span or family for {doc_id}')
    value = (digest, offset, length, family)
    if doc_id in sources and sources[doc_id] != value:
        raise ValueError(f'conflicting source records: {doc_id}')
    sources[doc_id] = value


def inventory(qa):
    sources = {}
    shard1 = sorted(qa.glob('shard1*/**/source.jsonl'))
    p2_roots = ('p2-luna-terra-v1', 'p2-luna-terra-clean-v1')
    p2_files = [sorted((qa / root).glob('units/*/source.jsonl')) for root in p2_roots]
    if not shard1 or any(not group for group in p2_files):
        raise ValueError('missing shard1 or p2-luna-terra source records')
    files = shard1 + [path for group in p2_files for path in group]
    plans = sorted(qa.glob('shard2-plan-*/plan-s2.json'))
    if not files or not plans:
        raise ValueError('missing shard1 source records or shard2 plans')
    for path in files:
        with path.open() as f:
            for line in f:
                p = json.loads(line)['p2']
                add_source(sources, p['doc_id'], p['document_sha256'], p['document_offset'],
                           p['document_length'], p['source_family'])
    for path in plans:
        for unit in json.loads(path.read_text())['units']:
            src = unit.get('source')
            if unit.get('pool') == 'persona':
                continue  # persona fact cards are not P2 documents
            if not src:
                raise ValueError(f"missing source: {unit.get('unit_id')}")
            add_source(sources, src['doc_id'], src['sha256'], src['offset'], src['length'], src['source_family'])
    return sources


def kept_exclusions(qa):
    """Pin every current kept list and resolve each unit to its source family."""
    paths = sorted(qa.glob('filter*/kept.tsv'))
    names = {p.parent.name for p in paths}
    if not {'filter-v1', 'filter-v1b'} <= names or not any(n.startswith('filter-v2.partial-') for n in names):
        raise ValueError('missing required kept lists')
    pins, units = [], set()
    for path in paths:
        data = path.read_bytes()
        pins.append({'path': str(path), 'sha256': hashlib.sha256(data).hexdigest()})
        for row in csv.reader(data.decode('utf-8').splitlines(), delimiter='\t'):
            if len(row) != 5 or not row[0] or not row[1] or '/' in row[1] or row[1] in ('.', '..'):
                raise ValueError(f'invalid kept row in {path}')
            root = Path(row[0]).resolve()
            if not root.is_relative_to(qa.resolve()):
                raise ValueError(f'kept root outside QA directory: {root}')
            units.add((str(root), row[1]))
    documents = {}
    for root, unit in sorted(units):
        source = Path(root) / 'units' / unit / 'source.jsonl'
        raw = source.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if not rows:
            raise ValueError(f'empty unit source: {source}')
        for row in rows:
            p2 = row['p2']
            key = (p2['doc_id'], p2['document_sha256'], p2['source_family'])
            if not all(key):
                raise ValueError(f'incomplete source: {source}')
            documents[key] = {'doc_id': key[0], 'sha256': key[1], 'source_family': key[2]}
    if not units or not documents:
        raise ValueError('empty kept exclusion union')
    return {'schema': 't64-e0-kept-exclusions-v1', 'kept_files': pins,
            'unit_count': len(units), 'units': [{'root': a, 'unit': b} for a, b in sorted(units)],
            'documents': [documents[key] for key in sorted(documents)],
            'future_filter_v2_rule': 'Recheck final filter-v2 when available; only remove items.'}


def persona_cards(qa):
    """Collect fact cards from plan prompts, checking the bound source digest."""
    plans = sorted(qa.glob('shard2-plan-*/plan-s2.json'))
    if not plans:
        raise ValueError('missing shard2 plans')
    cards = {}
    for path in plans:
        for unit in json.loads(path.read_text())['units']:
            if unit.get('pool') != 'persona':
                continue
            prompt = unit['prompt']
            start = prompt.find('<<<')
            end = prompt.find('>>>', start + 3)
            if start < 0 or end < 0:
                raise ValueError(f"missing fact card: {unit['unit_id']}")
            text = prompt[start + 3:end].strip()
            source = unit['source']
            digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
            if not text or digest != source['sha256']:
                raise ValueError(f"fact card hash mismatch: {unit['unit_id']}")
            record = {'id': source['doc_id'], 'source_family': source['source_family'],
                      'sha256': digest, 'text': text}
            key = (record['id'], digest)
            if key in cards and cards[key] != record:
                raise ValueError(f"conflicting fact card metadata: {record['id']}")
            cards[key] = record
    if not cards:
        raise ValueError('missing persona fact cards')
    return cards


def export_cards(cards, out):
    with out.open('x', encoding='utf-8') as dest:
        for key in sorted(cards):
            dest.write(json.dumps(cards[key], ensure_ascii=False) + '\n')


def export(sources, store, out):
    """Verify each full UTF-8 document against its recorded hash before export."""
    rows = []
    with store.open('rb') as inp:
        for doc_id, (digest, offset, length, family) in sorted(sources.items()):
            inp.seek(offset)
            data = inp.read(length)
            if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f'document hash mismatch: {doc_id}')
            rows.append({'id': doc_id, 'source_family': family, 'sha256': digest, 'text': data.decode('utf-8')})
    with out.open('x', encoding='utf-8') as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False) + '\n')


# Candidate construction is deterministic and independent of model/tokenizer scores.
CANDIDATE_PINS = {
    'sciq': '283d2d3605a1e9e58640a3eaa125086136ebcb79a6b8bfa69f82ebb57481a9af',
    'empathy': '56f234d77b7dd1f005fd365bb17769cfe346c3c84295b69bc069c8ccb83be03d',
}

# Human-written short stories: Project Gutenberg plain-text editions of public-domain fairy-tale and short-story
# collections (https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt), pinned by SHA-256. Replaces the model-written TinyStories.
GUTENBERG_PINS = {
        '2591': '377ebb8ca06cd8bc0b1015ddb54766c44f50dece731c53bb030f1cc00f54092a',
        '1597': 'f886b6c92c0c7884cb64059d84363f10977cfb12d0bc0b120c2207ce2f57b2f2',
        '17208': '841dcb2c23952a39319351258bd8d64aaaebeb39d177f4d6ef5f8547fecb3220',
        '236': '571353c4c69d127020fb16cd6a566f1d80101bc0fc3cf2b0c2ea5678bf4c769f',
        '2781': '92de2f58f18955871b7be4c162e17bf7724aeb42f3e995af1fdb0d19333a8744',
        '503': '212bd64fbd8d2f15312c90cd20f17f851186721804d00b187c7282a532075c3a',
        '540': '408fcb26a442a10bb6094dc453031a8b0a90ecbe8c3780c71097e14cca406199',
        '7871': '7631b11c6547e2d035168a510d0f2b858a3b875c4a518aebf35e636acb6e64f7',
        '902': '77ae1b3c7be77aea82b1f935e531e53f4df43db572cbc14af39d6cd0d5ba50da',
        '1661': '922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0',
        '2148': '159989d413c3240447627d0964a15ad10e4535ba1d25e0468c02f9ecdab9e12e',
}


def normalized(text):
    return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')


def candidate(kind, key, prompt, reference, source):
    if not prompt.strip() or not reference.strip():
        raise ValueError('empty candidate text')
    return {'id': f'{source}/{key}', 'kind': kind, 'source_family': source,
            'provenance': 'human',
            'raw_prompt': prompt, 'raw_reference': reference,
            'prompt': normalized(prompt), 'reference': normalized(reference)}


def gutenberg_paragraphs(text):
    start = re.search(r'\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n', text)
    end = re.search(r'\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK', text)
    body = text[start.end():end.start()] if start and end else text
    for paragraph in re.split(r'\n\s*\n', body.replace('\r\n', '\n')):
        paragraph = ' '.join(paragraph.split())
        if paragraph and not paragraph.isupper() and not re.search(r'\d|\[|\]|_|Illustration', paragraph):
            yield paragraph


def build_candidates(sciq, empathy, gutenberg):
    for name, path in (('sciq', sciq), ('empathy', empathy)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != CANDIDATE_PINS[name]:
            raise ValueError(f'candidate source pin mismatch: {name}')
    rows = []
    for line in sciq.read_text().splitlines():
        row = json.loads(line)
        rows.append(candidate('qa', row['id'], 'Question: ' + row['stem'] + '\nAnswer:', row['answer'], 'sciq'))
    with tarfile.open(empathy, 'r:gz') as archive:
        stream = io.TextIOWrapper(archive.extractfile('empatheticdialogues/test.csv'), encoding='utf-8', newline='')
        pending = {}
        for row in csv.DictReader(stream):
            conv = row['conv_id']
            index = int(row['utterance_idx'])
            if index == 1:
                pending[conv] = row['utterance'].replace('_comma_', ',')
            elif index == 2 and conv in pending:
                prompt = pending.pop(conv)
                reply = row['utterance'].replace('_comma_', ',')
                if len(prompt.split()) >= 4 and len(reply.split()) >= 4:
                    rows.append(candidate('chat', conv, prompt, reply, 'empathetic_dialogues'))
    for book, digest in sorted(GUTENBERG_PINS.items()):
        data = (gutenberg / f'pg{book}.txt').read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'gutenberg pin mismatch: {book}')
        for index, story in enumerate(gutenberg_paragraphs(data.decode('utf-8-sig'))):
            match = re.search(r'[.!?](?:["\'\u201d]?)(?:\s+)', story)
            if not match:
                continue
            prefix, continuation = story[:match.end()].strip(), story[match.end():].strip()
            if 24 <= len(continuation.split()) <= 96 and len(prefix.split()) >= 4:
                rows.append(candidate('story', f'{book}-{index}', 'Continue this story: ' + prefix, continuation, 'gutenberg'))
    # A fixed id-hash ordering (not quality selection), bounded per family.
    result = []
    for kind in ('qa', 'chat', 'story'):
        group = [row for row in rows if row['kind'] == kind]
        group.sort(key=lambda row: hashlib.sha256(row['id'].encode()).digest())
        result.extend(group[:1200])
    return result


def export_candidates(sciq, empathy, gutenberg, out):
    rows = build_candidates(sciq, empathy, gutenberg)
    with out.open('x', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return len(rows)


def containment_rows(row):
    stem = row['prompt']
    if row['kind'] == 'qa':
        if not stem.startswith('Question: ') or not stem.endswith('\nAnswer:'):
            raise ValueError('unexpected QA prompt template')
        stem = stem.removeprefix('Question: ').removesuffix('\nAnswer:')
    elif row['kind'] == 'story':
        if not stem.startswith('Continue this story: '):
            raise ValueError('unexpected story prompt template')
        stem = stem.removeprefix('Continue this story: ')
    elif row['kind'] != 'chat':
        raise ValueError('unknown candidate kind')
    return [{'id': row['id'] + '#stem', 'text': stem},
            {'id': row['id'] + '#gold', 'text': stem + ' ' + row['reference']}]


def export_containment_input(candidates, out):
    with candidates.open(encoding='utf-8') as inp, out.open('x', encoding='utf-8') as dest:
        for line in inp:
            for row in containment_rows(json.loads(line)):
                dest.write(json.dumps(row, ensure_ascii=False) + '\n')


def collect_flagged_keys(exact_paths, shingle_paths, expected_ids=None):
    if not exact_paths or not shingle_paths:
        raise ValueError('missing exact or shingle containment reports')
    flagged = {}
    for mode, paths in (('exact', exact_paths), ('shingle', shingle_paths)):
        for p in paths:
            path = Path(p)
            if not path.is_file():
                raise ValueError(f'missing {mode} containment report: {path}')
            with path.open(encoding='utf-8') as f:
                rows = json.load(f)
            if not isinstance(rows, list):
                raise ValueError(f'invalid {mode} containment report: {path}')
            if expected_ids is not None:
                ids = [r.get('id') for r in rows if isinstance(r, dict)]
                if (len(ids) != len(rows) or len(ids) != len(set(ids)) or
                        set(ids) != expected_ids):
                    raise ValueError(f'{mode} containment report coverage mismatch: {path}')
            for r in rows:
                if not isinstance(r, dict) or not isinstance(r.get('id'), str):
                    raise ValueError(f'invalid row in {mode} containment report: {path}')
                if mode == 'exact':
                    if r.get('distinct_shingles', 0) > 0 and r.get('matched', 0) >= 1:
                        key = r['id'].rpartition('#')[0]
                        kind = r['id'].rpartition('#')[2]
                        flagged.setdefault(key, []).append({
                            'report': str(path),
                            'rule': f'exact-{kind}',
                            'matched': r['matched'],
                            'first_ref': r.get('first_ref'),
                        })
                elif (r.get('distinct_shingles', 0) > 0 and
                      r['id'].endswith('#gold') and r.get('frac', 0.0) >= 0.5):
                    key = r['id'].rpartition('#')[0]
                    flagged.setdefault(key, []).append({
                        'report': str(path),
                        'rule': 'shingle-gold-ge50',
                        'matched': r['matched'],
                        'frac': r.get('frac'),
                        'first_ref': r.get('first_ref'),
                    })
    return flagged


def dedup_candidates(candidates):
    seen_prompts = set()
    deduped = []
    dropped = []
    for c in candidates:
        if c['prompt'] in seen_prompts:
            dropped.append(c['id'])
            continue
        seen_prompts.add(c['prompt'])
        deduped.append(c)
    return deduped, dropped


def assign_splits(candidates, dev_ratio=1/3):
    by_kind = {}
    for c in candidates:
        by_kind.setdefault(c['kind'], []).append(c)
    result = []
    for kind in sorted(by_kind):
        group = by_kind[kind]
        group.sort(key=lambda x: hashlib.sha256(x['id'].encode('utf-8')).digest())
        n_dev = int(len(group) * dev_ratio)
        for item in group[:n_dev]:
            row = dict(item)
            row['split'] = 'dev'
            result.append(row)
        for item in group[n_dev:]:
            row = dict(item)
            row['split'] = 'lockbox'
            result.append(row)
    result.sort(key=lambda x: x['id'])
    return result


def freeze_eval_set(candidates_path, exact_paths, shingle_paths, exclusions_path, out_dir):
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f'refusing to overwrite frozen eval set: {out}')
    with Path(candidates_path).open(encoding='utf-8') as f:
        candidates = [json.loads(line) for line in f if line.strip()]

    expected_ids = {f'{c["id"]}#{kind}' for c in candidates for kind in ('stem', 'gold')}
    flagged = collect_flagged_keys(exact_paths, shingle_paths, expected_ids)
    kept_contained = [c for c in candidates if c['id'] not in flagged]
    deduped, dedup_dropped = dedup_candidates(kept_contained)
    panel_items = assign_splits(deduped)

    if len(panel_items) < 600:
        raise ValueError(f'insufficient items after filtering: {len(panel_items)} < 600')
    exclusions_bytes = Path(exclusions_path).read_bytes()
    out.mkdir(parents=True, exist_ok=False)

    panel_path = out / 'panel.jsonl'
    with panel_path.open('w', encoding='utf-8') as f:
        for item in panel_items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    flags_path = out / 'containment_flags.json'
    flags_path.write_text(json.dumps(flagged, indent=2, sort_keys=True))

    exclusions_target = out / 'exclusions.json'
    if Path(exclusions_path).resolve() != exclusions_target.resolve():
        exclusions_target.write_bytes(exclusions_bytes)

    counts_by_kind = {}
    counts_by_split = {}
    counts_by_kind_split = {}
    counts_by_provenance = {}
    for item in panel_items:
        k = item['kind']
        s = item['split']
        p = item['provenance']
        counts_by_kind[k] = counts_by_kind.get(k, 0) + 1
        counts_by_split[s] = counts_by_split.get(s, 0) + 1
        counts_by_kind_split[f'{k}_{s}'] = counts_by_kind_split.get(f'{k}_{s}', 0) + 1
        counts_by_provenance[p] = counts_by_provenance.get(p, 0) + 1

    file_pins = {}
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name != 'manifest.json':
            file_pins[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()

    manifest = {
        'schema': 't64-tokenizer-e0-evalset-v1',
        'panel_file': panel_path.name,
        'panel_sha256': file_pins[panel_path.name],
        'total_items': len(panel_items),
        'story_fraction': round(counts_by_kind.get('story', 0) / len(panel_items), 4),
        'counts_by_kind': counts_by_kind,
        'counts_by_split': counts_by_split,
        'counts_by_kind_split': counts_by_kind_split,
        'counts_by_provenance': counts_by_provenance,
        'source_pins': {**CANDIDATE_PINS, 'gutenberg': GUTENBERG_PINS},
        'source_licenses': {
            'sciq': 'CC-BY-NC-3.0',
            'empathy': 'CC-BY-NC-4.0',
            'gutenberg': 'Project Gutenberg public domain (US), human-written pre-1929 texts',
        },
        'containment_scan': {
            'exact_reports': [str(p) for p in exact_paths],
            'shingle_reports': [str(p) for p in shingle_paths],
            'candidates_total': len(candidates),
            'flagged_count': len(flagged),
            'kept_after_containment': len(kept_contained),
            'dedup_dropped_count': len(dedup_dropped),
            'final_panel_count': len(panel_items),
        },
        'files_sha256': file_pins,
    }

    manifest_path = out / 'manifest.json'
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode('utf-8')
    manifest_path.write_bytes(manifest_bytes)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze-out-dir', type=Path)
    p.add_argument('--freeze-candidates', type=Path)
    p.add_argument('--freeze-exact', type=Path, nargs='+')
    p.add_argument('--freeze-shingle', type=Path, nargs='+')
    p.add_argument('--freeze-exclusions', type=Path)
    p.add_argument('--contain-candidates', type=Path)
    p.add_argument('--contain-out', type=Path)
    p.add_argument('--candidate-out', type=Path)
    p.add_argument('--sciq', type=Path)
    p.add_argument('--empathy', type=Path)
    p.add_argument('--gutenberg', type=Path, help='directory with the pinned pg<id>.txt books')
    p.add_argument('--qa', type=Path, default=QA)
    p.add_argument('--store', type=Path, default=STORE)
    p.add_argument('--out', type=Path)
    p.add_argument('--persona-out', type=Path)
    p.add_argument('--exclusions-out', type=Path)
    args = p.parse_args()
    if args.freeze_out_dir:
        if not all((args.freeze_candidates, args.freeze_exact, args.freeze_shingle, args.freeze_exclusions)):
            p.error('freeze mode requires --freeze-candidates, --freeze-exact, --freeze-shingle and --freeze-exclusions')
        m = freeze_eval_set(args.freeze_candidates, args.freeze_exact, args.freeze_shingle, args.freeze_exclusions, args.freeze_out_dir)
        print(f"froze {m['total_items']} items in {args.freeze_out_dir} (manifest {m['files_sha256'][m['panel_file']]})")
        return
    if args.contain_candidates:
        if not args.contain_out:
            p.error('contain mode requires --contain-out')
        export_containment_input(args.contain_candidates, args.contain_out)
        return
    if args.candidate_out:
        if not all((args.sciq, args.empathy, args.gutenberg)):
            p.error('candidate mode requires --sciq, --empathy and --gutenberg')
        print(f'exported {export_candidates(args.sciq, args.empathy, args.gutenberg, args.candidate_out)} candidates (not a frozen set)')
        return
    if not all((args.out, args.persona_out, args.exclusions_out)):
        p.error('inventory mode requires all three output paths')
    sources = inventory(args.qa)
    cards = persona_cards(args.qa)
    exclusions = kept_exclusions(args.qa)
    outputs = [args.out, args.persona_out, args.exclusions_out]
    if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
        raise FileExistsError('refusing to overwrite output')
    export(sources, args.store, args.out)
    export_cards(cards, args.persona_out)
    with args.exclusions_out.open('x', encoding='utf-8') as f:
        json.dump(exclusions, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write('\n')
    print(f'exported {len(sources)} verified documents and {len(cards)} verified persona cards')


if __name__ == '__main__':
    main()
