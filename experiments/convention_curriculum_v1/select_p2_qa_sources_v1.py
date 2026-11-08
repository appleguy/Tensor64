"""Select bounded P2 TRAIN passages for unreviewed Q&A authoring, not training.

This does not admit source rights or generated examples. Only the TRAIN manifest
and byte store are opened. Excerpts retain byte offsets into the hashed document.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')
PRIVATE = Path('/Volumes/NVM/Tensor64-Private').resolve()
RECEIPT_SHA = '1095cbec50b0eb4a6fce1b5bba89e3be1d18c6de070c0d8c1c9b20a6f81d477d'
TRAIN_SHA = '11bd54e9c89a824eda1f74bd32262eb6a4b23478a4f5755d9026d4eec3710865'
TOPICS = ('retro_games_hardware', 'science_nature_stable_knowledge', 'english_language_narratives', 'grounded_conversation', 'explicit_ultra_persona')


# Conservative child-safety prefilter, not a semantic safety certification.
UNSUITABLE = re.compile(r"\b(?:violence|violent|murder|homicide|rape|raped|sexual|sexually|pornograph\w*|traffick\w*|abus\w*|self[ -]harm|suicide|suicidal|drugs?|narcotics?|cocaine|heroin|methamphetamine|torture|terroris\w*|genocide)\b", re.IGNORECASE)

def unsuitable_reason(text):
    match = UNSUITABLE.search(text)
    return match.group(0).lower() if match else None


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def extract(row, store, limit=1800):
    if row.get('role') != 'train' or row.get('split') != 'TRAIN' or row.get('topic_class') not in TOPICS:
        raise ValueError('not an eligible P2 TRAIN topic')
    if row.get('exclusion') is not None or row.get('rights', {}).get('status') != 'not_flagged_by_pinned_gate':
        raise ValueError('source is excluded or rights gate is flagged')
    ref = row['original_utf8']
    offset, length = ref['offset'], ref['length']
    if not isinstance(offset, int) or not isinstance(length, int) or offset < 0 or not 8 <= length <= 4_000_000:
        raise ValueError('invalid original document span')
    store.seek(offset)
    raw = store.read(length)
    if len(raw) != length or hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise ValueError('original document hash mismatch')
    text = raw.decode('utf-8')[:limit]
    if len(text.strip()) < 100:
        raise ValueError('passage is too short')
    excerpt = text.encode('utf-8')
    return {'doc_id': row['doc_id'], 'source_family': row['source_family'], 'topic_class': row['topic_class'],
            'role': 'train', 'document_sha256': row['sha256'], 'document_offset': offset,
            'document_length': length, 'excerpt_start': 0, 'excerpt_end': len(excerpt),
            'excerpt_sha256': hashlib.sha256(excerpt).hexdigest(), 'excerpt': text,
            'rights': row['rights']}


def select(root, per_topic, exclude_families=(), topic_quotas=None):
    if not 1 <= per_topic <= 2000:
        raise ValueError('per-topic must be between 1 and 2000')
    quotas = {topic: per_topic for topic in TOPICS}
    for topic, count in (topic_quotas or {}).items():
        if topic not in quotas or not 1 <= count <= 2000:
            raise ValueError('invalid topic quota')
        quotas[topic] = count
    receipt_path, manifest = root / 'receipt.json', root / 'TRAIN.jsonl' 
    if file_sha(receipt_path) != RECEIPT_SHA or file_sha(manifest) != TRAIN_SHA:
        raise ValueError('P2 receipt or TRAIN manifest hash mismatch')
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt.get('admission_verdict') != 'PASS' or receipt.get('status') != 'UNCLEAN' or
            receipt['output_files']['TRAIN.jsonl']['sha256'] != TRAIN_SHA):
        raise ValueError('P2 receipt does not bind admitted TRAIN')
    counts = {topic: 0 for topic in TOPICS}
    rows, families, skipped = [], set(exclude_families), []
    with manifest.open('rb') as inputs, (root / 'TRAIN.utf8.bin').open('rb') as store:
        for line in inputs:
            row = json.loads(line)
            topic = row.get('topic_class')
            if topic not in counts or counts[topic] >= quotas[topic] or row.get('source_family') in families:
                continue
            try:
                passage = extract(row, store)
            except (ValueError, UnicodeError):
                continue
            reason = unsuitable_reason(passage['excerpt'])
            if reason:
                skipped.append({'doc_id': passage['doc_id'], 'reason': 'child_safety_keyword:' + reason})
                continue
            rows.append(passage)
            families.add(row['source_family'])
            counts[topic] += 1
            if all(counts[t] == quotas[t] for t in TOPICS):
                break
    if any(counts[t] != quotas[t] for t in TOPICS):
        raise ValueError(f'insufficient P2 TRAIN families by topic: {counts}')
    return {'schema': 't64-p2-qa-passages-v1', 'status': 'UNREVIEWED_NOT_FOR_TRAINING',
            'receipt_sha256': RECEIPT_SHA, 'train_manifest_sha256': TRAIN_SHA,
            'counts': counts, 'child_safety_skips': skipped,
            'ultra_note': 'P2 topic labels are automated; an explicit_ultra_persona label does not establish actual Ultra facts or rights. Ultra is a voice applied to independently verified source facts.',
            'passages': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--per-topic', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--exclude-plan', type=Path, action='append', default=[])
    parser.add_argument('--topic-quota', action='append', default=[], metavar='TOPIC=COUNT')
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(PRIVATE) or out == PRIVATE:
        raise ValueError('output must be under Tensor64-Private')
    excluded = set()
    for path in args.exclude_plan:
        plan = json.loads(path.read_bytes())
        excluded.update(unit['source']['p2']['source_family'] for unit in plan['units'])
    quotas = {}
    for item in args.topic_quota:
        topic, count = item.split('=', 1)
        if topic in quotas:
            raise ValueError('duplicate topic quota')
        quotas[topic] = int(count)
    result = select(args.root, args.per_topic, excluded, quotas)
    result['excluded_source_families'] = sorted(excluded)
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, separators=(',', ':'))
        f.write('\n')
    print(json.dumps({'status': result['status'], 'counts': result['counts']}))


if __name__ == '__main__':
    main()
