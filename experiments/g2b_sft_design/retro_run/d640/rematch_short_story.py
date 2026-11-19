"""Build a short-opening story arm and deterministic frozen-control subsample.

The incumbent records supply original pair IDs, which the frozen control rows
omit. They are necessary to prevent leakage from its retention holdout.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import INSTRUCTION
from experiments.g2b_sft_design.retro_run.d640.story_opening import split_opening
from experiments.g2b_sft_design.sft_open import load_documents, pack_documents, split
from experiments.g2b_sft_design.templates import chat, load_tokenizer

SEED = 'D640-mixed-story-v2-20261119'


def rows(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def rank(record_id):
    return hashlib.sha256((SEED + ':' + record_id).encode()).digest()


def story_records(frozen, tok):
    out, seen = [], set()
    for row in frozen:
        rid = 'story:' + str(row.get('source_record_id') or row['id'])
        if rid in seen:
            raise ValueError('duplicate story id: ' + rid)
        seen.add(rid)
        opening, answer = split_opening(tok, row['text'])
        out.append({**row, 'record_id': rid, 'pair_id': rid,
                    'turns': [['user', INSTRUCTION + opening], ['assistant', answer]]})
    return out


def control_records(frozen, original):
    by_id = {r['record_id']: r for r in original}
    out, seen = [], set()
    for row in frozen:
        rid = row['source_record_id']
        if rid in seen or rid not in by_id:
            raise ValueError('duplicate or missing original control: ' + rid)
        seen.add(rid)
        orig = by_id[rid]
        if row['turns'] != orig['turns'] or orig.get('accepted_for_training') is False:
            raise ValueError('frozen control differs from accepted original: ' + rid)
        group = orig.get('pair_id') or rid
        if int(hashlib.sha256(group.encode()).hexdigest(), 16) % 1000 < 50:
            continue
        out.append({**row, 'record_id': rid, 'pair_id': group,
                    'completion_finished': orig.get('completion_finished', True)})
    return out


def docs(records, tok):
    result = []
    for row in records:
        x, y = chat(tok, row['turns'])
        if row.get('completion_finished') is False:
            y[-1] = -100
        result.append(dict(id=row['record_id'], group=row.get('pair_id') or row['record_id'],
                           x=x, y=y, labels=sum(t != -100 for t in y), tokens=len(x)))
    return result


def measure(records, tok, batch):
    train, val = split(docs(records, tok), 0.05)
    windows, _ = pack_documents(train, {}, 512, 2, 'train')
    buckets = Counter(d['labels'] // 64 * 64 for d in train)
    return {'records': len(records), 'train_records': len(train), 'val_records': len(val),
            'train_windows': len(windows), 'train_labels': sum(w['labels'] for w in windows),
            'updates': len(windows) // batch, 'buckets': dict(sorted(buckets.items()))}


def select(stories, controls, tok):
    story_train, _ = split(docs(stories, tok), .05)
    target = Counter(d['labels'] // 64 * 64 for d in story_train)
    control_docs = docs(controls, tok)
    by_bucket = defaultdict(list)
    for row, doc in zip(controls, control_docs):
        by_bucket[doc['labels'] // 64 * 64].append((row, doc))
    for values in by_bucket.values():
        values.sort(key=lambda pair: rank(pair[0]['record_id']))
    selected, spare = [], []
    for bucket, values in sorted(by_bucket.items()):
        n = min(target[bucket], len(values))
        selected.extend(values[:n])
        spare.extend(values[n:])
    # Refill deficits in nearby length buckets, hash order breaks equal distance.
    for bucket in sorted(target):
        deficit = target[bucket] - min(target[bucket], len(by_bucket[bucket]))
        for _ in range(deficit):
            if not spare:
                break
            best = min(range(len(spare)), key=lambda i: (
                abs(spare[i][1]['labels'] // 64 * 64 - bucket), rank(spare[i][0]['record_id'])))
            selected.append(spare.pop(best))
    # Scarcity of short controls can push the replacement total above the
    # story labels. Trim surplus buckets, discarding the highest hash first.
    # Every retained bucket remains a hash-ordered prefix of its candidates.
    want_labels = sum(d['labels'] for d in story_train)
    label_total = sum(doc['labels'] for _, doc in selected)
    while label_total > want_labels:
        counts = Counter(doc['labels'] // 64 * 64 for _, doc in selected)
        removable = [b for b in counts if counts[b] > target[b]] or list(counts)
        bucket = max(removable, key=lambda b: (counts[b] - target[b], b))
        index = max((i for i, (_, d) in enumerate(selected) if d['labels'] // 64 * 64 == bucket),
                    key=lambda i: rank(selected[i][0]['record_id']))
        n = selected[index][1]['labels']
        if abs(label_total - n - want_labels) > abs(label_total - want_labels):
            break
        selected.pop(index)
        label_total -= n
    # Deterministic hash order fixes the actual stream and thus packed windows.
    return [r for r, _ in sorted(selected, key=lambda pair: rank(pair[0]['record_id']))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--story', type=Path, required=True)
    ap.add_argument('--control', type=Path, required=True)
    ap.add_argument('--incumbent', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batch', type=int, default=4)
    a = ap.parse_args()
    tok = load_tokenizer(a.tokenizer)
    stories = story_records(rows(a.story), tok)
    controls = control_records(rows(a.control), rows(a.incumbent))
    selected = select(stories, controls, tok)
    story = measure(stories, tok, a.batch)
    control = measure(selected, tok, a.batch)
    label_delta = abs(story['train_labels'] - control['train_labels']) / story['train_labels']
    update_delta = abs(story['updates'] - control['updates']) / story['updates']
    buckets = sorted(set(story['buckets']) | set(control['buckets']))
    report = dict(story=story, control=control, label_delta=label_delta, update_delta=update_delta,
                  bucket_delta={b: control['buckets'].get(b, 0) - story['buckets'].get(b, 0) for b in buckets},
                  seed=SEED, batch=a.batch)
    print(json.dumps(report, sort_keys=True), flush=True)
    if label_delta > .01:
        raise ValueError('post-pack label mismatch above 1%')
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in [('story-arm-v2-short.jsonl', stories), ('control-arm-v2r.jsonl', selected)]:
        with (a.out / name).open('x', encoding='utf8') as stream:
            for row in data:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n')
    with (a.out / 'rematch-report.json').open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write('\n')


if __name__ == '__main__':
    main()
