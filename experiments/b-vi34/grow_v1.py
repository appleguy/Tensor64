#!/usr/bin/env python3
"""qa-grow: pick fresh P2 TRAIN docs and author grounded Q&A for the b-vi34 SFT set.

Phases: select (docs.jsonl), author (candidates.raw.jsonl, resumable), filter (candidates.jsonl).
Neutral author = DeepSeek pool (Maya-S) via the local llama-swap endpoint, reasoning_effort 100.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

CORPUS = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')
BLOB = CORPUS / 'TRAIN.utf8.bin'
WORK = Path('/Volumes/NVM/Tensor64-Private/working/b-vi34')
ADMITTED = WORK / 'e3-screen-v2/admitted.source-0.jsonl'
OUT = WORK / 'grow-v1'

MODEL = 'wrx80/deepseek-v4.1-flash-maya-s-4090'
BASE = 'http://127.0.0.1:19356/v1'
SEED = 1996
THINK = re.compile(r'<think>.*?</think>', re.S)
FENCE = re.compile(r'^```(?:json)?\s*|\s*```$', re.S | re.M)

SYSTEM = (
    "You write grounded study Q&A pairs from one source document. "
    "Use only facts stated in the document; never add outside facts. "
    "Each question must be self-contained and factual, never answerable by a bare yes or no, "
    "and never ask about a title, author, publisher, date, or other metadata. "
    "Answers are neutral voice, plain prose, no Markdown or emoji, 25-90 words, "
    "and no longer than twice a concise natural answer. "
    "Never refer to the source, text, passage, document, article, excerpt, or author. "
    "Return only a JSON array of exactly 3 objects with string keys 'question' and 'answer'."
)
USER = "{doc}\n\nWrite 3 grounded Q&A pairs from the document above."


def sha(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def doc_text(meta):
    off, ln = meta['original_utf8']['offset'], meta['original_utf8']['length']
    with open(BLOB, 'rb') as f:
        f.seek(off)
        return f.read(ln).decode('utf8')


def read_ids(path, field):
    ids = set()
    with open(path, encoding='utf8') as f:
        for line in f:
            if line.strip():
                ids.add(json.loads(line)[field])
    return ids


def select(limit):
    OUT.mkdir(parents=True, exist_ok=True)
    used_docs, used_fams = set(), set()
    with open(ADMITTED, encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            used_docs.update(r['p2_doc_ids'])
            used_fams.add(r['source_family'])
    dev = read_ids(CORPUS / 'DEV.jsonl', 'doc_id')
    ev = read_ids(CORPUS / 'EVAL.jsonl', 'doc_id')
    skip = used_docs | dev | ev

    per_family = {}
    with open(CORPUS / 'TRAIN.jsonl', encoding='utf8') as f:
        for line in f:
            m = json.loads(line)
            if m['doc_id'] in skip or m['source_family'] in used_fams:
                continue
            if m['topic_class'] != 'science_nature_stable_knowledge':
                continue
            if not m.get('english_only') or (m.get('language_score') or 0) < 0.9:
                continue
            if m['source_family'] in per_family:
                continue
            text = doc_text(m)
            words = len(text.split())
            if not (150 <= words <= 700):
                continue
            per_family[m['source_family']] = {
                'doc_id': m['doc_id'], 'source_family': m['source_family'],
                'words': words, 'topic_class': m['topic_class'], 'source': m['source'],
                'sha256': m['sha256'], 'offset': m['original_utf8']['offset'],
                'length': m['original_utf8']['length'],
            }
    fams = sorted(per_family)
    random.Random(SEED).shuffle(fams)
    picked = [per_family[f] for f in fams[:limit]]
    with open(OUT / 'docs.jsonl', 'w', encoding='utf8') as f:
        for d in picked:
            f.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + '\n')
    print('families_seen', len(fams), 'picked', len(picked), flush=True)
    return picked


HOLD_PATHS = (
    Path('/Volumes/NVM/AI_Agent_Runtime/tmp/dz3-qa-grow/HOLD'),
    Path('/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/lanes/dz3-qa-grow/HOLD-OWNER-PREEMPT'),
)


def is_held():
    return any(h.exists() for h in HOLD_PATHS)


def wait_if_held():
    while is_held():
        time.sleep(2)


def call(prompt, seed=SEED, effort=100, timeout=1800):
    wait_if_held()
    body = {'model': MODEL,
            'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': USER.format(doc=prompt)}],
            'reasoning_effort': effort, 'seed': seed, 'max_tokens': 32000, 'temperature': 0}
    req = Request(BASE + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        done_evt = __import__('threading').Event()
        def _watch():
            while not done_evt.wait(1.0):
                if is_held():
                    try:
                        r.close()
                    except Exception:
                        pass
                    break
        __import__('threading').Thread(target=_watch, daemon=True).start()
        try:
            d = json.load(r)
        finally:
            done_evt.set()
    return THINK.sub('', d['choices'][0]['message']['content'] or '').strip()


def parse_pairs(raw):
    m = FENCE.sub('', raw).strip()
    try:
        arr = json.loads(m)
    except Exception:
        i, j = m.find('['), m.rfind(']')
        arr = json.loads(m[i:j + 1]) if i >= 0 and j > i else None
    if not isinstance(arr, list):
        raise ValueError('not a list')
    out = []
    for o in arr:
        if isinstance(o, dict) and isinstance(o.get('question'), str) and isinstance(o.get('answer'), str):
            q, a = o['question'].strip(), o['answer'].strip()
            if q and a:
                out.append((q, a))
    if len(out) != 3:
        raise ValueError('want 3 got %d' % len(out))
    return out


def author(docs, workers):
    raw_path = OUT / 'candidates.raw.jsonl'
    done = set()
    if raw_path.exists():
        with open(raw_path, encoding='utf8') as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if len(r['pairs']) == 3 and not r.get('error'):
                        done.add(r['doc_id'])
    todo = [d for d in docs if d['doc_id'] not in done]
    lock = __import__('threading').Lock()

    def work(doc):
        t0 = time.time()
        text = doc['original_utf8']['text'] if 'original_utf8' in doc else None
        if text is None:
            text = doc_text({'original_utf8': {'offset': doc['offset'], 'length': doc['length']}})
        err = None
        pairs = None
        for attempt in range(6):
            wait_if_held()
            try:
                pairs = parse_pairs(call(text, seed=SEED + attempt))
                break
            except Exception as e:
                err = '%s: %s' % (type(e).__name__, str(e)[:160])
                time.sleep(min(90, 12 * (attempt + 1)) + random.random() * 5)
        row = {'doc_id': doc['doc_id'], 'source_family': doc['source_family'],
               'words': doc['words'], 'pairs': [{'question': q, 'answer': a} for q, a in (pairs or [])],
               'seconds': round(time.time() - t0, 1), 'error': err}
        with lock:
            with open(raw_path, 'a', encoding='utf8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                f.flush()
            print(doc['doc_id'], len(row['pairs']), row['seconds'], err or '', flush=True)
        return row

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))


CANT = re.compile(r"(?i)\b(?:can(?:no|')?t|cannot|unable to|not able to|won't)\s+(?:verify|confirm|tell|say|establish|invent)\b|\b(?:doesn't|does not|don't|do not|didn't|did not)\s+(?:say|mention|cover|state|provide|describe|identify|explain|name|specify)\b|\b(?:isn't|is not|aren't|are not|wasn't|not)\s+(?:covered|mentioned|stated|described|included|named|given)\s+(?:in|by|here)\b|\bends before\b")
SRC = re.compile(r"(?i)\b(?:the|this|that)\s+(?:text|source|passage|material|article|excerpt|page|document|reading|snippet|fragment|write-up|guidance|description|author|writer|example)\b|\b(?:the|this) information (?:here|available|I have)\b|\bavailable information\b|\b(?:mentioned|named|described|given|listed|shown|stated|discussed|presented)\s+here\b|\b(?:evidence|information)\s+here\b")
CTX = re.compile(r"(?i)\b(?:the|this|that)\s+(?:text|source|passage|material|article|excerpt|page|document|author|writer|reading|snippet|fragment|study|write-up|guidance|description|information|example)\b|\b(?:described|mentioned|shown|discussed|listed|given|above|available)\s+here\b|\bmentioned above\b|\baccording to\b|\bfrom the information\b")
DOCLEAN = re.compile(r"(?i)\b(?:the|this|that)\s+(?:book|guide|checklist|chart|report|lesson|handout|worksheet|manual|leaflet|brochure|pamphlet|chapter|notes)\b|\bthis\s+(?:final\s+)?(?:exam|quiz|course|unit|module)\b|\b(?:the|this)\s+[\w-]+\s+activity\b")
DOCCITE = re.compile(r"(?i)\b(?:the|this)\s+(?:book|guide|checklist|chart|report|lesson|account|notes|handout|worksheet|manual|leaflet|entry|dictionary)\s+(?:says|said|names|notes|describes|mentions|lists|recommends|explains|distinguishes|gives|states|suggests)\b")
TIC = re.compile(r"(?i)\btidy\b")
N64 = re.compile(r"(?i)\b(?:N64|Nintendo 64)\b")
BARENO = re.compile(r'^\s*No[.,!;:]')
META = re.compile(r"(?i)\b(?:what|which|who)\b[^.?!]{0,40}\b(?:title|author|writer|publisher|publication date|published|copyright|isbn|page count|word count|name of (?:the|this) (?:document|article|text))\b|\b(?:is|are) (?:there|the)\b[^.?!]{0,30}\b(?:title|author|copyright|publication)\b")


def defects(pairs):
    q = '\n'.join(p['question'] for p in pairs)
    a = '\n'.join(p['answer'] for p in pairs)
    reasons = []
    if META.search(q):
        reasons.append('metadata_question')
    if CANT.search(a):
        reasons.append('cant_verify')
    if SRC.search(a) or DOCCITE.search(a):
        reasons.append('source_mention')
    if CTX.search(q) or DOCLEAN.search(q):
        reasons.append('context_question')
    if N64.search(q):
        reasons.append('n64_probe')
    for p in pairs:
        if BARENO.match(p['answer']):
            reasons.append('bare_no')
    if TIC.search(a):
        reasons.append('tic')
    return reasons


def filt(docs):
    raw = [json.loads(l) for l in open(OUT / 'candidates.raw.jsonl', encoding='utf8') if l.strip()]
    by_doc = {}
    for row in raw:
        cur = by_doc.get(row['doc_id'])
        if len(row['pairs']) == 3 and not row.get('error'):
            by_doc[row['doc_id']] = row  # latest success wins
        elif cur is None:
            by_doc[row['doc_id']] = row  # keep an error row only if no success
    kept, drops = [], {}
    seen_q, seen_a = set(), set()
    sec = []
    for d in docs:
        row = by_doc.get(d['doc_id'])
        if row is None:
            continue
        sec.append(row['seconds'])
        base = {
            'source_family': row['source_family'],
            'p2_doc_ids': [row['doc_id']],
            'voice': 'neutral', 'reviewed': False,
        }
        for i, p in enumerate(row['pairs'], 1):
            q, a = p['question'], p['answer']
            reasons = defects([p])
            # exact-normalized duplicate leakage against our own set
            if norm(q) in seen_q or norm(a) in seen_a:
                reasons.append('duplicate')
            if len(q.split()) < 5 or q.rstrip().endswith('?' ) is False:
                reasons.append('bad_question')
            aw = len(a.split())
            if aw < 15 or aw > 140:
                reasons.append('length')
            for r in reasons:
                drops[r] = drops.get(r, 0) + 1
            if reasons:
                continue
            seen_q.add(norm(q))
            seen_a.add(norm(a))
            cid = 'p-%s-%03d' % (row['doc_id'].split('-')[-1][:12], i)
            rec = dict(base)
            rec.update({'candidate_id': cid, 'turns': [['user', q], ['assistant', a]],
                        'candidate_sha256': sha(json.dumps([[q], [a]], ensure_ascii=False)),
                        'role': 'TRAIN'})
            kept.append(rec)
    with open(OUT / 'candidates.jsonl', 'w', encoding='utf8') as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    stats = {
        'docs': len(docs), 'raw_rows': len(raw),
        'doc_errors': sum(1 for d in docs if d['doc_id'] not in by_doc or by_doc[d['doc_id']].get('error')),
        'docs_authored': sum(1 for r in by_doc.values() if len(r['pairs']) == 3 and not r.get('error')),
        'pairs_raw': sum(len(r['pairs']) for r in raw), 'candidates': len(kept),
        'dropped': sum(drops.values()), 'drop_reasons': dict(sorted(drops.items())),
        'docs_with_kept': len({r['p2_doc_ids'][0] for r in kept}),
        'yield_per_doc': round(len(kept) / max(1, len(docs)), 3),
        'seconds_per_doc': round(sum(sec) / max(1, len(sec)), 1),
    }
    lines = ['# b-vi34 grow-v1',
             'docs: %d' % stats['docs'], 'pairs authored: %d' % stats['pairs_raw'],
             'candidates kept: %d' % stats['candidates'],
             'yield per doc: %s' % stats['yield_per_doc'],
             'seconds per doc: %s' % stats['seconds_per_doc'],
             'dropped rows: %d' % stats['dropped'],
             'drop reasons: ' + json.dumps(stats['drop_reasons'], sort_keys=True),
             'candidate ids: p-<doc-hash>-<1..3>; seed 1996; model %s; effort 100; temperature 0' % MODEL,
             'reviewed: false (critic review and leakage screen follow, by t64-tok-sonnet)']
    (OUT / 'NOTE.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    print(json.dumps(stats, sort_keys=True), flush=True)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['select', 'author', 'filter', 'all'])
    p.add_argument('--docs', type=int, default=400)
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    if a.phase in ('select', 'all'):
        select(a.docs)
    if a.phase in ('author', 'all'):
        docs = [json.loads(l) for l in open(OUT / 'docs.jsonl', encoding='utf8') if l.strip()]
        author(docs, a.workers)
    if a.phase in ('filter', 'all'):
        docs = [json.loads(l) for l in open(OUT / 'docs.jsonl', encoding='utf8') if l.strip()]
        filt(docs)


if __name__ == '__main__':
    main()
