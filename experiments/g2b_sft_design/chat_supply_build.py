"""CPU chat-supply pipeline: inventory preexisting chat sources, apply the short-answer
style filter, screen against every eval set, and write an admitted TRAIN jsonl.

Run with a python that has `tokenizers`. Counts are unique assistant tokens (+1 EOS/EOT
per assistant turn) with the pinned p1 16K tokenizer. Lexical screens only: not semantic
review and not source-rights admission.
"""
from __future__ import annotations
import argparse, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
from tokenizers import Tokenizer

TOK = '/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_tokenizer/p1_v1/tokenizer.json'
IE = Path('/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015')
SEEDS = Path('/Volumes/NVM/AI_Agent_Runtime/tmp/t64-seeds')
T18 = Path('/Volumes/NVM/Tensor64-Private/working/t-train18-20261114')
W = Path('/Volumes/NVM/AI_Coding_Projects/.lane-worktrees/Tensor64/t64-chat-supply')
SOURCES = [
    ('qa_factory_filter_v3_admitted', SEEDS / 'admitted.jsonl'),
    ('s4_screened_v1', IE / 's4_screened_v1/train_clean_sft.jsonl'),
    ('s3_screened_v3', IE / 's3_screened_v3/train_clean_sft.jsonl'),
    ('screened_existing_v3', IE / 'screened_existing_v3/train_clean_sft.jsonl'),
    ('ifc12_screened_v3', IE / 'ifc12_screened_v3/train_clean_sft.jsonl'),
    ('ifc1_screened_v3', IE / 'ifc1_screened_v3/train_clean_sft.jsonl'),
    ('s2if2_screened_v3', IE / 's2if2_screened_v3/train_clean_sft.jsonl'),
    ('s2if_screened_v3', IE / 's2if_screened_v3/train_clean_sft.jsonl'),
    ('clean_v4_strict', IE / 'clean_v4_strict/train_clean_sft.jsonl'),
    ('s4_replay3k', SEEDS / 's4_replay3k.jsonl'),
]
EVAL_FILES = (sorted((W / 'experiments/g2b_evaluation_v1').glob('*.jsonl'))
              + sorted((W / 'persona/ultra/eval').glob('*.jsonl'))
              + [W / 'experiments/g2b_sft_design/loop_eval_questions.jsonl',
                 W / 'experiments/miniature/prompts/blind-teacher-gate-v1-30-prompts.jsonl',
                 SEEDS / 'loop_eval_questions95.jsonl', SEEDS / 'fixed95_references.jsonl', SEEDS / 'panel391.jsonl']
              + sorted(T18.glob('screen128-run1/*.jsonl')) + sorted(T18.glob('sealed-holdout-v1/**/*.jsonl'))
              + sorted(T18.glob('matched20-run1/*.jsonl')))
BAD = re.compile(r"\bas an ai\b|\blanguage model\b|\bartificial intelligence\b|\bi'?m sorry\b|\bi apologi[sz]e\b|\bi cannot\b|\bi can'?t (?:help|assist|provide|do|access|browse)|\bi don'?t have (?:access|personal|the ability|real-time)|\bi'?m (?:just )?an? (?:ai|assistant|bot)\b|\bconsult (?:a|an|with)\b|\bseek (?:professional|medical|legal)|\bopenai\b|\bchatgpt\b|\bi'?m not able\b|\bunable to (?:provide|assist|help)\b|\bi do not have\b|\bmy training\b|\bknowledge cutoff\b|\bassist you\b|\bhow can i help\b|\bsafety\b|\bhere(?:'s| is| are) (?:a|an|some|the)\b|\bcertainly!|\bsure!|\bof course!", re.I)
FRAME = re.compile(r"\b(?:20(?:0[3-9]|[1-9]\d)|2[1-9]\d\d)\b|\b(?:iphone|ipad|android|smartphone|facebook|twitter|youtube|netflix|instagram|tiktok|snapchat|whatsapp|covid|coronavirus|pandemic|bitcoin|cryptocurrency|uber|airbnb|spotify|alexa|siri|obama|trump|biden|brexit|fortnite|minecraft|playstation [345]|xbox (?:360|one|series)|nintendo switch|wii u?|ps[345]|tesla|steam)\b", re.I)
NOISE = re.compile(r"[\n\r\t]|https?://|www\.|[*#`|<>{}\[\]\\_]|:\)|\d{4,}-\d")
SENT = re.compile(r'[.!?]+(?:["\')\]]*)\s+(?=[A-Z0-9"\'(])')
WORD = re.compile(r"[a-z0-9]+")


def norm(t):
    return WORD.findall(t.casefold())


def grams(w, n):
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def strings(o, out):
    if isinstance(o, str):
        out.append(o)
    elif isinstance(o, dict):
        for v in o.values():
            strings(v, out)
    elif isinstance(o, list):
        for v in o:
            strings(v, out)


class Leak:
    def __init__(self, files):
        self.items, self.files = {}, {}
        for f in files:
            if not f.exists():
                continue
            n0 = len(self.items)
            txt = f.read_text(encoding='utf8')
            objs = [json.loads(l) for l in txt.splitlines() if l.strip()] if f.suffix == '.jsonl' else [json.loads(txt)]
            ss = []
            for o in objs:
                strings(o, ss)
            for s in ss:
                w = norm(s)
                if len(w) >= 4:
                    self.items[tuple(w)] = f.name
            self.files[str(f)] = {'sha256': hashlib.sha256(txt.encode()).hexdigest(), 'strings': len(self.items) - n0}
        self.g13, self.short, self.g5 = set(), defaultdict(set), defaultdict(set)
        self.item5 = []
        for w in self.items:
            if len(w) >= 13:
                self.g13 |= grams(w, 13)
            else:
                self.short[len(w)].add(w)
            g = grams(list(w), 5)
            self.item5.append(g)
            for x in g:
                self.g5[x].add(len(self.item5) - 1)

    def hit(self, text):
        w = norm(text)
        if len(w) >= 13 and self.g13 & grams(w, 13):
            return '13gram'
        for n, s in self.short.items():
            if len(w) >= n and s & grams(w, n):
                return 'short_item_contained'
        g = grams(w, 5)
        if g:
            c = Counter(j for x in g for j in self.g5.get(x, ()))
            for j, k in c.items():
                if k / (len(g) + len(self.item5[j]) - k) >= .8:
                    return 'jaccard5'
        return None


def turns_of(r):
    if 'turns' in r:
        return [(a, b) for a, b in r['turns']]
    return [(m['role'], m['content']) for m in r['messages']]


def style_ok(a, u, maxw, maxsent):
    if NOISE.search(a) or BAD.search(a) or FRAME.search(a) or FRAME.search(u):
        return False
    w = a.split()
    if not (3 <= len(w) <= maxw) or len(u) > 300 or a[0].islower() or a.rstrip()[-1] not in '.!?"\'':
        return False
    if len(w) >= 5 and sum(x[0].isupper() for x in w) / len(w) > .5:  # Title Case artefact
        return False
    return 1 <= len(SENT.split(a.strip())) <= maxsent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--max-words', type=int, default=60)
    ap.add_argument('--max-sent', type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(TOK)
    tok.encode_special_tokens = True
    leak = Leak(EVAL_FILES)
    print('eval strings', len(leak.items), '13grams', len(leak.g13), flush=True)
    seen, inv, admitted = set(), {}, []
    tokcache = {}

    def ntok(t):
        return len(tok.encode(t, add_special_tokens=False).ids) + 1

    for name, path in SOURCES:
        st = Counter()
        full_seen = set()
        pend = []  # (key, text) batches for full tokenization
        for line in open(path, encoding='utf8'):
            r = json.loads(line)
            st['records'] += 1
            ts = turns_of(r)
            ok_all, ats = True, []
            for i, (role, text) in enumerate(ts):
                if role != 'assistant':
                    continue
                st['assistant_turns'] += 1
                k = hashlib.md5(' '.join(norm(text)).encode()).hexdigest()
                if k not in full_seen:
                    full_seen.add(k)
                    st['unique_assistant_turns'] += 1
                    pend.append(text)
                    if len(pend) >= 20000:
                        st['unique_tokens'] += sum(len(e.ids) + 1 for e in tok.encode_batch(pend, add_special_tokens=False))
                        pend = []
                u = ts[i - 1][1] if i else ''
                if not style_ok(text, u, a.max_words, a.max_sent):
                    ok_all = False
            if not ts or ts[-1][0] != 'assistant' or any(ts[i][0] != ('user' if i % 2 == 0 else 'assistant') for i in range(len(ts))):
                st['bad_shape'] += 1
                continue
            if not ok_all:
                continue
            st['short_clean_records'] += 1
            if r.get('accepted_for_training') is False:
                continue
            reason = next((x for x in (leak.hit(t) for _, t in ts) if x), None)
            if reason:
                st['leak_' + reason] += 1
                continue
            keys = [hashlib.md5(' '.join(norm(t)).encode()).hexdigest() for ro, t in ts if ro == 'assistant']
            qk = hashlib.md5(' '.join(norm(ts[0][1])).encode()).hexdigest()
            if any(k in seen for k in keys) or ('q' + qk) in seen:
                st['dup_across_sources_or_prompt'] += 1
                continue
            seen.update(keys)
            seen.add('q' + qk)
            rid = r.get('record_id') or r.get('id')
            admitted.append({'record_id': f'{name}:{rid}', 'source': name, 'voice': r.get('voice') or r.get('filter_voice'),
                             'turns': [list(x) for x in ts]})
            st['admitted_records'] += 1
        if pend:
            st['unique_tokens'] += sum(len(e.ids) + 1 for e in tok.encode_batch(pend, add_special_tokens=False))
        inv[name] = dict(st, path=str(path))
        print(name, dict(st), flush=True)
    # count admitted unique labels
    tot, nlab = 0, 0
    with open(a.out / 'admitted.jsonl', 'w', encoding='utf8') as f:
        for row in admitted:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    texts = [t for row in admitted for ro, t in row['turns'] if ro == 'assistant']
    for i in range(0, len(texts), 20000):
        tot += sum(len(e.ids) + 1 for e in tok.encode_batch(texts[i:i + 20000], add_special_tokens=False))
    nlab = len(texts)
    per_src = Counter(row['source'] for row in admitted)
    summary = {'tokenizer': TOK, 'max_words': a.max_words, 'max_sent': a.max_sent, 'admitted_records': len(admitted),
               'admitted_assistant_turns': nlab, 'admitted_unique_labels_tokens_incl_eos': tot, 'by_source_records': per_src,
               'eval_files': leak.files, 'inventory': inv}
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
    print('ADMITTED records', len(admitted), 'labels', tot)


if __name__ == '__main__':
    main()
