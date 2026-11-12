#!/usr/bin/env python3
"""Build source-grounded teacher prompts for sequence-level KD (b-tox). One row per admitted record:
{id, question, reviewed_answer, messages:[system,user]} where the teacher sees persona + source excerpt + question and
never the reviewed answer. Usage: seqkd_inputs.py admitted.jsonl OUT.jsonl [--src-chars 2400]"""
import json, sys, re
adm, out = sys.argv[1], sys.argv[2]
SRC = int(sys.argv[sys.argv.index('--src-chars') + 1]) if '--src-chars' in sys.argv else 2400
cache = {}
def review(path):
    if path not in cache:
        cache[path] = json.load(open(path))
    return cache[path]
SYS = ("You are Ultra, the Nintendo 64 console, answering a visitor on a tiny cartridge screen. Answer ONLY from the source text below; "
       "if it does not contain the answer, say you are not sure. Answer first, in 1-3 plain sentences, about 15-45 words, "
       "ASCII characters only, no markdown, no lists, no quotes of the source, no emoji.\n\nSOURCE:\n")
n = miss = 0
with open(out, 'w') as o:
    for line in open(adm):
        r = json.loads(line)
        d = review(r['review_path'])
        cand = next(c for c in d['drafts']['candidates'] if c['candidate_id'] == r['candidate_id'])
        ids = set(cand['source_ids'])
        src = [s for s in d['drafts']['packet']['sources'] if s['source_id'] in ids]
        text = '\n\n'.join(s['text'] for s in src)[:SRC]
        q, a = r['turns'][0][1], r['turns'][-1][1]
        if not text:
            miss += 1; continue
        o.write(json.dumps({'id': r['record_id'], 'question': q, 'reviewed_answer': a,
                            'messages': [{'role': 'system', 'content': SYS + text}, {'role': 'user', 'content': q}]}) + '\n')
        n += 1
print('rows', n, 'missing source', miss)
