#!/usr/bin/env python3
"""Regenerate the 391-prompt b-tox panel answers with DeepSeek (neutral, non-candidate author).

Grounded: each row's source document(s) and, for the ultra bundle, the persona contract come from the row's review file
(kept.jsonl review_path -> drafts.packet), matching what the original reference author saw. The answer is capped at
2x the original reference word count by instruction; thinking is not capped.
Writes one row per panel prompt: author, effort, prompt, seed, answer (thinking stripped), plus the original
reference answer for comparison. Resumable (skips prompts already in --out); concurrency 1-2 (shared 2-slot server).
Output rows are a valid --answer-panel input (prompt/answer keys) for nemotron_single_reference.py.
"""
import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

PANEL_SHA = '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1'
MODEL = 'wrx80/deepseek-v4.1-flash-maya-s-4090'
THINK = re.compile(r'<think>.*?</think>', re.S)


def grounding(kept_row, orig_answer):
    packet = json.load(open(kept_row['review_path'], encoding='utf8'))['drafts']['packet']
    docs = '\n\n'.join('Source document (%s):\n%s' % (s['source_id'], s['text']) for s in packet['sources'])
    words = len(orig_answer.split())
    rules = ('Answer the visitor\'s question using only facts supported by the source document(s) below; do not add facts. '
             'Answer first, plain text, no Markdown or emoji. If the sources do not support an answer, say so briefly and point to what you can help with. '
             'Use at most %d words.' % max(12, 2 * words))
    persona = ('\n\nCharacter contract:\n' + packet['persona']) if kept_row['bundle'] == 'ultra' else ''
    return rules + persona + '\n\n' + docs, words


def call(base, system, prompt, effort, seed, max_tokens, timeout):
    body = {'model': MODEL, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}], 'reasoning_effort': effort,
            'seed': seed, 'max_tokens': max_tokens, 'temperature': 0}
    req = Request(base + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    c = d['choices'][0]
    return THINK.sub('', c['message']['content'] or '').strip(), c.get('finish_reason'), d.get('usage')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--kept', required=True, help='kept.jsonl (bundle, review_path per prompt)')
    p.add_argument('--base', default='http://127.0.0.1:19356/v1')
    p.add_argument('--effort', type=int, default=100)
    p.add_argument('--seed', type=int, default=1996)
    p.add_argument('--max-tokens', type=int, default=32000)
    p.add_argument('--timeout', type=int, default=3600)
    p.add_argument('--workers', type=int, default=2, choices=[1, 2])
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    data = Path(a.panel).read_bytes()
    if hashlib.sha256(data).hexdigest() != PANEL_SHA:
        raise ValueError('panel SHA mismatch')
    rows = [json.loads(l) for l in data.decode('utf8').splitlines() if l.strip()][:a.limit]
    kept = {(r['messages'][0]['content'], r['messages'][-1]['content'].strip()): r for r in map(json.loads, Path(a.kept).read_text(encoding='utf8').splitlines()) if len(r['messages']) == 2}
    out = Path(a.out)
    done = {json.loads(l)['prompt'] for l in out.read_text(encoding='utf8').splitlines() if l.strip()} if out.exists() else set()
    todo = [(i, r) for i, r in enumerate(rows) if r['prompt'] not in done]
    f = open(out, 'a', encoding='utf8')

    def work(item):
        i, r = item
        t0 = time.time()
        k = kept[(r['prompt'], r['answer'].strip())]
        system, words = grounding(k, r['answer'])
        ans, fin, usage = call(a.base, system, r['prompt'], a.effort, a.seed, a.max_tokens, a.timeout)
        return {'bundle': k['bundle'], 'unit': k['unit'], 'orig_words': words, 'answer_words': len(ans.split()), 'grounded': True, 'index': i, 'author': MODEL, 'effort': a.effort, 'seed': a.seed, 'prompt': r['prompt'], 'answer': ans,
                'finish_reason': fin, 'usage': usage, 'seconds': round(time.time() - t0, 1), 'orig_answer': r['answer']}

    with ThreadPoolExecutor(a.workers) as ex:
        for row in ex.map(work, todo):
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            print(row['index'], row['finish_reason'], row['seconds'], flush=True)


if __name__ == '__main__':
    main()
