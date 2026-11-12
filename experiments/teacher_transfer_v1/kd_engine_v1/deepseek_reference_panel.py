#!/usr/bin/env python3
"""Regenerate the 391-prompt b-tox panel answers with DeepSeek (neutral, non-candidate author).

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


def call(base, prompt, effort, seed, max_tokens, timeout):
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': prompt}], 'reasoning_effort': effort,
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
    p.add_argument('--base', default='http://127.0.0.1:19356/v1')
    p.add_argument('--effort', type=int, default=100)
    p.add_argument('--seed', type=int, default=1996)
    p.add_argument('--max-tokens', type=int, default=16000)
    p.add_argument('--timeout', type=int, default=3600)
    p.add_argument('--workers', type=int, default=2, choices=[1, 2])
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    data = Path(a.panel).read_bytes()
    if hashlib.sha256(data).hexdigest() != PANEL_SHA:
        raise ValueError('panel SHA mismatch')
    rows = [json.loads(l) for l in data.decode('utf8').splitlines() if l.strip()][:a.limit]
    out = Path(a.out)
    done = {json.loads(l)['prompt'] for l in out.read_text(encoding='utf8').splitlines() if l.strip()} if out.exists() else set()
    todo = [(i, r) for i, r in enumerate(rows) if r['prompt'] not in done]
    f = open(out, 'a', encoding='utf8')

    def work(item):
        i, r = item
        t0 = time.time()
        ans, fin, usage = call(a.base, r['prompt'], a.effort, a.seed, a.max_tokens, a.timeout)
        return {'index': i, 'author': MODEL, 'effort': a.effort, 'seed': a.seed, 'prompt': r['prompt'], 'answer': ans,
                'finish_reason': fin, 'usage': usage, 'seconds': round(time.time() - t0, 1), 'orig_answer': r['answer']}

    with ThreadPoolExecutor(a.workers) as ex:
        for row in ex.map(work, todo):
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            print(row['index'], row['finish_reason'], row['seconds'], flush=True)


if __name__ == '__main__':
    main()
