#!/usr/bin/env python3
"""Continuous Nemotron teacher work on one GPU: teacher-written chat answers (thinking off) plus the KD target cache (top-k logprobs
per generated token) in one pass. Resumable; serves the prompt list with N parallel slots.

  nemotron_gen_cache.py --model GGUF --runtime llama-server --prompts prompts.jsonl --block block.jsonl --out DIR
    [--topk 32] [--parallel 4] [--n-predict 384] [--temp 0.7] [--limit N]

prompts.jsonl rows: {"id", "prompt"}; block.jsonl rows: {"question"|"prompt"|"answer"|"neutral_reference": text} for fixed95, panel391, heldout200.
A prompt is dropped when its normalised text equals a blocked question, shares >=50% of its 5-word shingles with one, or the teacher
answer contains a blocked reference answer verbatim (>=8 words); drops are written to dropped.jsonl with the reason.
Output: items.jsonl {id, prompt, answer, n, finish, ids, lp, top: [[ids],[logprobs]], tail} per answer; progress.json (rate).
Logprobs are the teacher's own distribution (pre-sampler, post_sampling_probs=false); `tail` is 1 - sum(top-k probs) per position.
"""
import argparse, json, math, os, re, secrets, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

PORT = 19691


def norm(s):
    return re.sub(r'[^a-z0-9 ]+', ' ', s.lower()).split()


def shingles(w, n=5):
    return {' '.join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))} or {' '.join(w)}


def api(key, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    req = Request(f'http://127.0.0.1:{PORT}{path}', data=data, headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start(a, key):
    kf = a.out / 'key.txt'; kf.write_text(key + '\n'); os.chmod(kf, 0o600)
    ctx = a.parallel * (a.n_predict + 768)
    cmd = [a.runtime, '--model', str(a.model), '--host', '127.0.0.1', '--port', str(PORT), '--api-key-file', str(kf), '--no-webui',
           '--n-gpu-layers', '99', '--ctx-size', str(ctx), '--parallel', str(a.parallel), '--batch-size', '512', '--ubatch-size', '256', '--jinja'] + a.extra
    p = subprocess.Popen(cmd, stdout=(a.out / 'server.out').open('ab'), stderr=(a.out / 'server.err').open('ab'), stdin=subprocess.DEVNULL)
    t = time.monotonic()
    while True:
        if p.poll() is not None:
            raise RuntimeError('server exited %s' % p.returncode)
        if time.monotonic() - t > 900:
            raise TimeoutError('startup')
        try:
            if api(key, '/health', timeout=3).get('status') == 'ok':
                return p
        except (URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--runtime', default='llama-server')
    ap.add_argument('--prompts', required=True, type=Path); ap.add_argument('--block', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path); ap.add_argument('--topk', type=int, default=32)
    ap.add_argument('--parallel', type=int, default=4); ap.add_argument('--n-predict', type=int, default=384)
    ap.add_argument('--temp', type=float, default=0.7); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--extra', nargs='*', default=[])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bq, bans = [], []
    for l in a.block.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        for k in ('question', 'prompt'):
            if r.get(k):
                bq.append(norm(r[k]))
        for k in ('answer', 'neutral_reference'):
            if r.get(k) and len(norm(r[k])) >= 8:
                bans.append(' '.join(norm(r[k])))
    bsh = [shingles(w) for w in bq]
    bset = {' '.join(w) for w in bq}
    done = set()
    if (a.out / 'items.jsonl').exists():
        done = {json.loads(l)['id'] for l in (a.out / 'items.jsonl').read_text().splitlines() if l.strip()}
    if (a.out / 'dropped.jsonl').exists():
        done |= {json.loads(l)['id'] for l in (a.out / 'dropped.jsonl').read_text().splitlines() if l.strip()}
    drop = (a.out / 'dropped.jsonl').open('a')
    todo = []
    for l in a.prompts.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r['id'] in done:
            continue
        w = norm(r['prompt']); s = shingles(w)
        why = None
        if ' '.join(w) in bset:
            why = 'exact'
        elif any(len(s & b) >= 0.5 * len(s) for b in bsh):
            why = 'shingle'
        if why:
            drop.write(json.dumps({'id': r['id'], 'why': why}) + '\n'); drop.flush()
            continue
        todo.append(r)
    if a.limit:
        todo = todo[:a.limit]
    print('todo', len(todo), flush=True)
    key = secrets.token_urlsafe(24)
    p = start(a, key)
    lock = threading.Lock(); st = {'n': 0, 'tok': 0, 't0': time.monotonic(), 'drop_ans': 0}
    out = (a.out / 'items.jsonl').open('a')

    def work(r):
        pr = api(key, '/apply-template', {'messages': [{'role': 'user', 'content': r['prompt']}], 'chat_template_kwargs': {'enable_thinking': False}})['prompt']
        res = api(key, '/completion', {'prompt': pr, 'n_predict': a.n_predict, 'temperature': a.temp, 'top_p': 0.95, 'n_probs': a.topk,
                                       'post_sampling_probs': False, 'cache_prompt': True, 'stream': False})
        cp = res.get('completion_probabilities') or []
        ids, lp, tid, tlp, tail = [], [], [], [], []
        for c in cp:
            top = c.get('top_logprobs') or c.get('top_probs') or []
            ids.append(c['id']); lp.append(round(c['logprob'], 4))
            tid.append([t['id'] for t in top]); tlp.append([round(t['logprob'], 4) for t in top])
            tail.append(round(max(0.0, 1 - sum(math.exp(t['logprob']) for t in top)), 5))
        ans = res.get('content', '')
        row = {'id': r['id'], 'prompt': r['prompt'], 'answer': ans, 'n': len(ids), 'finish': res.get('stop_type') or res.get('stopped_eos'),
               'ids': ids, 'lp': lp, 'top': [tid, tlp], 'tail': tail}
        na = ' '.join(norm(ans))
        bad = any(b in na for b in bans)
        with lock:
            if bad:
                drop.write(json.dumps({'id': r['id'], 'why': 'answer_contains_reference'}) + '\n'); drop.flush(); st['drop_ans'] += 1
            else:
                out.write(json.dumps(row, ensure_ascii=False) + '\n'); out.flush()
            st['n'] += 1; st['tok'] += len(ids)
            if st['n'] % 20 == 0:
                dt = time.monotonic() - st['t0']
                (a.out / 'progress.json').write_text(json.dumps({'done': st['n'], 'of': len(todo), 'tokens': st['tok'], 'sec': round(dt), 'answers_per_min': round(60 * st['n'] / dt, 2),
                                                                'tok_per_s': round(st['tok'] / dt, 1), 'dropped_answer_ref': st['drop_ans']}))
    try:
        with ThreadPoolExecutor(a.parallel) as ex:
            list(ex.map(work, todo))
    finally:
        p.terminate(); p.wait()
    (a.out / 'DONE').write_text('done\n')


if __name__ == '__main__':
    sys.exit(main())
