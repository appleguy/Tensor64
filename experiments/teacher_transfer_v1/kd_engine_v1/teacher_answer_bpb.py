#!/usr/bin/env python3
"""t-train.5.5: teacher-forced held-out answer NLL for one GGUF teacher (llama-server, full-vocab logprobs), own vs mismatched question.

Per item the answer tokens (not the stop token) are scored under the model's own chat template with the item's question and with
the mismatched item's question (same pairing as the student cond-gap rows). Reported as nats/token and bits per answer byte, so
tokenizers compare; the student's bits per byte uses the same answers (ans_nats / utf8 bytes / ln2).
  teacher_answer_bpb.py --model GGUF --runtime llama-server --items heldout200.jsonl --rows heldout_rows.jsonl --out DIR [--no-think]
"""
import argparse, json, math, os, secrets, subprocess, sys, time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

PORT = 19690


def api(key, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    req = Request(f'http://127.0.0.1:{PORT}{path}', data=data, headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start(a, key):
    kf = a.out / 'key.txt'; kf.write_text(key + '\n'); os.chmod(kf, 0o600)
    cmd = [a.runtime, '--model', str(a.model), '--host', '127.0.0.1', '--port', str(PORT), '--api-key-file', str(kf), '--no-webui',
           '--n-gpu-layers', '99', '--ctx-size', '1024', '--parallel', '1', '--batch-size', '256', '--ubatch-size', '256', '--jinja'] + a.extra
    p = subprocess.Popen(cmd, stdout=(a.out / 'server.out').open('wb'), stderr=(a.out / 'server.err').open('wb'), stdin=subprocess.DEVNULL)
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


def tokenize(key, s):
    return api(key, '/tokenize', {'content': s, 'parse_special': True, 'add_special': False})['tokens']


def answer_nats(key, question, answer, opts, width):
    """Return (nats over answer tokens, n tokens) for the answer given the question."""
    msgs = [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}]
    full = api(key, '/apply-template', dict(opts, messages=msgs))['prompt']
    start = full.rfind(answer)
    if start < 0:
        raise ValueError('answer not found in rendered template')
    ids = tokenize(key, full)
    pre = tokenize(key, full[:start])
    upto = tokenize(key, full[:start + len(answer)])
    a0 = 0
    while a0 < min(len(pre), len(ids)) and pre[a0] == ids[a0]:
        a0 += 1
    a0 = max(a0, len(pre) - 1)  # BPE may merge the boundary token; score from the first token not shared
    a1 = 0
    while a1 < min(len(upto), len(ids)) and upto[a1] == ids[a1]:
        a1 += 1
    a1 = max(a1, a0 + 1)
    nats = 0.0
    for i in range(a0, a1):
        r = api(key, '/completion', {'prompt': ids[:i], 'n_predict': 1, 'n_probs': width, 'temperature': -1.0, 'samplers': ['temperature'], 'top_k': 0,
                                      'top_p': 1.0, 'min_p': 0.0, 'post_sampling_probs': False, 'cache_prompt': True, 'stream': False})
        rows = r.get('completion_probabilities') or r.get('probs')
        top = rows[0].get('top_logprobs') or rows[0].get('top_probs')
        lp = next((t['logprob'] for t in top if t['id'] == ids[i]), None)
        if lp is None or lp != lp:
            raise ValueError('gold token missing from full-vocab head')
        nats -= lp
    return nats, a1 - a0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--runtime', default='llama-server')
    ap.add_argument('--items', required=True, type=Path); ap.add_argument('--rows', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path); ap.add_argument('--width', type=int, default=262144)
    ap.add_argument('--no-think', action='store_true'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--extra', nargs='*', default=[])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    items = {r['id']: r for r in map(json.loads, a.items.read_text().splitlines()) if r}
    rows = [json.loads(l) for l in a.rows.read_text().splitlines() if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    opts = {'chat_template_kwargs': {'enable_thinking': False}} if a.no_think else {}
    key = secrets.token_urlsafe(24)
    done = {json.loads(l)['id'] for l in (a.out / 'items.jsonl').read_text().splitlines()} if (a.out / 'items.jsonl').exists() else set()
    p = start(a, key)
    try:
        with (a.out / 'items.jsonl').open('a') as f:
            for r in rows:
                if r['id'] in done:
                    continue
                it, mis = items[r['id']], items[r['mismatch_id']]
                own, n = answer_nats(key, it['question'], it['answer'], opts, a.width)
                mn, n2 = answer_nats(key, mis['question'], it['answer'], opts, a.width)
                f.write(json.dumps({'id': it['id'], 'bytes': len(it['answer'].encode()), 'n': n, 'own_nats': own, 'mis_nats': mn,
                                    'student_own_nats': r['own']['ans_nats'], 'student_mis_nats': r['mis']['ans_nats']}) + '\n'); f.flush()
    finally:
        p.terminate(); p.wait()
    R = [json.loads(l) for l in (a.out / 'items.jsonl').read_text().splitlines()]
    b = sum(x['bytes'] for x in R); n = sum(x['n'] for x in R); l2 = math.log(2)
    S = {'items': len(R), 'answer_bytes': b, 'teacher_answer_tokens': n,
         'teacher_nats_per_token_own': sum(x['own_nats'] for x in R) / n, 'teacher_nats_per_token_mis': sum(x['mis_nats'] for x in R) / n,
         'teacher_bpb_own': sum(x['own_nats'] for x in R) / b / l2, 'teacher_bpb_mis': sum(x['mis_nats'] for x in R) / b / l2,
         'student_bpb_own': sum(x['student_own_nats'] for x in R) / b / l2, 'student_bpb_mis': sum(x['student_mis_nats'] for x in R) / b / l2}
    S['teacher_bpb_gap'] = S['teacher_bpb_mis'] - S['teacher_bpb_own']; S['student_bpb_gap'] = S['student_bpb_mis'] - S['student_bpb_own']
    (a.out / 'summary.json').write_text(json.dumps(S, indent=1)); print(json.dumps(S))


if __name__ == '__main__':
    sys.exit(main())
