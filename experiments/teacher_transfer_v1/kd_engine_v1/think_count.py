#!/usr/bin/env python3
"""t-train.5.6: how often does a thinking-off teacher still emit think tags? Generates answers via llama-server and counts <think>/</think> tokens.
  think_count.py --model GGUF --runtime llama-server --prompts prompts.jsonl --out DIR [--n 500] [--think-ids 8 9]
"""
import argparse, json, os, secrets, subprocess, sys, time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

PORT = 19692


def api(key, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f'http://127.0.0.1:{PORT}{path}', data=data, headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--runtime', default='llama-server'); ap.add_argument('--prompts', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path); ap.add_argument('--n', type=int, default=500); ap.add_argument('--think-ids', type=int, nargs=2, default=[8, 9])
    ap.add_argument('--temp', type=float, default=0.7); ap.add_argument('--n-predict', type=int, default=384)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in a.prompts.read_text().splitlines() if l.strip()][:a.n]
    key = secrets.token_urlsafe(24); kf = a.out / 'key.txt'; kf.write_text(key + '\n'); os.chmod(kf, 0o600)
    p = subprocess.Popen([a.runtime, '--model', a.model, '--host', '127.0.0.1', '--port', str(PORT), '--api-key-file', str(kf), '--no-webui', '--n-gpu-layers', '99',
                          '--ctx-size', '4096', '--parallel', '4', '--jinja'], stdout=(a.out / 'server.out').open('wb'), stderr=(a.out / 'server.err').open('wb'), stdin=subprocess.DEVNULL)
    t = time.monotonic()
    while True:
        if p.poll() is not None or time.monotonic() - t > 600:
            raise RuntimeError('server')
        try:
            if api(key, '/health', timeout=3).get('status') == 'ok':
                break
        except (URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(1)
    from concurrent.futures import ThreadPoolExecutor
    def work(r):
        pr = api(key, '/apply-template', {'messages': [{'role': 'user', 'content': r['prompt']}], 'chat_template_kwargs': {'enable_thinking': False}})['prompt']
        res = api(key, '/completion', {'prompt': pr, 'n_predict': a.n_predict, 'temperature': a.temp, 'top_p': 0.95, 'return_tokens': True, 'stream': False})
        toks = res.get('tokens') or []
        return {'id': r['id'], 'n': len(toks), 'open': toks.count(a.think_ids[0]), 'close': toks.count(a.think_ids[1]), 'finish': res.get('stop_type'), 'head': res.get('content', '')[:120]}
    try:
        with ThreadPoolExecutor(4) as ex:
            R = list(ex.map(work, rows))
    finally:
        p.terminate(); p.wait()
    (a.out / 'think_rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in R))
    S = {'answers': len(R), 'with_open': sum(r['open'] > 0 for r in R), 'with_close': sum(r['close'] > 0 for r in R), 'with_any': sum(r['open'] + r['close'] > 0 for r in R),
         'tokens': sum(r['n'] for r in R), 'hit_cap': sum(r['finish'] == 'limit' for r in R)}
    (a.out / 'summary.json').write_text(json.dumps(S, indent=1)); print(json.dumps(S))


if __name__ == '__main__':
    sys.exit(main())
