#!/usr/bin/env python3
"""Generate teacher answers with a llama-server GGUF (thinking off, greedy). Usage: seqkd_gen_llama.py SERVER_EXE GGUF IN.jsonl OUT.jsonl PORT [--par 8]"""
import json, subprocess, sys, time, urllib.request, concurrent.futures as cf
exe, gguf, inp, out, port = sys.argv[1:6]
par = int(sys.argv[sys.argv.index('--par') + 1]) if '--par' in sys.argv else 8
srv = subprocess.Popen([exe, '-m', gguf, '--port', str(port), '-ngl', '99', '-c', str(par * 1536), '--parallel', str(par), '--jinja'],
                       stdout=subprocess.DEVNULL, stderr=open(out + '.srv.log', 'w'))
url = f'http://127.0.0.1:{port}'
for _ in range(600):
    try: urllib.request.urlopen(url + '/health', timeout=2); break
    except Exception:
        if srv.poll() is not None: raise SystemExit('server exited')
        time.sleep(2)
rows = [json.loads(l) for l in open(inp)]
def call(r):
    body = json.dumps({'messages': r['messages'], 'temperature': 0, 'max_tokens': 128,
                       'chat_template_kwargs': {'enable_thinking': False}}).encode()
    req = urllib.request.Request(url + '/v1/chat/completions', body, {'Content-Type': 'application/json'})
    d = json.load(urllib.request.urlopen(req, timeout=300)); c = d['choices'][0]
    return {'id': r['id'], 'answer': c['message'].get('content') or '', 'finish': c['finish_reason'], 'n_tokens': d['usage']['completion_tokens']}
t0 = time.time()
with cf.ThreadPoolExecutor(par) as ex, open(out, 'w') as o:
    for res in ex.map(call, rows): o.write(json.dumps(res) + '\n')
srv.terminate(); print('done', len(rows), round(time.time() - t0, 1), 's')
