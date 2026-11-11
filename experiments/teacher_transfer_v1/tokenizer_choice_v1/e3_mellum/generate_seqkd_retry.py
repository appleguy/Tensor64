#!/usr/bin/env python3
"""Generate Mellum final answers; generated rows are not review approvals."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import time
from urllib.request import Request, urlopen

KEPT_SHA = 'f3d14657583c5ca6028a4629a0854b9c9fa306634bc59b7fc55e5756cc6b1491'
MODEL_SHA = '273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2'
TEMPLATE = 'mellum-im-start-role-newline-content-im-end-newline-v1'
SPECIAL_IDS = set(range(23)) | {25, 26, 27, 28, 33, 34}
FORBIDDEN = ('<|im_start|>', '<|im_end|>', '<|endoftext|>', '<think>', '</think>', '<|think', '<assistant>', '</assistant>', '<system>', '</system>', '<user>', '</user>')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def prompt_for(row):
    messages = row['messages']
    if not isinstance(messages, list) or not messages or messages[-1].get('role') != 'assistant':
        raise ValueError('missing final assistant')
    context = messages[:-1]
    offset = int(bool(context and context[0].get('role') == 'system'))
    turns = context[offset:]
    if not turns or any(m.get('role') != ('user' if i % 2 == 0 else 'assistant') for i, m in enumerate(turns)) or turns[-1]['role'] != 'user':
        raise ValueError('invalid chat roles')
    for m in context:
        if not isinstance(m.get('content'), str) or any(c in m['content'] for c in FORBIDDEN):
            raise ValueError('invalid or control-bearing context')
        m['content'].encode('utf-8', 'strict')
    return ''.join('<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' for m in context) + '<|im_start|>assistant\n'

def classify(response):
    answer, tokens = response.get('content', response.get('answer')), response.get('tokens')
    if not isinstance(answer, str) or not answer.strip() or '\ufffd' in answer or any(c in answer for c in FORBIDDEN):
        return 'invalid_content'
    try:
        answer.encode('utf-8', 'strict')
    except UnicodeError:
        return 'invalid_utf8'
    if response.get('truncated') is not False or response.get('stop_type') != 'eos':
        return 'truncated_or_non_native_stop'
    if not isinstance(tokens, list) or not tokens or tokens[-1] != 28 or any(not isinstance(t, int) or t in SPECIAL_IDS for t in tokens[:-1]):
        return 'missing_native_eot_or_control'
    return 'pending_review'

def retry_plan(rows, prior):
    if len(rows) != len(prior): raise ValueError('prior length mismatch')
    retry = []
    for row, old in zip(rows, prior):
        if (row['candidate_id'], row['candidate_sha256']) != (old['candidate_id'], old['candidate_sha256']): raise ValueError('prior membership or order mismatch')
        if old.get('context_sha256') != digest(prompt_for(row).encode('utf-8')): raise ValueError('prior context mismatch')
        if old.get('status') != classify(old): raise ValueError('prior status mismatch')
        retry.append(old.get('stop_type') == 'limit' and old.get('status') == 'truncated_or_non_native_stop')
    return retry

def main():
    p = argparse.ArgumentParser()
    for name in ('kept', 'model', 'server', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--model-sha', required=True); p.add_argument('--server-sha', required=True)
    p.add_argument('--port', type=int, default=18941); p.add_argument('--parallel', type=int, default=4)
    p.add_argument('--prior', type=Path); p.add_argument('--prior-sha'); p.add_argument('--max-tokens', type=int, choices=(256,640), default=256)
    a = p.parse_args()
    if a.model_sha.lower() != MODEL_SHA or digest(a.kept.read_bytes()) != KEPT_SHA:
        raise ValueError('input hash mismatch')
    rows = [json.loads(x) for x in a.kept.read_text(encoding='utf-8').splitlines()]
    if len(rows) != 2133 or len({(r['candidate_id'], r['candidate_sha256']) for r in rows}) != len(rows):
        raise ValueError('invalid kept membership')
    prompts = [prompt_for(row) for row in rows]
    prior = None
    if a.prior:
        if a.max_tokens != 640 or not a.prior_sha or digest(a.prior.read_bytes()) != a.prior_sha: raise ValueError('retry requires bound prior and 640-token cap')
        prior = [json.loads(line) for line in a.prior.read_text(encoding='utf-8').splitlines()]
        retry = retry_plan(rows, prior)
        if not any(retry): raise ValueError('no eligible capped rows')
    elif a.max_tokens != 256 or a.prior_sha:
        raise ValueError('initial run requires 256-token cap and no prior')
    if a.out.exists(): raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    key = secrets.token_urlsafe(24); base = f'http://127.0.0.1:{a.port}'
    def request(path, obj=None):
        data = None if obj is None else json.dumps(obj, ensure_ascii=False).encode('utf-8')
        req = Request(base + path, data=data, headers={'Authorization':'Bearer '+key, 'Content-Type':'application/json'})
        with urlopen(req, timeout=1800) as resp: return json.loads(resp.read().decode('utf-8', 'strict'))
    env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = '1'; env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['PATH'] = str(a.server.parent) + os.pathsep + env.get('PATH', '')
    cmd = [str(a.server), '--model', str(a.model), '--offline', '--host', '127.0.0.1', '--port', str(a.port), '--api-key', key, '--no-webui', '--device', 'CUDA0', '--main-gpu', '0', '--split-mode', 'none', '--fit', 'off', '--n-gpu-layers', '99', '--n-cpu-moe', '0', '--ctx-size', str(2048*a.parallel), '--parallel', str(a.parallel), '--batch-size', '512', '--ubatch-size', '256', '--no-warmup']
    with (a.out/'server.log').open('x', encoding='utf-8') as log:
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                if server.poll() is not None: raise RuntimeError('server exited')
                try:
                    if request('/health').get('status') == 'ok': break
                except Exception: time.sleep(1)
            else: raise TimeoutError('server startup')
            def generate(index):
                row, prompt = rows[index], prompts[index]
                if prior is not None and not retry[index]: return prior[index]
                ids = request('/tokenize', {'content':prompt, 'add_special':False, 'parse_special':True})['tokens']
                if not ids or ids[0] != 27 or len(ids) > 2048 - a.max_tokens: raise ValueError('invalid or oversized teacher context')
                resp = request('/completion', {'prompt': ids, 'n_predict':a.max_tokens, 'temperature':0, 'cache_prompt':False, 'return_tokens':True, 'stream':False})
                return {'candidate_id':row['candidate_id'], 'candidate_sha256':row['candidate_sha256'], 'context_sha256':digest(prompt.encode('utf-8')), 'answer':resp.get('content'), 'tokens':resp.get('tokens'), 'stop_type':resp.get('stop_type'), 'truncated':resp.get('truncated'), 'status':classify(resp), 'model_sha256':a.model_sha.lower(), 'runtime_sha256':a.server_sha.lower(), 'template_sha256':digest(TEMPLATE.encode())}
            with (a.out/'generated.jsonl').open('x', encoding='utf-8') as out, concurrent.futures.ThreadPoolExecutor(max_workers=a.parallel) as pool:
                for item in pool.map(generate, range(len(rows))):
                    out.write(json.dumps(item, ensure_ascii=False)+'\n'); out.flush()
            manifest = {'kept_sha256': KEPT_SHA, 'model_sha256': a.model_sha.lower(), 'runtime_sha256': a.server_sha.lower(), 'template_sha256': digest(TEMPLATE.encode()), 'output_sha256': digest((a.out/'generated.jsonl').read_bytes()), 'prior_sha256': a.prior_sha, 'initial_cap':256, 'retry_cap':a.max_tokens if prior is not None else None, 'retry_rows':sum(retry) if prior is not None else 0, 'deviation':'retry only capped rows at 640 instead of 256; native EOT required' if prior is not None else None}
            (a.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
        finally:
            server.terminate()
            try: server.wait(timeout=30)
            except subprocess.TimeoutExpired: server.kill(); server.wait()

if __name__ == '__main__': main()
