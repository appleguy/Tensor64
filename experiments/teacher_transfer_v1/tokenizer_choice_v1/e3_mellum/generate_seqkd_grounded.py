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

def grounded_prompt(row):
    base = prompt_for(row)
    reference = row['messages'][-1].get('content')
    if not isinstance(reference, str) or not reference.strip() or any(c in reference for c in FORBIDDEN):
        raise ValueError('invalid reviewed reference')
    reference.encode('utf-8', 'strict')
    instruction = ('Answer the question in the style of a concise teacher, 1-4 sentences, '
                   'using only the fact(s) below; do not add facts.\n\n'
                   'Reviewed reference:\n' + reference)
    marker = '<|im_start|>assistant\n'
    return base[:-len(marker)] + '<|im_start|>user\n' + instruction + '<|im_end|>\n' + marker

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

def main():
    p = argparse.ArgumentParser()
    for name in ('kept', 'model', 'server', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--model-sha', required=True); p.add_argument('--server-sha', required=True)
    p.add_argument('--port', type=int, default=18941); p.add_argument('--parallel', type=int, default=4)
    a = p.parse_args()
    if a.model_sha.lower() != MODEL_SHA or digest(a.kept.read_bytes()) != KEPT_SHA:
        raise ValueError('input hash mismatch')
    rows = [json.loads(x) for x in a.kept.read_text(encoding='utf-8').splitlines()]
    if len(rows) != 2133 or len({(r['candidate_id'], r['candidate_sha256']) for r in rows}) != len(rows):
        raise ValueError('invalid kept membership')
    prompts = [grounded_prompt(row) for row in rows]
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
                ids = request('/tokenize', {'content':prompt, 'add_special':False, 'parse_special':True})['tokens']
                if not ids or ids[0] != 27 or len(ids) > 1888: raise ValueError('invalid or oversized teacher context')
                resp = request('/completion', {'prompt': ids, 'n_predict':160, 'temperature':0, 'cache_prompt':False, 'return_tokens':True, 'stream':False})
                return {'candidate_id':row['candidate_id'], 'candidate_sha256':row['candidate_sha256'], 'context_sha256':digest(prompt.encode('utf-8')), 'answer':resp.get('content'), 'tokens':resp.get('tokens'), 'stop_type':resp.get('stop_type'), 'truncated':resp.get('truncated'), 'status':classify(resp), 'model_sha256':a.model_sha.lower(), 'runtime_sha256':a.server_sha.lower(), 'template_sha256':digest(TEMPLATE.encode())}
            with (a.out/'generated.jsonl').open('x', encoding='utf-8') as out, concurrent.futures.ThreadPoolExecutor(max_workers=a.parallel) as pool:
                for item in pool.map(generate, range(len(rows))):
                    out.write(json.dumps(item, ensure_ascii=False)+'\n'); out.flush()
            manifest = {'kept_sha256': KEPT_SHA, 'model_sha256': a.model_sha.lower(), 'runtime_sha256': a.server_sha.lower(), 'template_sha256': digest(TEMPLATE.encode()), 'output_sha256': digest((a.out/'generated.jsonl').read_bytes()), 'max_tokens': 160, 'rows': len(rows), 'reference': 'kept final assistant message', 'acceptance': 'native EOT required; pending independent review'}
            (a.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
        finally:
            server.terminate()
            try: server.wait(timeout=30)
            except subprocess.TimeoutExpired: server.kill(); server.wait()

if __name__ == '__main__': main()
