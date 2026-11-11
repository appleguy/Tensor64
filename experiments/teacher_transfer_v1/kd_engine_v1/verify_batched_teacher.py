#!/usr/bin/env python3
"""Compare five chat windows against unsampled llama-server full-head prefixes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen
from batched_teacher_scorer import api, prepare, write_requests


def main():
    p = argparse.ArgumentParser()
    for name in ('server-exe', 'native', 'model', 'input', 'out'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--gpu-index', type=int, choices=(0, 1), required=True)
    p.add_argument('--port', type=int, default=19691)
    p.add_argument('--tolerance', type=float, default=.05)
    args = p.parse_args()
    env = os.environ.copy(); env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'; env['CUDA_VISIBLE_DEVICES']=str(args.gpu_index)
    env['PATH'] = str(Path(args.server_exe).parent) + os.pathsep + env['PATH']
    base = 'http://127.0.0.1:%d' % args.port
    cmd = [args.server_exe, '--model', args.model, '--host', '127.0.0.1', '--port', str(args.port),
           '--device', 'CUDA0', '--n-gpu-layers', '99', '--split-mode', 'none', '--fit', 'off',
           '--ctx-size', '512', '--batch-size', '512', '--ubatch-size', '512', '--parallel', '1', '--jinja']
    server = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(480):
            if server.poll() is not None: raise RuntimeError('server exited during startup')
            try:
                with urlopen(base+'/health', timeout=2) as r:
                    if json.load(r).get('status') == 'ok': break
            except (OSError, URLError): pass
            time.sleep(.5)
        else: raise TimeoutError('server startup')
        call = lambda path, body: api(base, '', path, body)
        rows = [json.loads(x) for x in Path(args.input).read_text(encoding='utf8').splitlines() if x.strip()]
        windows = []
        for row in rows:
            try:
                w = prepare(row['messages'], 'nemotron', call)
                if len(w[0]) <= 512: windows.append(w)
            except ValueError: continue
            if len(windows) == 5: break
        if len(windows) != 5: raise ValueError('five eligible windows unavailable')
        references = []
        for tokens, start, prefixes in windows:
            for j, prefix in enumerate(prefixes):
                response = call('/completion', {'prompt': prefix, 'n_predict': 1, 'n_probs': 131072,
                    'temperature': -1.0, 'samplers':['temperature'], 'top_k':0, 'top_p':1.0,
                    'min_p':0.0, 'post_sampling_probs':False, 'cache_prompt':True, 'stream':False})
                entries = response.get('completion_probabilities', response.get('probs'))[0]
                top = entries.get('top_logprobs', entries.get('top_probs'))
                if len(top) != 131072: raise ValueError('server did not return full vocabulary')
                probs = {item['id']: item['logprob'] for item in top}
                references.append((tokens[start+j], probs))
    finally:
        server.terminate()
        try: server.wait(timeout=30)
        except subprocess.TimeoutExpired: server.kill(); server.wait()
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp)/'requests.bin'; write_requests(req, windows)
        proc = subprocess.run([args.native,args.model,str(req),'8'], env=env, text=True, capture_output=True, check=True)
    heads = [json.loads(x) for x in proc.stdout.splitlines()]
    if len(heads) != len(references): raise ValueError('head count mismatch')
    worst = 0.0
    for head, (gold, probs) in zip(heads, references):
        if gold != head['token_id']: raise ValueError('gold mismatch')
        delta = abs(head['observed_logp'] - probs[gold]); worst = max(worst, delta)
        if delta > args.tolerance: raise ValueError('observed logP mismatch: %s' % delta)
        native_ids = {x['id'] for x in head['top128']}
        reference_ids = set(sorted(probs, key=lambda k: (-probs[k], k))[:128])
        if native_ids != reference_ids: raise ValueError('top-128 IDs mismatch')
        for item in head['top128']:
            delta = abs(item['logprob']-probs[item['id']]); worst = max(worst, delta)
            if delta > args.tolerance: raise ValueError('top-128 logP mismatch: %s' % delta)
    Path(args.out).write_text(json.dumps({'windows':5, 'positions':len(heads), 'max_logp_error':worst,
                                           'tolerance':args.tolerance}), encoding='utf8')

if __name__ == '__main__': main()
