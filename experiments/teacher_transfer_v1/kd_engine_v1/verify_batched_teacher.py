#!/usr/bin/env python3
"""Compare five chat windows against unsampled llama-server full-head prefixes."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen
from batched_teacher_scorer import api, prepare, run_native, write_requests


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
                gold = tokens[start+j]
                references.append({'token_id': gold, 'observed_logp': probs[gold],
                    'top128': [{'id': k, 'logprob': probs[k]} for k in sorted(probs, key=lambda k: (-probs[k], k))[:128]],
                    'full_probability_mass': math.fsum(math.exp(v) for v in probs.values() if v is not None)})
    finally:
        server.terminate()
        try: server.wait(timeout=30)
        except subprocess.TimeoutExpired: server.kill(); server.wait()
    # Identical token IDs are scored a second time as separate prefixes by the
    # same native executable. This isolates batching from server/runtime math.
    singles = [(tokens[:start+j+1], start+j, [prefix])
               for tokens, start, prefixes in windows for j, prefix in enumerate(prefixes)]
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp)/'requests.bin'; write_requests(req, windows)
        native_output = run_native([args.native,args.model,str(req),'8'], env)
        req_single = Path(tmp)/'single.bin'; write_requests(req_single, singles)
        single_output = run_native([args.native,args.model,str(req_single),'8'], env)
    heads = [json.loads(x) for x in native_output.splitlines()]
    single_heads = [json.loads(x) for x in single_output.splitlines()]
    report = compare_heads(windows, references, heads, single_heads, args.tolerance)
    Path(args.out).write_text(json.dumps(report, allow_nan=False), encoding='utf8')
    if report['failed']:
        raise ValueError('equivalence failed; full diagnostics saved to ' + args.out)


def compare_heads(windows, references, heads, single_heads, tolerance):
    """Keep all positions, including failures, so three execution paths can be compared."""
    expected = [(i, j, tokens[start+j]) for i, (tokens, start, prefixes) in enumerate(windows)
                for j in range(len(prefixes))]
    if not (len(expected) == len(references) == len(heads) == len(single_heads)):
        raise ValueError('head count mismatch')
    positions = []
    for (window, position, gold), ref, batch, single in zip(expected, references, heads, single_heads):
        if (batch['window'], batch['position'], batch['token_id']) != (window, position, gold):
            raise ValueError('batched row alignment mismatch')
        if ref['token_id'] != gold or single['token_id'] != gold:
            raise ValueError('reference target alignment mismatch')
        ref_ids = {x['id'] for x in ref['top128']}
        batch_ids = {x['id'] for x in batch['top128']}
        single_ids = {x['id'] for x in single['top128']}
        ref_lps = {x['id']: x['logprob'] for x in ref['top128']}
        batch_lps = {x['id']: x['logprob'] for x in batch['top128']}
        top_delta = max((abs(batch_lps[k] - ref_lps[k]) for k in batch_ids & ref_ids), default=0.0)
        positions.append({'window': window, 'position': position, 'token_id': gold,
                          'server': ref, 'batch': batch, 'single': single,
                          'batch_server_delta': batch['observed_logp'] - ref['observed_logp'],
                          'single_server_delta': single['observed_logp'] - ref['observed_logp'],
                          'batch_single_delta': batch['observed_logp'] - single['observed_logp'],
                          'batch_server_top128_overlap': len(batch_ids & ref_ids),
                          'batch_server_top128_max_abs_delta': top_delta,
                          'batch_single_top128_overlap': len(batch_ids & single_ids)})
    def stats(field):
        values = [abs(p[field]) for p in positions]
        return {'max_abs': max(values), 'mean_abs': math.fsum(values)/len(values),
                'over_tolerance': sum(x > tolerance for x in values)}
    summaries = {key: stats(key) for key in ('batch_server_delta', 'single_server_delta', 'batch_single_delta')}
    failed = any(abs(p['batch_server_delta']) > tolerance or p['batch_server_top128_overlap'] != 128
                 or p['batch_server_top128_max_abs_delta'] > tolerance
                 for p in positions)
    return {'windows': len(windows), 'positions_count': len(positions), 'tolerance': tolerance,
            'failed': failed, 'summary': summaries, 'positions': positions}

if __name__ == '__main__': main()
