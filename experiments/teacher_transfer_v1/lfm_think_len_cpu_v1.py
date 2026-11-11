#!/usr/bin/env python3
"""Measure native LFM2.5-8B-A1B reasoning lengths and retain llama.cpp token heads."""
import argparse
from array import array
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from urllib.request import Request, urlopen

MODEL_SHA = '4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0'
MODEL_BYTES = 5155564768
VOCAB = 128000
MAX_NEW = 4096
WIDTH = 64
FULL_PROMPTS = 20
PORT = 19743
RESERVE = 20 * 1024**3


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def request(url, key, body=None, timeout=1200):
    data = None if body is None else json.dumps(body, ensure_ascii=False, separators=(',', ':')).encode()
    req = Request(url, data=data, headers={'Authorization': 'Bearer ' + key,
                                           'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw)


def probability_rows(response):
    rows = response.get('completion_probabilities', response.get('probs'))
    if not isinstance(rows, list):
        raise ValueError('llama.cpp response lacks completion_probabilities')
    return rows


def entries(row):
    values = row.get('top_logprobs', row.get('top_probs'))
    if not isinstance(values, list) or not values:
        raise ValueError('llama.cpp response lacks top log-probability entries')
    return values


def token_rows(response, expected_width=WIDTH):
    parsed = []
    for row in probability_rows(response):
        top = entries(row)
        if expected_width and len(top) != expected_width:
            raise ValueError(f'Expected {expected_width} top-logprob entries, got {len(top)}')
        values = []
        for item in top:
            idx = item.get('id')
            lp = item.get('logprob')
            if type(idx) is not int or not 0 <= idx < VOCAB:
                raise ValueError('Invalid sampled/top token ID')
            if lp is not None and (not isinstance(lp, (int, float)) or math.isnan(lp) or lp > 1e-5):
                raise ValueError('Invalid log-probability')
            values.append([idx, float('-inf') if lp is None else float(lp)])
        chosen = row.get('id')
        if chosen is None:
            chosen = top[0].get('id')
        chosen_lp = next((lp for idx, lp in values if idx == chosen), None)
        if type(chosen) is not int or chosen_lp is None:
            raise ValueError('Sampled token ID is absent from probability list')
        if chosen != top[0].get('id'):
            raise ValueError('Greedy decode did not select the highest-probability token')
        parsed.append({'id': chosen, 'logprob': chosen_lp, 'top': values})
    return parsed


def stop_reached(response, eot_id, generated):
    if eot_id in generated:
        return True
    if response.get('stopped_eos') is True:
        return True
    return str(response.get('stop_type', '')).lower() in ('eos', 'eot', 'stop')


def boundary_stats(tokens, opening_id, closing_id, eot_id):
    live = [i for i, token in enumerate(tokens) if token['id'] != eot_id]
    ids = [tokens[i]['id'] for i in live]
    open_at = next((i for i, idx in enumerate(ids) if idx == opening_id), None)
    close_at = next((i for i, idx in enumerate(ids) if idx == closing_id), None)
    if close_at is not None:
        thinking = close_at - (open_at + 1 if open_at is not None and open_at < close_at else 0)
        boundary = live[close_at] + 1
        answer_start = close_at + 1
    elif open_at is not None:
        thinking = len(ids) - open_at - 1
        boundary = len(tokens)
        answer_start = len(ids)
    else:
        thinking = 0
        boundary = 0
        answer_start = 0
    return max(0, thinking), sum(1 for i in range(answer_start, len(ids))) if close_at is not None or open_at is None else 0, boundary


def apply_template(base, key, messages):
    return request(base + '/apply-template', key,
                   {'messages': messages, 'add_generation_prompt': True})['prompt']


def tokenize(base, key, text):
    return request(base + '/tokenize', key,
                   {'content': text, 'parse_special': True, 'add_special': False})['tokens']


def gen_request(base, key, prompt, n_probs):
    return request(base + '/completion', key, {
        'prompt': prompt,
        'n_predict': MAX_NEW if n_probs == WIDTH else 1,
        'n_probs': n_probs,
        'temperature': 0.0,
        'top_k': 1,
        'samplers': ['top_k', 'temperature'],
        'seed': 1,
        'cache_prompt': True,
        'post_sampling_probs': False,
        'stream': False,
        'return_tokens': True,
    })


def run_main_arm(arm, prompts, system, base, key, markers, out, workers):
    path = out / f'top{WIDTH}-{arm}.jsonl'
    lock = threading.Lock()
    started = time.perf_counter()
    token_count = 0
    prompts_done = 0
    elapsed_sum = 0.0

    def job(record):
        messages = []
        if arm == 'ultra':
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': record['question']})
        rendered = apply_template(base, key, messages)
        t = time.perf_counter()
        response = gen_request(base, key, rendered, WIDTH)
        duration = time.perf_counter() - t
        tokens = token_rows(response)
        thinking, answer, boundary = boundary_stats(tokens, markers['open'], markers['close'], markers['eot'])
        result = {
            'prompt_id': record['id'], 'source': record['source'], 'document': record['document'],
            'arm': arm, 'tokens': tokens, 'thinking_tokens': thinking, 'answer_tokens': answer,
            'thinking_answer_boundary_index': boundary,
            'end_of_turn': stop_reached(response, markers['eot'], [x['id'] for x in tokens]),
            'stop_type': response.get('stop_type'), 'stopped_eos': response.get('stopped_eos'),
            'generated_token_count': len(tokens), 'elapsed_seconds': duration,
        }
        with lock:
            nonlocal token_count, prompts_done, elapsed_sum
            with path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
                f.flush()
            token_count += len(tokens)
            prompts_done += 1
            elapsed_sum += duration
            if prompts_done % 10 == 0:
                print(json.dumps({'arm': arm, 'done': prompts_done, 'tokens': token_count}), flush=True)
        return result

    if path.exists():
        raise FileExistsError(path)
    path.touch(exist_ok=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, row) for row in prompts]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    wall = time.perf_counter() - started
    return {'arm': arm, 'prompts': prompts_done, 'tokens': token_count, 'wall_seconds': wall,
            'sum_request_seconds': elapsed_sum, 'tokens_per_second': token_count / wall if wall else 0.0,
            'file_bytes': path.stat().st_size}


def full_head_subset(base, key, prompts, systems, markers, out, full_ids, source_out=None,
                     resume=False):
    source_out = source_out or out
    paths = {arm: (out / f'full-vocab-{arm}.f32le', out / f'full-vocab-{arm}.jsonl')
             for arm in ('bare', 'ultra')}
    completed = {arm: set() for arm in ('bare', 'ultra')}
    for arm, (data, meta) in paths.items():
        if resume:
            data.touch(exist_ok=True)
            meta.touch(exist_ok=True)
            with meta.open(encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line)
                    completed[arm].add((item['prompt_id'], item['position']))
            expected_bytes = len(completed[arm]) * VOCAB * 4
            if data.stat().st_size != expected_bytes:
                raise RuntimeError(f'Full-vocab resume checkpoint size mismatch for {arm}: '
                                   f'{data.stat().st_size} != {expected_bytes}')
        else:
            if data.exists() or meta.exists():
                raise FileExistsError(data)
            data.touch(exist_ok=False)
            meta.touch(exist_ok=False)
    seen = 0
    mismatches = []
    for row in prompts:
        if row['id'] not in full_ids:
            continue
        for arm in ('bare', 'ultra'):
            messages = ([{'role': 'system', 'content': systems}] if arm == 'ultra' else [])
            messages.append({'role': 'user', 'content': row['question']})
            prefix = tokenize(base, key, apply_template(base, key, messages))
            generated_path = source_out / f'top{WIDTH}-{arm}.jsonl'
            target = None
            for line in generated_path.open(encoding='utf-8'):
                item = json.loads(line)
                if item['prompt_id'] == row['id']:
                    target = item
                    break
            if target is None:
                raise RuntimeError(f'No top-{WIDTH} output for full-logit prompt {row["id"]}/{arm}')
            generated = [t['id'] for t in target['tokens']]
            with paths[arm][0].open('ab') as binary, paths[arm][1].open('a', encoding='utf-8') as meta:
                for pos, expected in enumerate(generated):
                    if (row['id'], pos) in completed[arm]:
                        prefix = prefix + [expected]
                        continue
                    head = gen_request(base, key, prefix, VOCAB)
                    parsed = token_rows(head, VOCAB)
                    if len(parsed) != 1:
                        raise RuntimeError(f'Full-vocab request returned an unexpected row count for {row["id"]}/{arm}/{pos}')
                    replay_match = parsed[0]['id'] == expected
                    if not replay_match:
                        mismatches.append({'prompt_id': row['id'], 'arm': arm, 'position': pos,
                                           'target_token_id': expected,
                                           'replay_sample_token_id': parsed[0]['id']})
                    full = parsed[0]['top']
                    if len(full) != VOCAB or len({x[0] for x in full}) != VOCAB:
                        raise RuntimeError('Full-vocabulary response contains missing or duplicate IDs')
                    dense = [0.0] * VOCAB
                    max_lp = max(lp for _, lp in full)
                    for idx, lp in full:
                        dense[idx] = lp - max_lp
                    arr = array('f', dense)
                    if sys.byteorder != 'little':
                        arr.byteswap()
                    arr.tofile(binary)
                    meta.write(json.dumps({'prompt_id': row['id'], 'arm': arm, 'position': pos,
                                           'target_token_id': expected,
                                           'replay_sample_token_id': parsed[0]['id'],
                                           'replay_match': replay_match,
                                           'top_logprob_count': len(full)},
                                          separators=(',', ':')) + '\n')
                    meta.flush()
                    binary.flush()
                    completed[arm].add((row['id'], pos))
                    prefix = prefix + [expected]
                    seen += 1
                    if seen % 10 == 0:
                        print(json.dumps({'full_vocab_heads': seen}), flush=True)
    return {'heads': seen, 'bytes_per_head': VOCAB * 4,
            'encoding': 'max-centered float32 log probabilities, little-endian',
            'replay_mismatch_count': len(mismatches), 'replay_mismatches': mismatches,
            'total_heads': sum(len(entries) for entries in completed.values()),
            'bare_bytes': paths['bare'][0].stat().st_size,
            'ultra_bytes': paths['ultra'][0].stat().st_size,
            'bare_metadata_bytes': paths['bare'][1].stat().st_size,
            'ultra_metadata_bytes': paths['ultra'][1].stat().st_size}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--prompts', type=Path, required=True)
    p.add_argument('--persona', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parallel', type=int, default=4)
    p.add_argument('--skip-full', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--full-head-smoke', action='store_true')
    p.add_argument('--full-only', action='store_true')
    p.add_argument('--source-out', type=Path)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.model.stat().st_size != MODEL_BYTES or sha256(args.model) != MODEL_SHA:
        raise RuntimeError('Vendor Q4 model size or SHA256 does not match pinned LiquidAI artifact')
    prompts = [json.loads(line) for line in args.prompts.open(encoding='utf-8')]
    if len(prompts) != 150 or sum(row['source'] == 'kept' for row in prompts) != 120 or sum(
            row['source'] == 'shard2-persona' for row in prompts) != 30:
        raise ValueError('Expected exactly 120 kept and 30 shard2 persona questions')
    system = args.persona.read_text(encoding='utf-8')
    if shutil.disk_usage('E:\\').free < RESERVE:
        raise RuntimeError('E: reserve floor was violated before starting inference')
    args.out.mkdir(parents=True, exist_ok=args.resume)
    key = secrets.token_urlsafe(32)
    base = f'http://127.0.0.1:{PORT}'
    cmd = [str(args.runtime / 'llama-server.exe'), '--model', str(args.model), '--host', '127.0.0.1',
           '--port', str(PORT), '--api-key', key, '--no-webui', '--device', 'none',
           '--n-gpu-layers', '0', '--ctx-size', '32768', '--kv-unified-per-slot', '8192',
           '--parallel', str(args.parallel), '--threads', '4', '--threads-batch', '16',
           '--batch-size', '512', '--ubatch-size', '128', '--no-warmup', '--jinja']
    log_suffix = '-resume' if args.resume else ''
    server_out = args.out / f'server{log_suffix}.stdout.log'
    server_err = args.out / f'server{log_suffix}.stderr.log'
    child = None
    try:
        with server_out.open('xb') as stdout, server_err.open('xb') as stderr:
            child = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL)
            ready_started = time.monotonic()
            while True:
                if child.poll() is not None:
                    raise RuntimeError(f'llama-server exited during startup ({child.returncode})')
                if time.monotonic() - ready_started > 300:
                    raise TimeoutError('llama-server CPU startup exceeded 300 seconds')
                try:
                    if request(base + '/health', key, timeout=2).get('status') == 'ok':
                        break
                except Exception:
                    time.sleep(1)
            print(json.dumps({'server_ready_seconds': time.monotonic() - ready_started}), flush=True)
            marker_tokens = {name: tokenize(base, key, text) for name, text in
                             (('open', '<think>'), ('close', '</think>'), ('eot', '<|im_end|>'))}
            if any(len(value) != 1 for value in marker_tokens.values()):
                raise RuntimeError(f'Native special-token markers did not tokenize atomically: {marker_tokens}')
            markers = {name: value[0] for name, value in marker_tokens.items()}
            if args.smoke or args.full_head_smoke:
                row = prompts[0]
                rendered = apply_template(base, key, [{'role': 'user', 'content': row['question']}])
                if args.full_head_smoke:
                    prefix = tokenize(base, key, rendered)
                    head = request(base + '/completion', key, {
                        'prompt': prefix, 'n_predict': 1, 'n_probs': VOCAB,
                        'temperature': 0.0, 'top_k': 1,
                        'samplers': ['top_k', 'temperature'], 'seed': 1,
                        'cache_prompt': True, 'post_sampling_probs': False,
                        'stream': False, 'return_tokens': True,
                    })
                    parsed = token_rows(head, VOCAB)
                    values = parsed[0]['top']
                    if len({idx for idx, _ in values}) != VOCAB:
                        raise RuntimeError('Full-head smoke has duplicate or missing vocabulary IDs')
                    maximum = max(lp for _, lp in values)
                    dense = [0.0] * VOCAB
                    for idx, lp in values:
                        dense[idx] = lp - maximum
                    output = array('f', dense)
                    if sys.byteorder != 'little':
                        output.byteswap()
                    with (args.out / 'full-head-smoke.f32le').open('xb') as f:
                        output.tofile(f)
                    smoke = {'vocab_size': VOCAB, 'entries': len(values),
                             'sample_token_id': parsed[0]['id'],
                             'head_bytes': (args.out / 'full-head-smoke.f32le').stat().st_size}
                    with (args.out / 'full-head-smoke.json').open('x', encoding='utf-8') as f:
                        json.dump(smoke, f, indent=2)
                    print(json.dumps({'full_head_smoke': 'PASS', **smoke}), flush=True)
                    return
                response = request(base + '/completion', key, {
                    'prompt': rendered, 'n_predict': 1, 'n_probs': WIDTH,
                    'temperature': 0.0, 'top_k': 1,
                    'samplers': ['top_k', 'temperature'], 'seed': 1,
                    'cache_prompt': True, 'post_sampling_probs': False,
                    'stream': False, 'return_tokens': True,
                })
                parsed = token_rows(response)
                repeated = request(base + '/completion', key, {
                    'prompt': rendered, 'n_predict': 1, 'n_probs': WIDTH,
                    'temperature': 0.0, 'top_k': 1,
                    'samplers': ['top_k', 'temperature'], 'seed': 1,
                    'cache_prompt': True, 'post_sampling_probs': False,
                    'stream': False, 'return_tokens': True,
                })
                repeated_token = token_rows(repeated)[0]['id']
                if parsed[0]['id'] != repeated_token:
                    raise RuntimeError('Greedy repeat produced a different next token')
                smoke = {'model_sha256': MODEL_SHA, 'markers': markers,
                         'rendered_prompt': rendered, 'response_keys': sorted(response),
                         'completion_probabilities_count': len(probability_rows(response)),
                         'sample_token': parsed[0], 'stop_type': response.get('stop_type'),
                         'stopped_eos': response.get('stopped_eos'),
                         'repeated_sample_token_id': repeated_token}
                with (args.out / 'smoke.json').open('x', encoding='utf-8') as f:
                    json.dump(smoke, f, ensure_ascii=False, indent=2, allow_nan=False)
                print(json.dumps({'smoke': 'PASS', 'marker_ids': markers,
                                  'response_keys': sorted(response),
                                  'sample_token_id': parsed[0]['id']}), flush=True)
                return
            if args.full_only:
                if args.source_out is None:
                    raise ValueError('--source-out is required with --full-only')
                full_ids = {row['id'] for row in prompts[:10]} | {row['id'] for row in prompts[120:130]}
                full_stats = full_head_subset(base, key, prompts, system, markers, args.out,
                                              full_ids, args.source_out, args.resume)
                log_text = server_err.read_text(encoding='utf-8', errors='replace')
                if re.search(r'offloaded\s+[1-9]\d*/', log_text, re.IGNORECASE):
                    raise RuntimeError('llama-server log shows one or more GPU-offloaded layers')
                if 'initializing, n_slots =' not in log_text or 'CUDA' in log_text:
                    raise RuntimeError('CPU-only server placement could not be confirmed from its log')
                with (args.out / 'full-vocab-summary.json').open('x', encoding='utf-8') as f:
                    json.dump({'full_vocab': full_stats, 'source_out': str(args.source_out)},
                              f, indent=2, allow_nan=False)
                print(json.dumps({'full_vocab_complete': full_stats}, separators=(',', ':')), flush=True)
                return
            timings = []
            for arm in ('bare', 'ultra'):
                timing = run_main_arm(arm, prompts, system, base, key, markers, args.out, args.parallel)
                timings.append(timing)
                print(json.dumps({'arm_complete': timing}, separators=(',', ':')), flush=True)
            full_ids = {row['id'] for row in prompts[:10]} | {row['id'] for row in prompts[120:130]}
            full_stats = None if args.skip_full else full_head_subset(
                base, key, prompts, system, markers, args.out, full_ids)
            if child.poll() is not None:
                raise RuntimeError('llama-server exited before producing result')
            log_text = server_err.read_text(encoding='utf-8', errors='replace')
            if re.search(r'offloaded\s+[1-9]\d*/', log_text, re.IGNORECASE):
                raise RuntimeError('llama-server log shows one or more GPU-offloaded layers')
            if 'initializing, n_slots =' not in log_text or 'CUDA' in log_text:
                raise RuntimeError('CPU-only server placement could not be confirmed from its log')
            summary = {'model': 'LiquidAI/LFM2.5-8B-A1B-GGUF@49c14831707011e64d70b2ebd8462ba08d608434',
                       'model_file_sha256': MODEL_SHA, 'model_bytes': MODEL_BYTES,
                       'runtime': str(args.runtime), 'runtime_cpu_only_flags': ['--device none', '--n-gpu-layers 0'],
                       'parallel_slots': args.parallel, 'max_new_tokens': MAX_NEW, 'top_n_probs': WIDTH,
                       'vocab_size': VOCAB, 'markers': markers, 'arm_timings': timings,
                       'full_vocab': full_stats, 'size_bytes': {}, 'tokens_by_arm': {}}
            for arm in ('bare', 'ultra'):
                pth = args.out / f'top{WIDTH}-{arm}.jsonl'
                think = []; answer = []; end_count = 0; token_total = 0; prompt_total = 0
                with pth.open(encoding='utf-8') as f:
                    for line in f:
                        row = json.loads(line)
                        token_total += row['generated_token_count']
                        prompt_total += 1
                        think.append(row['thinking_tokens'])
                        answer.append(row['answer_tokens'])
                        end_count += int(row['end_of_turn'])
                summary['tokens_by_arm'][arm] = token_total
                summary.setdefault('prompt_counts', {})[arm] = prompt_total
                summary['size_bytes'][pth.name] = pth.stat().st_size
                summary.setdefault('thinking_counts', {})[arm] = think
                summary.setdefault('answer_counts', {})[arm] = answer
                summary.setdefault('end_of_turn_counts', {})[arm] = end_count
            for path in args.out.iterdir():
                if path.is_file():
                    summary['size_bytes'][path.name] = path.stat().st_size
            summary['output_bytes_total'] = sum(summary['size_bytes'].values())
            with (args.out / 'summary.json').open('x', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, allow_nan=False)
            print(json.dumps({'result': str(args.out / 'summary.json'),
                              'output_bytes_total': summary['output_bytes_total']}, separators=(',', ':')))
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == '__main__':
    main()
