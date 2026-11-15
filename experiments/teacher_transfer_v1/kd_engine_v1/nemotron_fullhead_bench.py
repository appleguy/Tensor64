#!/usr/bin/env python3
"""One-shot llama-server teacher-native heads on screened training conversations.

Adapted from tokenizer_lab_v1/gpu1_mellum_fullhead_v2.py. The measured rate is
HTTP full-head throughput, not a batched native scorer or student-token rate.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
from urllib.request import Request, urlopen
from urllib.error import URLError

GPU_UUID = 'GPU-2032d9d2-0a99-8395-db50-f6351549c1e2'
MODEL_SHA = 'c7be5d2ca9700a0e02de1a6707bbcdda3b38b7721caef7ac05bf9dda158aa270'
WIDTH = 131072
EOT = 11
PORT = 19672


def audit_head(doc, width=WIDTH):
    rows = doc.get('completion_probabilities', doc.get('probs'))
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError('expected one next-token probability row')
    top = rows[0].get('top_logprobs', rows[0].get('top_probs'))
    if not isinstance(top, list) or not top:
        raise ValueError('no probability entries')
    seen = set(); values = []
    for item in top:
        idx, lp = item.get('id'), item.get('logprob')
        if type(idx) is not int or not 0 <= idx < width or idx in seen:
            raise ValueError('invalid or repeated teacher token id')
        if lp is None:
            lp = -math.inf
        if type(lp) not in (int, float) or math.isnan(lp) or lp > 1e-5:
            raise ValueError('invalid log probability')
        seen.add(idx); values.append(math.exp(lp))
    mass = math.fsum(values)
    if mass <= 0 or mass != mass:
        raise ValueError('invalid captured probability mass')
    return len(seen), mass


def gpu_processes():
    out = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader,nounits'], text=True)
    return [int(parts[1]) for line in out.splitlines()
            if len(parts := [v.strip() for v in line.split(',')]) == 2 and parts[0] == GPU_UUID]


def memory():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used',
                                   '--format=csv,noheader,nounits'], text=True)
    for line in out.splitlines():
        a = [v.strip() for v in line.split(',')]
        if a[0] == GPU_UUID:
            return int(a[1])
    raise RuntimeError('leased GPU UUID missing')


def api(path, key, body=None, timeout=90):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    headers = {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}
    req = Request('http://127.0.0.1:%d%s' % (PORT, path), data=data, headers=headers)
    with urlopen(req, timeout=timeout) as r:
        raw = r.read(100 * 1024 * 1024 + 1)
    if len(raw) > 100 * 1024 * 1024:
        raise ValueError('response exceeds 100 MiB')
    return json.loads(raw)


def token_boundary(prompt_ids, full_ids, max_merged=1):
    """Find the target-start token, allowing BPE to merge trailing whitespace."""
    if not prompt_ids or not full_ids:
        raise ValueError('empty template token sequence')
    common = 0
    while common < min(len(prompt_ids), len(full_ids)) and prompt_ids[common] == full_ids[common]:
        common += 1
    if common < len(prompt_ids) - max_merged:
        raise ValueError('template prefix diverges before answer boundary')
    if common >= len(full_ids):
        raise ValueError('no answer token after template prefix')
    return common


def answer_prefixes(tokens, answer_start, eos=EOT):
    """Return next-token contexts for answer pieces and the final assistant stop."""
    if type(answer_start) is not int or not 0 < answer_start < len(tokens):
        raise ValueError('invalid token-aligned assistant answer boundary')
    try:
        end = tokens.index(eos, answer_start)
    except ValueError as exc:
        raise ValueError('assistant end-of-turn token absent') from exc
    if end == answer_start:
        raise ValueError('empty assistant answer')
    return [tokens[:i] for i in range(answer_start, end + 1)]


def main():
    global GPU_UUID
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--runtime', required=True, type=Path)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--student-tokenizer', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--gpu-uuid', default=GPU_UUID)
    p.add_argument('--gpu-name', default='RTX 4090')
    args = p.parse_args()
    GPU_UUID = args.gpu_uuid
    from tokenizers import Tokenizer
    student = Tokenizer.from_file(str(args.student_tokenizer))
    if gpu_processes() or memory() > 512:
        raise RuntimeError('GPU0 is not idle')
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1', PORT)) == 0:
            raise RuntimeError('benchmark port already in use')
    args.out.mkdir(parents=True, exist_ok=False)
    key = secrets.token_urlsafe(32)
    (args.out / 'key.txt').write_text(key + '\n', encoding='utf8')
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = GPU_UUID
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['GGML_CUDA_ENABLE_UNIFIED_MEMORY'] = '0'
    env['PATH'] = str(args.runtime) + os.pathsep + env['PATH']
    cmd = [str(args.runtime / 'llama-server.exe'), '--model', str(args.model),
           '--offline', '--host', '127.0.0.1', '--port', str(PORT), '--api-key-file', str(args.out / 'key.txt'),
           '--no-webui', '--device', 'CUDA0', '--main-gpu', '0', '--split-mode', 'none',
           '--fit', 'off', '--n-gpu-layers', '99', '--n-cpu-moe', '0',
           '--ctx-size', '512', '--parallel', '1', '--batch-size', '128',
           '--ubatch-size', '128', '--no-warmup', '--jinja']
    started = time.monotonic(); child = None
    try:
        with (args.out / 'server.out').open('xb') as out, (args.out / 'server.err').open('xb') as err:
            child = subprocess.Popen(cmd, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
            while True:
                if child.poll() is not None:
                    raise RuntimeError('server exited: %s' % child.returncode)
                if time.monotonic() - started > 240:
                    raise TimeoutError('server startup timed out')
                try:
                    if api('/health', key, timeout=2).get('status') == 'ok':
                        break
                except (URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(.5)
            startup = time.monotonic() - started
            masses = []; counts = []; peak = memory(); windows = 0; targets = 0
            score_seconds = 0.0; skipped = 0; bad_heads = 0
            with args.input.open(encoding='utf8') as inp, (args.out / 'progress.jsonl').open('x', encoding='utf8') as progress:
                for line in inp:
                    row = json.loads(line); messages = row['messages']
                    if len(messages) != 2 or [m['role'] for m in messages] != ['user', 'assistant']:
                        continue
                    # Preserve only complete real conversations fitting one student-token window.
                    length = sum(len(student.encode(m['content'], add_special_tokens=False).ids) for m in messages) + 4
                    if length > 256:
                        continue
                    opts = {'chat_template_kwargs': {'enable_thinking': False}}
                    prompt = api('/apply-template', key, dict(opts, messages=messages[:1]))['prompt']
                    if not prompt.endswith('<think></think>'):
                        raise RuntimeError('Nemotron thinking-off generation template not selected')
                    full = api('/apply-template', key, dict(opts, messages=messages))['prompt']
                    answer_text = messages[1]['content']
                    answer_char = full.rfind(answer_text)
                    if answer_char < 0:
                        skipped += 1
                        continue
                    def tokenize(s):
                        return api('/tokenize', key, {'content': s, 'parse_special': True, 'add_special': False})['tokens']
                    all_ids = tokenize(full)
                    prefix_ids = tokenize(full[:answer_char])
                    # The open assistant template intentionally omits EOS. Include the native final stop target.
                    if not all_ids or all_ids[-1] != EOT:
                        all_ids.append(EOT)
                    try:
                        answer_start = token_boundary(prefix_ids, all_ids)
                        prefixes = answer_prefixes(all_ids, answer_start)
                    except ValueError:
                        skipped += 1
                        continue
                    if len(prefixes[-1]) >= 512:
                        skipped += 1
                        continue
                    if set(gpu_processes()) - {child.pid}:
                        raise RuntimeError('foreign compute process entered GPU0')
                    t = time.monotonic(); local = []
                    wc, bad = [], False
                    for prefix in prefixes:
                        response = api('/completion', key, {'prompt': prefix, 'n_predict': 1,
                            'n_probs': WIDTH, 'temperature': -1.0, 'samplers': ['temperature'],
                            'top_k': 0, 'top_p': 1.0, 'min_p': 0.0,
                            'post_sampling_probs': False, 'cache_prompt': True, 'stream': False})
                        try:
                            count, mass = audit_head(response)
                        except ValueError:
                            bad = True; break
                        wc.append(count); local.append(mass)
                    if bad:
                        skipped += 1; bad_heads += 1
                        continue
                    counts += wc; masses += local
                    elapsed = time.monotonic() - t
                    score_seconds += elapsed; targets += len(prefixes); windows += 1
                    peak = max(peak, memory())
                    progress.write(json.dumps({'window': windows, 'targets': len(prefixes),
                        'score_seconds': elapsed, 'mass_min': min(local), 'mass_max': max(local), 'peak_mib': peak}) + '\n'); progress.flush()
                    if windows >= 200:
                        break
            if windows < 200:
                raise RuntimeError('only %d valid windows, skipped %d' % (windows, skipped))
            result = {'gpu': GPU_UUID, 'gpu_name': args.gpu_name, 'model_sha256': MODEL_SHA,
                      'startup_seconds': startup, 'targets': targets, 'windows': windows,
                      'score_seconds': score_seconds, 'heads_per_second': targets / score_seconds,
                      'gpu_seconds_per_head_wall_proxy': score_seconds / targets,
                      'vram_peak_mib_sampled': peak, 'captured_mass_mean': math.fsum(masses)/len(masses),
                      'captured_mass_min': min(masses), 'captured_mass_max': max(masses), 'windows_skipped_bad_head': bad_heads, 'heads_mass_over_1.001': sum(m > 1.001 for m in masses), 'head_counts_min': min(counts),
                      'head_counts_max': max(counts), 'head_width': WIDTH,
                      'projection': 'requires eligible assistant-token and EOS counts; not supplied',
                      'note': 'serial HTTP per teacher head; screened SFT complete conversations, not replayed G2-B windows; full rendered template token IDs used for boundary alignment'}
            with (args.out / 'result.json').open('x', encoding='utf8') as f:
                json.dump(result, f, indent=2, allow_nan=False)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()


if __name__ == '__main__':
    main()
