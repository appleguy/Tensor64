#!/usr/bin/env python3
"""Score chat-answer prefixes independently on a selected GPU or CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen
from batched_teacher_scorer import api, prepare, token_boundary, write_requests


def single_requests(windows):
    for tokens, start, prefixes in windows:
        for j, prefix in enumerate(prefixes):
            yield tokens[:start+j+1], start+j, [prefix]


def answer_only(window):
    tokens, start, prefixes = window
    prefixes = prefixes[:-1]  # omit the assistant EOT, not part of answer bytes
    if not prefixes: raise ValueError('answer has no token targets')
    return tokens, start, prefixes


def prepare_generic(messages, call):
    """Prepare answer targets from the model's own template without fixed token IDs."""
    if (len(messages) < 2 or len(messages) % 2 or
            [m['role'] for m in messages] != ['user', 'assistant'] * (len(messages)//2)):
        raise ValueError('expected alternating user and assistant messages')
    text = messages[-1]['content']
    if not text:
        raise ValueError('empty assistant answer')
    opts = {'chat_template_kwargs': {'enable_thinking': False}}
    prompt = call('/apply-template', dict(opts, messages=messages[:-1], add_generation_prompt=True))['prompt']
    full = call('/apply-template', dict(opts, messages=messages, add_generation_prompt=False))['prompt']
    if not full.startswith(prompt):
        raise ValueError('full template does not start with the thinking-off generation prompt')
    # Search only the assistant continuation: short answers can also occur in
    # trailing control-token spellings such as <|end_of_text|>.
    start_char = full.find(text, len(prompt))
    if start_char < len(prompt):
        raise ValueError('assistant answer missing after generation prompt')

    def tokenize(s):
        return call('/tokenize', {'content': s, 'parse_special': True, 'add_special': False})['tokens']

    tokens = tokenize(full)
    start = token_boundary(tokenize(full[:start_char]), tokens)
    answer_end = tokenize(full[:start_char + len(text)])
    try:
        end = token_boundary(answer_end, tokens)
    except ValueError as exc:
        # Some templates encode no assistant stop token after the answer. In
        # that case the answer's token prefix is the complete rendered input.
        if str(exc) == 'no answer token after template prefix' and answer_end == tokens:
            end = len(tokens)
        else:
            raise
    if end <= start:
        raise ValueError('empty token-aligned assistant answer')
    # Keep one trailing-prefix sentinel; answer_only drops it, excluding all turn-stop tokens.
    return tokens, start, [tokens[:i] for i in range(start, end + 1)]


def runtime_env(args):
    env = os.environ.copy()
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if args.cpu:
        env['CUDA_VISIBLE_DEVICES'] = '-1'
        env['GGML_CUDA_VISIBLE_DEVICES'] = '-1'
        env['T64_GGML_BACKEND_DIR'] = str(Path(args.cpu_backend_dir))
    else:
        env['CUDA_VISIBLE_DEVICES'] = str(args.gpu_index)
    env['PATH'] = str(Path(args.server_exe).parent) + os.pathsep + env['PATH']
    return env


def server_command(args):
    cmd = [args.server_exe, '--model', args.model, '--host', '127.0.0.1', '--port', str(args.port)]
    if args.cpu:
        cmd += ['--device', 'none', '--n-gpu-layers', '0', '--threads', str(args.threads),
                '--threads-batch', str(args.threads)]
    else:
        cmd += ['--device', 'CUDA0', '--n-gpu-layers', '99']
    cmd += ['--split-mode', 'none', '--fit', 'off', '--ctx-size', '512',
            '--batch-size', '512', '--ubatch-size', '512', '--parallel', '1', '--jinja']
    if args.chat_template_check == 'mellum': cmd.append('--no-prefill-assistant')
    return cmd


def native_command(args, request_path):
    cmd = [args.native, args.model, str(request_path), str(args.threads if args.cpu else 8)]
    if args.cpu: cmd.append('--cpu')
    return cmd


def main():
    p = argparse.ArgumentParser()
    for name in ('server-exe', 'native', 'model', 'input', 'out'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--answer-panel', action='store_true', help='score frozen E3 answer panel, excluding EOT')
    p.add_argument('--port', type=int, default=19693)
    p.add_argument('--chat-template-check', choices=('nemotron', 'mellum', 'qwen', 'generic'), default='nemotron')
    p.add_argument('--gpu-index', type=int, choices=(0, 1), default=1)
    p.add_argument('--cpu', action='store_true', help='run template server and native scoring on CPU only')
    p.add_argument('--threads', type=int, default=4, help='CPU thread count when --cpu is set')
    p.add_argument('--cpu-backend-dir', help='directory containing only the approved CPU ggml backend DLL')
    args = p.parse_args()
    if args.threads < 1: p.error('--threads must be positive')
    if args.cpu and not args.cpu_backend_dir: p.error('--cpu requires --cpu-backend-dir')
    env = runtime_env(args)
    base = 'http://127.0.0.1:%d' % args.port
    server = subprocess.Popen(server_command(args), env=env)
    try:
        for _ in range(480):
            if server.poll() is not None: raise RuntimeError('template server exited')
            try:
                with urlopen(base+'/health', timeout=2) as r:
                    if json.load(r).get('status') == 'ok': break
            except (OSError, URLError): pass
            time.sleep(.5)
        else: raise TimeoutError('template server startup')
        first_prompt = True
        def call(path, body):
            nonlocal first_prompt
            response = api(base, '', path, body)
            if first_prompt and path == '/apply-template':
                print('first generation prompt: ' + repr(response['prompt']), flush=True)
                first_prompt = False
            return response
        data = Path(args.input).read_bytes()
        if args.answer_panel and hashlib.sha256(data).hexdigest() != '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1':
            raise ValueError('answer panel SHA mismatch')
        rows = [json.loads(x) for x in data.decode('utf8').splitlines() if x.strip()]
        if args.answer_panel:
            if len(rows) != 391: raise ValueError('answer panel row count mismatch')
            rows = [dict(row, messages=[{'role': 'user', 'content': row['prompt']},
                                       {'role': 'assistant', 'content': row['answer']}]) for row in rows]
        if not rows: raise ValueError('empty input')
        windows = []
        for i, row in enumerate(rows):
            try:
                if args.answer_panel:
                    answer = row['answer']
                    if not isinstance(answer, str) or not answer or answer != answer.strip():
                        raise ValueError('empty or whitespace-trimmed answer')
                    plain = call('/tokenize', {'content': answer, 'parse_special': False, 'add_special': False})['tokens']
                    special = call('/tokenize', {'content': answer, 'parse_special': True, 'add_special': False})['tokens']
                    if plain != special: raise ValueError('answer contains special control tokens')
                if args.chat_template_check == 'generic':
                    tokens, start, prefixes = prepare_generic(row['messages'], call)
                else:
                    tokens, start, prefixes = prepare(row['messages'], args.chat_template_check, call)
                window = (tokens, start, prefixes)
                windows.append(answer_only(window) if args.answer_panel else window)
            except (ValueError, KeyError) as exc: raise ValueError('input window %d: %s' % (i, exc)) from exc
    finally:
        server.terminate()
        try: server.wait(timeout=30)
        except subprocess.TimeoutExpired: server.kill(); server.wait()
    singles = list(single_requests(windows))
    print('prepared %d windows, %d independent positions' % (len(windows), len(singles)), flush=True)
    out = Path(args.out)
    if out.exists(): raise FileExistsError(out)
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp)/'requests.bin'
        raw = Path(tmp)/'native.jsonl'
        write_requests(req, singles)
        with raw.open('w', encoding='utf8') as f:
            subprocess.run(native_command(args, req), env=env, stdout=f, check=True)
        with raw.open(encoding='utf8') as source, out.open('x', encoding='utf8') as dest:
            dest.write('{"mode":"single_prefix_cache_off","targets":' + json.dumps('answer_only' if args.answer_panel else 'answer_and_eot') + ',"input":' + json.dumps(args.input) + ',"windows":[')
            n = 0
            for wi, (tokens, start, prefixes) in enumerate(windows):
                if wi: dest.write(',')
                dest.write('{"window":%d,"answer_start":%d,"stratum":%s,"heads":[' % (wi, start, json.dumps(rows[wi].get('stratum'))))
                for j in range(len(prefixes)):
                    line = source.readline()
                    if not line: raise ValueError('native output truncated')
                    head = json.loads(line)
                    if (head['window'], head['position'], head['token_id']) != (n, 0, tokens[start+j]):
                        raise ValueError('native output alignment mismatch at %d' % n)
                    head['window'], head['position'] = wi, j
                    if j: dest.write(',')
                    json.dump(head, dest, allow_nan=False, separators=(',', ':'))
                    n += 1
                dest.write(']}')
            if source.readline(): raise ValueError('unexpected extra native output')
            dest.write('],"positions":%d}' % n)
    print('wrote %d positions to %s' % (n, out), flush=True)


if __name__ == '__main__': main()
