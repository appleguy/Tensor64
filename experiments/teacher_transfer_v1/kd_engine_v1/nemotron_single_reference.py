#!/usr/bin/env python3
"""Score chat-answer prefixes independently using the native scorer."""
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


def single_requests(windows):
    for tokens, start, prefixes in windows:
        for j, prefix in enumerate(prefixes):
            yield tokens[:start+j+1], start+j, [prefix]


def main():
    p = argparse.ArgumentParser()
    for name in ('server-exe', 'native', 'model', 'input', 'out'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--port', type=int, default=19693)
    p.add_argument('--chat-template-check', choices=('nemotron', 'mellum', 'qwen'), default='nemotron')
    args = p.parse_args()
    env = os.environ.copy()
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['CUDA_VISIBLE_DEVICES'] = '1'
    env['PATH'] = str(Path(args.server_exe).parent) + os.pathsep + env['PATH']
    base = 'http://127.0.0.1:%d' % args.port
    cmd = [args.server_exe, '--model', args.model, '--host', '127.0.0.1', '--port', str(args.port),
           '--device', 'CUDA0', '--n-gpu-layers', '99', '--split-mode', 'none', '--fit', 'off',
           '--ctx-size', '512', '--batch-size', '512', '--ubatch-size', '512', '--parallel', '1', '--jinja']
    if args.chat_template_check == 'mellum': cmd.append('--no-prefill-assistant')
    server = subprocess.Popen(cmd, env=env)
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
        rows = [json.loads(x) for x in Path(args.input).read_text(encoding='utf8').splitlines() if x.strip()]
        if not rows: raise ValueError('empty input')
        windows = []
        for i, row in enumerate(rows):
            try: windows.append(prepare(row['messages'], args.chat_template_check, call))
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
            subprocess.run([args.native, args.model, str(req), '8'], env=env, stdout=f, check=True)
        with raw.open(encoding='utf8') as source, out.open('x', encoding='utf8') as dest:
            dest.write('{"mode":"single_prefix_cache_off","input":' + json.dumps(args.input) + ',"windows":[')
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
