#!/usr/bin/env python3
"""Prepare chat windows through a CPU llama-server and score them with the native backend.

The server must load the same model with --jinja and --n-gpu-layers 0. The native
executable loads it on the selected GPU. Decode time is a synchronized wall-time
proxy, not hardware GPU accounting. Student tokenizers must be provided explicitly.
"""
# CPU request packing (Mac Pro, 512 IDs, 10k iterations): 0.352s serial vs
# 0.0375s packed, 9.38x; this is not a model or end-to-end speedup.
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen

from nemotron_fullhead_bench import answer_prefixes, token_boundary


def api(base, key, path, data):
    req = Request(base.rstrip('/') + path, data=json.dumps(data).encode(),
                  headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    with urlopen(req, timeout=300) as response:
        return json.load(response)


def prepare(messages, template_check, call):
    if (len(messages) < 2 or len(messages) % 2 or
            [m['role'] for m in messages] != ['user', 'assistant'] * (len(messages)//2)):
        raise ValueError('expected alternating user and assistant messages')
    text = messages[-1]['content']
    if not text:
        raise ValueError('empty assistant answer')
    opts = {'chat_template_kwargs': {'enable_thinking': False}}
    prompt = call('/apply-template', dict(opts, messages=messages[:-1]))['prompt']
    full_opts = dict(opts, messages=messages)
    if template_check in ('mellum', 'qwen'):
        full_opts['add_generation_prompt'] = False
    full = call('/apply-template', full_opts)['prompt']

    def tokenize(s):
        return call('/tokenize', {'content': s, 'parse_special': True, 'add_special': False})['tokens']

    if template_check == 'nemotron':
        if not prompt.endswith('<think></think>'):
            raise ValueError('Nemotron thinking-off generation template not selected')
        eot = 11
    elif template_check == 'mellum':
        if not prompt.endswith('<|im_start|>assistant\n') or '<|im_start|>user\n' not in prompt:
            raise ValueError('Mellum instruct generation template not selected')
        # llama-server can prefill the final assistant, omitting its EOT.
        # Restore it only when the entire rendered message exactly matches the
        # checked generation prompt plus the requested answer.
        if full == prompt + text:
            full += '<|im_end|>'
        # The completed template adds a newline after EOT; do not score it.
        full = full.removesuffix('\n')
        if not full.endswith('<|im_end|>'):
            raise ValueError('Mellum assistant EOT missing')
        eot = 28
    elif template_check == 'qwen':
        if not prompt.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'):
            raise ValueError('Qwen thinking-off generation template not selected')
        # llama-server may treat the final assistant as a prefill and omit EOT.
        # Restore only the exact checked thinking-off prompt plus answer.
        if full == prompt + text:
            full += '<|im_end|>'
        full = full.removesuffix('\n')
        if not full.endswith('<|im_end|>'):
            raise ValueError('Qwen assistant EOT missing')
        eot_tokens = tokenize('<|im_end|>')
        if len(eot_tokens) != 1:
            raise ValueError('Qwen assistant EOT is not one token')
        eot = eot_tokens[0]
    else:
        raise ValueError('unknown template check')
    # Exclude EOT spellings: short answers can occur inside them.
    search_end = full.rfind('<|im_end|>') if template_check in ('mellum', 'qwen') else len(full)
    start_char = full.rfind(text, 0, search_end)
    if start_char < 0:
        raise ValueError('assistant text missing from template')
    tokens = tokenize(full)
    prefix = tokenize(full[:start_char])
    if not tokens or tokens[-1] != eot:
        if template_check in ('mellum', 'qwen'):
            raise ValueError('%s EOT token mismatch' % template_check.capitalize())
        tokens.append(eot)
    start = token_boundary(prefix, tokens)
    prefixes = answer_prefixes(tokens, start, eos=eot)
    return tokens, start, prefixes


def write_requests(path, windows):
    with open(path, 'wb') as f:
        f.write(b'T64RQ002' + struct.pack('<II', 2, len(windows)))
        for i, (tokens, start, prefixes) in enumerate(windows):
            name = str(i).encode()
            # Last target is predicted by the final input token, so omit the EOT itself.
            prompt = tokens[:start + len(prefixes) - 1]
            f.write(struct.pack('<III', len(name), len(prompt), len(prefixes)) + name)
            f.write(struct.pack('<%di' % len(prompt), *prompt))
            for j in range(len(prefixes)):
                pos = start + j
                f.write(struct.pack('<IIiI', pos - 1, j, tokens[pos], 0))


def byte_control_counts(path):
    doc = json.loads(Path(path).read_text(encoding='utf8'))
    vocab = doc['model']['vocab']
    if not isinstance(vocab, dict):
        raise ValueError('teacher tokenizer must have a byte-level vocab mapping')
    bs = list(range(ord('!'), ord('~')+1)) + list(range(161, 173)) + list(range(174, 256))
    glyphs = {chr(b) for b in bs} | {chr(256+i) for i in range(256-len(bs))}
    special = {x['id'] for x in doc.get('added_tokens', []) if x.get('special')}
    byte = sum(idx not in special and bool(token) and all(c in glyphs for c in token)
               for token, idx in vocab.items())
    return {'byte_tokens': byte, 'control_or_non_byte_tokens': len(vocab)-byte}


def run_native(command, env):
    """Capture JSON output while preserving diagnostics if the native process fails."""
    result = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        if result.stdout:
            print('native stdout:\n' + result.stdout, file=sys.stderr)
        if result.stderr:
            print('native stderr:\n' + result.stderr, file=sys.stderr)
        raise subprocess.CalledProcessError(result.returncode, command, result.stdout, result.stderr)
    return result.stdout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'input', 'native', 'out', 'teacher-tokenizer', 'p16-tokenizer', 'i12-tokenizer', 'c16-tokenizer'):
        p.add_argument('--'+arg, required=True)
    p.add_argument('--server', required=True, help='CPU-only llama-server URL using the same model')
    p.add_argument('--api-key', default='')
    p.add_argument('--gpu-index', type=int, required=True, choices=(0, 1))
    p.add_argument('--chat-template-check', choices=('nemotron', 'mellum', 'qwen'), required=True)
    p.add_argument('--threads', type=int, default=8)
    args = p.parse_args()
    from tokenizers import Tokenizer
    students = {name: Tokenizer.from_file(getattr(args, name.lower()+'_tokenizer')) for name in ('P16', 'I12', 'C16')}
    call = lambda path, body: api(args.server, args.api_key, path, body)
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding='utf8').splitlines() if line.strip()]
    windows = [prepare(row['messages'], args.chat_template_check, call) for row in rows]
    if not windows:
        raise ValueError('no windows')
    counts = {name: sum(len(tok.encode(row['messages'][-1]['content'], add_special_tokens=False).ids) for row in rows)
              for name, tok in students.items()}
    env = os.environ.copy(); env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'; env['CUDA_VISIBLE_DEVICES'] = str(args.gpu_index)
    with tempfile.TemporaryDirectory() as temp:
        request = Path(temp)/'requests.bin'; write_requests(request, windows)
        native_output = run_native([args.native, args.model, str(request), str(args.threads)], env)
    heads = [json.loads(line) for line in native_output.splitlines()]
    expected = sum(len(w[2]) for w in windows)
    if len(heads) != expected:
        raise ValueError('native output row count mismatch')
    seconds = sum(next(h['decode_seconds'] for h in heads if h['window'] == i) for i in range(len(windows)))
    # Native answer positions include EOT; student denominator is answer text tokens only.
    metrics = {name: {'student_tokens': count, 'native_tokens_per_student_token': expected/count,
                      'gpu_seconds_per_million_student_positions_wall_proxy': seconds*1e6/count}
               for name, count in counts.items() if count}
    if len(metrics) != 3:
        raise ValueError('one or more student tokenizers produced no answer tokens')
    out = {'heads': heads, 'windows': len(windows),
           'window_strata': [row.get('stratum') for row in rows], 'decode_seconds_wall_proxy': seconds,
           'teacher_vocab_mask': byte_control_counts(args.teacher_tokenizer), 'students': metrics}
    Path(args.out).write_text(json.dumps(out, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
