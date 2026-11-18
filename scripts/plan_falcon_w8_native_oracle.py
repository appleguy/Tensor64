#!/usr/bin/env python3
"""Plan and validate a context-64 Falcon W8 native oracle. Never runs anything."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

from codesign.event_sim.falcon_w8_prefill import PROMPT_BYTES
from codesign.event_sim.falcon_w8_source_tick import BANK_SHA, SOURCE_REV, entries

ROWS = 32
CONTEXT = 64
NATIVE_SOURCES = (
    'benchmarks/n64/falcon_decoder.c', 'benchmarks/n64/falcon_w8_matrix.c',
    'benchmarks/n64/host_smol/main_falcon.c', 'benchmarks/n64/host_smol/n64_math.c',
)
PREFIXES = {
    'init': r'T64BENCH,SMOL_INIT,ctx=(\d+),max_prompt=(\d+),heap_used=\d+,rdram=8388608',
    'prompt': r'T64BENCH,SMOL_PROMPT,index=(\d+),tokens=(\d+),label=(.+)',
    'token': r'T64BENCH,SMOL_TOKEN,n=(\d+),id=(\d+),pos=(\d+),logit_milli=-?\d+,hex=[0-9a-fA-F]*',
    'row': r'T64BENCH,FALCON_TOKEN,n=(\d+),id=(\d+),logits_crc=([0-9a-fA-F]{8})',
    'text_done': r'T64BENCH,SMOL_TEXT_DONE,generated=(\d+),prompt_tokens=(\d+)',
    'run_done': r'T64BENCH,SMOL_RUN_DONE,1',
}


def plan(bank, prompt, cap):
    entries(bank)  # Byte-pins matrix layout as well as tokenizer/prompt table.
    off, count = struct.unpack_from('>II', bank, 72)
    if not 0 <= prompt < count or not 1 <= cap < 24:
        raise ValueError('only explicit bank prompts and caps below the max-prompt floor are supported')
    records = [off + j*PROMPT_BYTES for j in range(count)]
    lengths = [struct.unpack_from('>I', bank, p+48)[0] for p in records]
    n = min(cap, lengths[prompt])
    max_prompt = max(min(cap, v) for v in lengths)
    if max_prompt + ROWS > CONTEXT:
        raise ValueError('oracle would reach the context limit')
    rec = records[prompt]
    ids = struct.unpack_from(f'>{n}I', bank, rec+52)
    label = bank[rec:rec+48].split(b'\0', 1)[0].decode('ascii')
    defines = ('T64_NATIVE_FALCON', 'T64_FALCON_W8=1', 'T64_FALCON_TOKEN_CRC=1',
               'T64_FALCON_PIN_SLABS=0', f'T64_SMOL_MAX_NEW={ROWS}', f'T64_SMOL_MAX_CTX={CONTEXT}',
               f'T64_SMOL_PROMPT_TRUNC={cap}', f'T64_SMOL_PROMPT={prompt}')
    return {'scope': 'plan only; no build, no execution, no binary or ROM provenance inferred',
            'source_commit': SOURCE_REV, 'bank_sha256': BANK_SHA, 'qmax_expected': 2047,
            'context': CONTEXT, 'rows': ROWS, 'max_prompt': max_prompt, 'prompt_index': prompt,
            'prompt_cap': cap, 'prompt_ids': ids, 'prompt_label': label,
            'compiler_argv_template': ['cc', '-O2', '-fno-fast-math', '-ffp-contract=off',
                                       *('-D'+d for d in defines), '-Ibenchmarks/n64',
                                       *NATIVE_SOURCES, '-lm', '-o', 'NATIVE_OUTPUT']}


def verify(expected, log):
    if not log.endswith(b'\n'):
        raise ValueError('native stderr has a torn final line')
    result = {key: [] for key in PREFIXES}
    stems = {key: expr.split(',', 2)[:2] for key, expr in PREFIXES.items()}
    for j, line in enumerate(log.decode().splitlines()):
        if line.startswith('T64BENCH,SMOL_ERROR,'):
            raise ValueError('native decoder emitted an error')
        for key, expr in PREFIXES.items():
            if line.startswith(','.join(stems[key]) + ','):
                m = re.fullmatch(expr, line)
                if m is None:
                    raise ValueError(f'bad {key} line')
                result[key].append((j, m.groups()))
    for k in ('init', 'prompt', 'text_done', 'run_done'):
        if len(result[k]) != 1:
            raise ValueError(f'expected a single {k} marker')
    (ini, (ctx, mp)), (before, (sel, n, lbl)), (text, (count, nt)), (done, _) = (
        result[k][0] for k in ('init', 'prompt', 'text_done', 'run_done'))
    if (int(ctx), int(mp)) != (expected['context'], expected['max_prompt']):
        raise ValueError('native context/max-prompt mismatch; do not slice a different build')
    if (int(sel), int(n), lbl) != (expected['prompt_index'], len(expected['prompt_ids']), expected['prompt_label']):
        raise ValueError('native prompt mismatch')
    records = [(int(idx), int(tok), crc.lower()) for _, (idx, tok, crc) in result['row']]
    if (not ini < before < text < done or int(count) != ROWS or nt != n
            or any(not before < j < text for j, _ in result['row'])
            or [r[0] for r in records] != list(range(ROWS)) or any(not 0 <= r[1] < 32768 for r in records)):
        raise ValueError('incomplete, misordered or out-of-range native rows')
    tokens = result['token']
    if (len(tokens) != ROWS or any(not before < ti < ri < text
            or tuple(map(int, values)) != (idx, tid, int(n)+idx)
            for (ti, values), (ri, _), (idx, tid, _) in zip(tokens, result['row'], records))):
        raise ValueError('native sampler token IDs/positions disagree with CRC rows')
    return ''.join(f'{i} {tok} {crc}\n' for i, tok, crc in records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bank', type=Path)
    ap.add_argument('--prompt', type=int, default=1)
    ap.add_argument('--cap', type=int, default=1)
    ap.add_argument('--check-stderr', type=Path)
    args = ap.parse_args()
    try:
        result = plan(args.bank.read_bytes(), args.prompt, args.cap)
        if args.check_stderr is not None:
            data = args.check_stderr.read_bytes()
            oracle = verify(result, data)
            result.update(stderr_sha256=hashlib.sha256(data).hexdigest(), oracle=oracle,
                          oracle_sha256=hashlib.sha256(oracle.encode('ascii')).hexdigest())
        print(json.dumps(result, indent=2, sort_keys=True))
    except (OSError, ValueError) as exc:
        print(f'No native oracle: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
