#!/usr/bin/env python3
"""Build and run the scalar W8 Falcon decoder with N64 math on the host."""
import argparse
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN = re.compile(r'T64BENCH,FALCON_TOKEN,n=(\d+),id=(\d+),logits_crc=([0-9a-fA-F]{8})')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bank', type=Path)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--prompt', type=int, default=1)
    ap.add_argument('--prompt-trunc', type=int, default=1)
    args = ap.parse_args()
    if not 1 <= args.tokens <= 128 or not 0 <= args.prompt < 4 or not 1 <= args.prompt_trunc <= 64:
        ap.error('tokens 1..128, prompt 0..3, prompt-trunc 1..64 required')
    bank, out = args.bank.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / 'native_falcon_w8', out / 'native.stdout', out / 'native.stderr', out / f'expected_{args.tokens}.txt']
    if any(p.exists() for p in paths):
        raise FileExistsError('output already exists; select a new directory')
    binary, stdout, stderr, expected = paths
    cmd = ['cc', '-O2', '-fno-fast-math', '-ffp-contract=off', '-DT64_NATIVE_FALCON',
           '-DT64_FALCON_W8=1', '-DT64_FALCON_TOKEN_CRC=1', '-DT64_FALCON_PIN_SLABS=0',
           f'-DT64_SMOL_MAX_NEW={args.tokens}', f'-DT64_SMOL_MAX_CTX={args.tokens + 64}',
           f'-DT64_SMOL_PROMPT_TRUNC={args.prompt_trunc}', f'-DT64_SMOL_PROMPT={args.prompt}',
           '-Ibenchmarks/n64', 'benchmarks/n64/falcon_decoder.c', 'benchmarks/n64/falcon_w8_matrix.c',
           'benchmarks/n64/host_smol/main_falcon.c', 'benchmarks/n64/host_smol/n64_math.c', '-lm', '-o', str(binary)]
    subprocess.run(cmd, cwd=ROOT, check=True, timeout=300)
    with stdout.open('x') as out_file, stderr.open('x') as err_file:
        run = subprocess.run([str(binary)], cwd=ROOT, env=dict(os.environ, T64_PACK=str(bank)),
                             stdout=out_file, stderr=err_file, timeout=7200, check=False)
    log = stdout.read_text(encoding='utf-8') + stderr.read_text(encoding='utf-8')
    rows = [(int(n), int(token), crc.lower()) for n, token, crc in TOKEN.findall(log)]
    if run.returncode or 'T64BENCH,SMOL_RUN_DONE,1' not in log or len(rows) != args.tokens or [r[0] for r in rows] != list(range(args.tokens)):
        raise RuntimeError(f'host run rc={run.returncode}, emitted {len(rows)}/{args.tokens}; see {stderr}')
    expected.write_text(''.join(f'{n} {token} {crc}\n' for n, token, crc in rows), encoding='utf-8')
    print(f'PASS native W8: {len(rows)} tokens: {expected}')


if __name__ == '__main__':
    main()
