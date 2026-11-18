#!/usr/bin/env python3
"""Build the existing native Falcon decoder and emit indexed token/logit-CRC oracle rows."""
import argparse
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN = re.compile(r'T64BENCH,FALCON_TOKEN,n=(\d+),id=(\d+),logits_crc=([0-9a-fA-F]{8})')
LAYER = re.compile(r'T64BENCH,FALCON_LAYER_CRC,token=(\d+),layer=(\d+),op=(\w+),crc=([0-9a-fA-F]{8})')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pack', type=Path)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--tokens', type=int, choices=(2, 32, 128), default=128)
    args = ap.parse_args()
    pack, out = args.pack.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    binary = out / 'native_falcon_oracle'
    cmd = [
        'cc', '-O2', '-fno-fast-math', '-ffp-contract=off', '-DT64_NATIVE_FALCON',
        '-DT64_FALCON_TOKEN_CRC=1', '-DT64_FALCON_LAYER_CRC=1',
        f'-DT64_SMOL_MAX_NEW={args.tokens}', '-DT64_SMOL_MAX_CTX=160',
        '-DT64_SMOL_PROMPT_TRUNC=1', '-DT64_SMOL_PROMPT=1',
        '-Ibenchmarks/n64', 'benchmarks/n64/falcon_decoder.c',
        'benchmarks/n64/host_smol/main_falcon.c',
        'benchmarks/n64/host_smol/n64_math.c', '-lm', '-o', str(binary),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True, timeout=300)
    env = dict(os.environ, T64_PACK=str(pack))
    run = subprocess.run([str(binary)], cwd=ROOT, env=env, capture_output=True,
                         text=True, timeout=3600, check=False)
    (out / 'native.stdout').write_text(run.stdout, encoding='utf-8')
    (out / 'native.stderr').write_text(run.stderr, encoding='utf-8')
    log = run.stdout + run.stderr
    if run.returncode or 'T64BENCH,SMOL_RUN_DONE,1' not in log:
        raise RuntimeError(f'native Falcon failed (rc={run.returncode}); see {out}/native.stderr')
    rows = [(int(n), int(token), crc.lower()) for n, token, crc in TOKEN.findall(log)]
    if len(rows) != args.tokens or [row[0] for row in rows] != list(range(args.tokens)):
        raise RuntimeError(f'native oracle emitted {len(rows)} indexed rows, expected {args.tokens}')
    oracle = out / f'expected_{args.tokens}.txt'
    oracle.write_text(''.join(f'{n} {token} {crc}\n' for n, token, crc in rows), encoding='utf-8')
    layer_rows = LAYER.findall(log)
    if len(layer_rows) != min(args.tokens, 3) * 24 * 4:
        raise RuntimeError(f'incomplete layer CRC trace: {len(layer_rows)} rows')
    (out / 'layer_crc.txt').write_text(
        ''.join(f'{n} {layer} {op} {crc.lower()}\n' for n, layer, op, crc in layer_rows), encoding='utf-8')
    print(f'PASS native Falcon oracle tokens={len(rows)} file={oracle}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
