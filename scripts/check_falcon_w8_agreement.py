#!/usr/bin/env python3
"""Compare first greedy token on five cached quant-sweep prompts (CPU only)."""
import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKEN = re.compile(r'T64BENCH,FALCON_TOKEN,n=0,id=(\d+),logits_crc=([0-9a-fA-F]{8})')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bank', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--prompts', type=Path, required=True, help='PC study JSONL')
    ap.add_argument('--study', type=Path, required=True, help='w8_g32_exact.gens.jsonl')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    prompts = [json.loads(line) for line in args.prompts.read_text().splitlines()][:5]
    study = {r['i']: r for r in (json.loads(line) for line in args.study.read_text().splitlines())}
    results = []
    with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as temp:
        d = Path(temp)
        bank = d / 'bank.bin'
        shutil.copyfile(args.bank, bank)
        binary = d / 'falcon_w8'
        cmd = ['cc', '-O2', '-fno-fast-math', '-ffp-contract=off', '-DT64_NATIVE_FALCON',
               '-DT64_FALCON_W8=1', '-DT64_FALCON_TOKEN_CRC=1', '-DT64_FALCON_PIN_SLABS=0',
               '-DT64_SMOL_MAX_NEW=1', '-DT64_SMOL_MAX_CTX=64', '-DT64_SMOL_PROMPT_TRUNC=64',
               '-DT64_SMOL_PROMPT=0', '-Ibenchmarks/n64', 'benchmarks/n64/falcon_decoder.c',
               'benchmarks/n64/falcon_w8_matrix.c', 'benchmarks/n64/host_smol/main_falcon.c',
               'benchmarks/n64/host_smol/n64_math.c', '-lm', '-o', str(binary)]
        subprocess.run(cmd, cwd=ROOT, check=True, timeout=300)
        with bank.open('r+b') as f:
            header = f.read(256)
            if header[:8] != b'T64FHW01':
                raise ValueError('not a Falcon W8 bank')
            prompt_off = struct.unpack_from('>I', header, 72)[0]
            for item in prompts:
                ids = tok.apply_chat_template([{'role': 'user', 'content': item['prompt']}],
                                              add_generation_prompt=True, tokenize=True, return_dict=True)['input_ids']
                if not 1 <= len(ids) <= 63:
                    raise ValueError('prompt does not fit context')
                label = item['prompt'].encode()[:47].ljust(48, b'\0')
                f.seek(prompt_off)
                f.write(label + struct.pack('>I', len(ids)) + struct.pack('>64I', *(ids + [0] * (64 - len(ids)))))
                f.flush()
                run = subprocess.run([str(binary)], cwd=ROOT, env=dict(os.environ, T64_PACK=str(bank)),
                                     capture_output=True, text=True, timeout=1200, check=True)
                match = TOKEN.search(run.stdout + run.stderr)
                if not match:
                    raise RuntimeError(f"missing output for prompt {item['i']}")
                actual = int(match.group(1))
                expected = study[item['i']]['gen_ids'][0]
                results.append({'i': item['i'], 'prompt': item['prompt'], 'prompt_tokens': len(ids),
                                'host_id': actual, 'study_id': expected, 'match': actual == expected})
                print(f"prompt={item['i']} host={actual} study={expected}", flush=True)
    count = sum(row['match'] for row in results)
    doc = {'scope': 'first greedy token for each of five full PC-study prompts',
           'study': str(args.study), 'matches': count, 'total': len(results), 'rows': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
    print(f'agreement={count}/{len(results)}')


if __name__ == '__main__':
    main()
