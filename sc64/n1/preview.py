#!/usr/bin/env python3
"""preview.py SRCDIR IMAGEDIR TOKENIZER PROMPTS.jsonl OUT.md [SEEDS]: the Varied text the demo will show for every built-in prompt
and seed, from the C decoder on the host (same seed, same text as the console). Sampler settings are demo.c's (stories 0.7, prompts starting Question 0.3)."""
import json, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from tokenizers import Tokenizer
src, image, tokj, prompts, out = sys.argv[1:6]
seeds = int(sys.argv[6]) if len(sys.argv) > 6 else 10
tok = Tokenizer.from_file(tokj).compile()
NL = ','.join(str(i) for s, i in json.load(open(tokj))['model']['vocab'].items() if '\u010a' in s)   # pieces holding a newline
P = [json.loads(line)['prompt'] for line in open(prompts)]
exe = os.path.join(tempfile.mkdtemp(), 'host_sample')
subprocess.run(['cc', '-O3', '-std=gnu11', '-ffp-contract=off', '-I', src, '-I', image, os.path.join(src, 'host_sample.c'), '-lm', '-o', exe], check=True)
def run(job):
    text, seed = job
    ids = tok.encode(text).ids
    env = dict(os.environ, N1_STOP=NL if text.startswith('Question') else '')   # an answer ends with its line, as in demo.c
    r = subprocess.run([exe, image, '0.3' if text.startswith('Question') else '0.7', '1.2', '0.9', '40', str(seed), '128', *map(str, ids)], capture_output=True, text=True, check=True, env=env)
    gen = [int(line.split()[2]) for line in r.stdout.splitlines() if line.startswith('T ')]
    words = tok.decode([t for t in gen if t]).strip()
    w = words.lower().split(); grams = [tuple(w[i:i+4]) for i in range(len(w) - 3)]
    repeat = 1 - len(set(grams)) / len(grams) if grams else 0.0
    return text, seed, len(gen), repeat, words
with ThreadPoolExecutor(int(os.environ.get('T64_JOBS', 2))) as ex:
    rows = list(ex.map(run, [(t, s) for t in P for s in range(1, seeds + 1)]))
with open(out, 'w') as f:
    for t in P:
        mine = [r for r in rows if r[0] == t]
        f.write(f'## {t}\nrepeated 4-word runs, mean over seeds: {sum(r[3] for r in mine) / len(mine):.0%}\n\n')
        for _, seed, n, repeat, words in mine:
            f.write(f'- seed {seed} ({n} tokens, repeats {repeat:.0%}): {" ".join(words.split())}\n')
        f.write('\n')
        print(f'{sum(r[3] for r in mine) / len(mine):5.0%}  {t}')
