#!/usr/bin/env python3
"""gen_expect.py SRCDIR IMAGEDIR VOCAB_H OUTPREFIX   host references for the two self-test ROMs: OUTPREFIX-demo.txt (demotest), -samp.txt and -soak.txt.
SRCDIR has n1.h, sampler.h, host_sample.c. Runs and sampler settings mirror demo.c (pick, good_seed, and the SAMPTEST table). Generated tokens only."""
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
src, image, vocab, out = sys.argv[1:]
prompts = [(t, [int(x) for x in ids.split(',') if x], int(skip)) for t, ids, skip in re.findall(r'\{"((?:[^"\\]|\\.)*)",\d+,\{([\d,]+)\},(\d+)\}', open(vocab).read())]
assert prompts, 'no prompts in ' + vocab
exe = os.path.join(tempfile.mkdtemp(), 'host_sample')
subprocess.run(['cc', '-O3', '-std=gnu11', '-ffp-contract=off', '-I', src, '-I', image, os.path.join(src, 'host_sample.c'), '-lm', '-o', exe], check=True)
def run(run_id, q, style, seed):
    text, ids, _ = prompts[q]
    s = (0, 1, 1, 40, 0) if not style else (0.3, 1.2, 0.9, 40, seed) if text.startswith('Question') else (0.7, 1.2, 0.9, 40, seed)
    r = subprocess.run([exe, image, *map(str, s), '128', *map(str, ids)], capture_output=True, text=True, check=True)
    return [f'T {run_id} {line[2:]}' for line in r.stdout.splitlines() if line.startswith('T ')]
def runs(jobs):                                   # host runs in parallel, lines kept in order
    with ThreadPoolExecutor(int(os.environ.get('T64_JOBS', 2))) as ex: return [l for lines in ex.map(lambda j: run(*j), jobs) for l in lines]
def good_seed(q, s):
    while prompts[q][2] >> s & 1: s = s % 10 + 1
    return s
demo = runs([(q + 1, q, 1, good_seed(q, 1)) for q in range(len(prompts))])
samp = runs([(k + 1, q, 1, seed) for k, (q, seed) in enumerate([(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (3, 2), (5, 1)])])
soak = runs([(k + 1, k // 10, 1, k % 10 + 1) for k in range(len(prompts) * 10) if not prompts[k // 10][2] >> (k % 10 + 1) & 1]) if os.environ.get('T64_SOAK') else []   # soak1..3.z64; long, so only on request
for name, lines in (('demo', demo), ('samp', samp), *([('soak', soak)] if soak else [])):
    open(f'{out}-{name}.txt', 'w').write('\n'.join(lines) + '\n')
    print(name, len(lines))
