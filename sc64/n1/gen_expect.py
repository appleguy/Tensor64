#!/usr/bin/env python3
"""gen_expect.py SRCDIR IMAGEDIR VOCAB_H OUTPREFIX   host references for the two self-test ROMs: OUTPREFIX-greedy.txt and -samp.txt.
SRCDIR has n1.h, sampler.h, host_sample.c. Runs and sampler settings mirror demo.c (pick, and the SAMPTEST table). Generated tokens only."""
import os, re, subprocess, sys, tempfile
src, image, vocab, out = sys.argv[1:]
prompts = [(t, [int(x) for x in ids.split(',') if x]) for t, ids in re.findall(r'\{"((?:[^"\\]|\\.)*)",\d+,\{([\d,]+)\}', open(vocab).read())]
assert prompts, 'no prompts in ' + vocab
exe = os.path.join(tempfile.mkdtemp(), 'host_sample')
subprocess.run(['cc', '-O3', '-std=gnu11', '-ffp-contract=off', '-I', src, '-I', image, os.path.join(src, 'host_sample.c'), '-lm', '-o', exe], check=True)
def run(run_id, q, style, seed):
    text, ids = prompts[q]
    s = (0, 1, 1, 40, 0) if not style else (1, 1.2, 1, 1, 0) if text.startswith('Question') else (0.7, 1.2, 0.9, 40, seed)
    r = subprocess.run([exe, image, *map(str, s), '128', *map(str, ids)], capture_output=True, text=True, check=True)
    return [f'T {run_id} {line[2:]}' for line in r.stdout.splitlines() if line.startswith('T ')]
greedy = [l for q in range(len(prompts)) for l in run(q + 1, q, 0, 0)]
samp = [l for k, (q, seed) in enumerate([(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (3, 2)]) for l in run(k + 1, q, 1, seed)]
for name, lines in (('greedy', greedy), ('samp', samp)):
    open(f'{out}-{name}.txt', 'w').write('\n'.join(lines) + '\n')
    print(name, len(lines))
