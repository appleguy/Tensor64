#!/usr/bin/env python3
"""gen_expect.py SRCDIR IMAGEDIR VOCAB_H OUTPREFIX   host references for the two self-test ROMs: OUTPREFIX-demo.txt (demotest), -samp.txt and -soak.txt.
SRCDIR has n1.h, sampler.h, host_sample.c. Runs and sampler settings mirror demo.c (pick, good_seed, and the SAMPTEST table). Generated tokens only."""
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
src, image, vocab, out = sys.argv[1:]
prompts = [(t, [int(x) for x in ids.split(',') if x], int(skip)) for t, ids, skip in re.findall(r'\{"((?:[^"\\]|\\.)*)",\d+,\{([\d,]+)\},(\d+)\}', open(vocab).read())]
assert prompts, 'no prompts in ' + vocab
exe = os.path.join(tempfile.mkdtemp(), 'host_sample')
subprocess.run(['cc', '-O3', '-std=gnu11', '-ffp-contract=off', *os.environ.get('HOST_CFLAGS', '').split(), '-I', src, '-I', image, os.path.join(src, 'host_sample.c'), '-lm', '-o', exe], check=True)
# as in demo.c: an answer ends with its line. FACTS=make_facts.py's file: the N1_FACTS demo, the k-th question after fact k ("<fact ids> newline <prompt ids>")
off, txt = ([int(x) for x in re.search(rf'{n}\[\d+\] = \{{([\d,]+)\}}', open(vocab).read())[1].split(',')] for n in ('vocab_off', 'vocab_txt'))
stop = ','.join(str(i) for i in range(len(off) - 1) if 10 in txt[off[i]:off[i + 1]])
facts = [[int(x) for x in l.split('\t')[0].split()] for l in open(os.environ['FACTS'])] if os.environ.get('FACTS') else []
asks = [q for q, p in enumerate(prompts) if p[0].startswith('Question')]
asked = os.environ.get('ASKED') == '1'      # an N1_ASK build: demotest types its questions, so their cards count as searched ones (demo.c's N1_FACT_BIAS)
think = '-DN1_THINK' in os.environ.get('HOST_CFLAGS', '').split()      # the references of a demo built with -DN1_THINK
def run(run_id, q, style, seed, rows=False, typed=False):
    text, ids, _ = prompts[q]; env = dict(os.environ); env.pop('N1_STOP', None); env.pop('N1_NF', None); env.pop('N1_THINK', None); env.pop('ROWLOG', None); env.pop('N1_BIAS', None); nf = []
    if think and text.startswith('Question'): env['N1_THINK'] = '1'
    if rows and os.environ.get('ROWDIR'): env['ROWLOG'] = os.path.join(os.environ['ROWDIR'], f'{run_id}.rows')       # the demo test's card rows, for the emulator ROM
    if text.startswith('Question'):
        env['N1_STOP'] = stop
        if q in asks[:len(facts)]:
            f = facts[asks.index(q)]; ids = f + [199] + ids; env['N1_NF'] = str(len(f)); nf = [f'NF {run_id}']      # NF: a run after a card has no stored-state line
            if typed: env['N1_BIAS'] = '0.5'
    s = (0, 1, 1, 40, 0) if not style else (0.3, 1.2, 0.9, 40, seed) if text.startswith('Question') else (0.7, 1.2, 0.9, 40, seed)
    r = subprocess.run([exe, image, *map(str, s), '128', *map(str, ids)], capture_output=True, text=True, check=True, env=env)
    return nf + [f'T {run_id} {line[2:]}' for line in r.stdout.splitlines() if line.startswith('T ')]
def runs(jobs):                                   # host runs in parallel, lines kept in order
    with ThreadPoolExecutor(int(os.environ.get('T64_JOBS', 2))) as ex: return [l for lines in ex.map(lambda j: run(*j), jobs) for l in lines]
def good_seed(q, s):
    while prompts[q][2] >> s & 1: s = s % 10 + 1
    return s
demo = runs([(q + 1, q, 1, good_seed(q, 1), True, asked) for q in range(len(prompts))])
samp = runs([(k + 1, q, 1, seed) for k, (q, seed) in enumerate([(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (3, 2), (5, 1)])])
soak = runs([(k + 1, k // 10, 1, k % 10 + 1) for k in range(len(prompts) * 10) if not prompts[k // 10][2] >> (k % 10 + 1) & 1]) if os.environ.get('T64_SOAK') else []   # soak1..3.z64; long, so only on request
for name, lines in (('demo', demo), ('samp', samp), *([('soak', soak)] if soak else [])):
    open(f'{out}-{name}.txt', 'w').write('\n'.join(lines) + '\n')
    print(name, len(lines))
