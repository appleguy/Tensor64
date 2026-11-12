#!/usr/bin/env python3
"""b-tox equivalence test: KD vs CE-only over continuation seeds. Usage: seed_equiv.py <seeds_dir> [sampler: t75|g [base_arm test_arm]] (default ce kd; reports test-base)
Band pre-set 2026-11-12: F1 diff +-0.03, EOS-rate diff +-0.05, loop-rate diff +-0.05 (paired CI must lie inside to call equivalence;
KD wins only if F1 lower CI > +0.03 and no EOS/loop regression; else UNRESOLVED; default keep CE)."""
import json, sys, glob, os
import numpy as np
d, smp = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 't75')
BASE_ARM, TEST_ARM = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ('ce', 'kd')  # test minus base
BAND = {'f1': 0.03, 'eos': 0.05, 'loop': 0.05}
def load(arm):
    runs = {}
    for p in sorted(glob.glob(f'{d}/panel-{arm}*{smp}')):
        s = os.path.basename(p)[len('panel-'+arm):-len(smp)]
        g = [json.loads(l) for l in open(p + '/generations.jsonl')]
        runs[s] = g
    return runs
ce, kd = load(BASE_ARM), load(TEST_ARM)
seeds = sorted(set(ce) & set(kd))
print('seeds paired:', seeds, 'sampler', smp)
if not seeds: sys.exit(0)
def metrics(g):
    f1 = np.array([r['f1'] if r['f1'] is not None else np.nan for r in g], float); eos = np.array([r['stop'] == 'eos' for r in g], float)
    loop = np.array([r['max_4gram'] >= 4 for r in g], float)  # proxy; see summary.json loop_rate for official
    return {'f1': f1, 'eos': eos, 'loop': loop}
rng = np.random.default_rng(0)
for m in ('f1', 'eos', 'loop'):
    # per-prompt diff averaged over seeds (prompts same order across runs)
    sg = -1.0 if m == 'loop' else 1.0  # loops: lower is better, report KD-better as positive
    diffs = sg * np.nanmean([metrics(kd[s])[m] - metrics(ce[s])[m] for s in seeds], axis=0)
    diffs = diffs[~np.isnan(diffs)]; n = len(diffs); mean = diffs.mean()
    boot = np.array([diffs[rng.integers(0, n, n)].mean() for _ in range(5000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    per_seed = [sg * float(np.nanmean(metrics(kd[s])[m] - metrics(ce[s])[m])) for s in seeds]
    b = BAND[m]
    verdict = 'EQUIVALENT' if (-b <= lo and hi <= b) else ('KD-BETTER' if lo > b else ('KD-WORSE' if hi < -b else 'UNRESOLVED'))
    print(f'{m} (+ = KD better): KD-CE mean {mean:+.4f} CI95 [{lo:+.4f},{hi:+.4f}] band +-{b} per-seed {np.round(per_seed,4).tolist()} -> {verdict}')
