#!/usr/bin/env python3
"""Make train_t64cs_d640.py from ../patch_trainer.py's train_t64cs_retro.py: the raw-bin G2-B admission guard is lifted for
from-scratch runs too (D640 + mix-8K long run, b-913l.8); the live D512 trainer file is left untouched."""
import sys
src, dst = sys.argv[1:3]
s = open(src, encoding="utf-8").read()
a = 'and not replay_binding and args.init_from is None:  # retro run: raw-bin continuation sanctioned by lead'
assert s.count(a) == 1, a
s = s.replace(a, 'and not replay_binding and False:  # D640 run: raw-bin training (scratch or --init-from) sanctioned by lead')
open(dst, "w", encoding="utf-8").write(s)
