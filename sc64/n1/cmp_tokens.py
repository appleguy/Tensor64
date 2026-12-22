#!/usr/bin/env python3
"""cmp_tokens.py EXPECT.txt CONSOLE.log: next token and logit checksum of every console token against the host; fails unless every host token is there"""
import re, sys
def T(p): return {(int(f[1]), int(f[2])): (f[3], f[4]) for f in (l.split() for l in open(p, errors='replace')) if f[:1] == ['T'] and len(f) > 4}
h, c = T(sys.argv[1]), T(sys.argv[2]); bad = sorted(k for k in c if c[k] != h.get(k))
print(len(c), 'console tokens of', len(h), '; exact', len(c) - len(bad), '; first wrong', [(k, 'host', h.get(k), 'console', c[k]) for k in bad[:3]]); sys.exit(bool(bad) or not h or len(c) < len(h))
