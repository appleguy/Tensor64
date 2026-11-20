#!/usr/bin/env python3
"""10 random decoded documents per slot -> SPOTCHECK.md. usage: spotcheck.py TOKENIZER.json CORPUS_DIR OUT.md slot [slot...]"""
import sys, random, numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1]); d = sys.argv[2]; out = open(sys.argv[3], "w")
rnd = random.Random(1996)
out.write("# Option B spot check: 10 random train documents per slot (decoded with the frozen tokenizer)\n\n")
for slot in sys.argv[4:]:
    a = np.memmap(f"{d}/train_{slot}.bin", dtype=np.uint16, mode="r")
    out.write(f"## {slot}\n\n")
    n = 0
    while n < 10:
        p = rnd.randrange(len(a) - 4096)
        w = np.asarray(a[p:p + 4096])
        b = np.nonzero(w == 0)[0]  # BOS positions
        if len(b) == 0: continue
        s = b[0]
        e = np.nonzero(w[s + 1:] == 1)[0]
        if len(e) == 0: continue
        ids = w[s + 1:s + 1 + e[0]].tolist()
        if 0 in ids: continue  # window started mid-doc after an earlier BOS artifact
        t = tok.decode(ids)
        n += 1
        out.write(f"### {slot} sample {n} ({len(ids)+2} tokens incl. BOS/EOS)\n\n```\n{t[:1500]}{' ...[cut for display]' if len(t) > 1500 else ''}\n```\n\n")
out.close()
