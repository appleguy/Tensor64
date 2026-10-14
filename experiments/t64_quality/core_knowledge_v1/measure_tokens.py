#!/usr/bin/env python3
"""Tokens/topic with the frozen 8K tokenizer (experiments/t64_quality/tokenizer.json, sha 1e2fcb26...)."""
import json, sys, statistics as st
from tokenizers import Tokenizer
tok = Tokenizer.from_file("experiments/t64_quality/tokenizer.json")
ns = []
for l in open(sys.argv[1]):
    r = json.loads(l); p = r["parsed"]
    text = "\n\n".join(filter(None, [p.get("EXPLANATION"), "\n".join(f"Q: {x['q']}\nA: {x['a']}" for x in p["QA_PAIRS"]), p.get("RETELL_SIMPLE"), p.get("RETELL_ADVANCED")]))
    ns.append(len(tok.encode(text).ids))
print(json.dumps({"n": len(ns), "mean": st.mean(ns), "median": st.median(ns), "min": min(ns), "max": max(ns), "total": sum(ns)}))
