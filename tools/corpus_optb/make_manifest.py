#!/usr/bin/env python3
"""MANIFEST.md in the format of flux:~/t64/fresh/bins/MANIFEST.md plus fit columns. usage: make_manifest.py CORPUS_DIR slot:contents [...]"""
import sys, json
d = sys.argv[1]
rows = []
for a in sys.argv[2:]:
    slot, contents = a.split("::", 1)
    s = json.load(open(f"{d}/stats_{slot}.json"))
    f = s["fit_whole_doc_incl_bos_eos"]
    rows.append(f"| {slot} | {contents} | {s['train_tokens']:,} | {s['train_docs']:,} | {s['val_tokens']:,} / {s['val_docs']:,} | {s['median_doc_tokens']} / {s['mean_doc_tokens']} / {s['p90_doc_tokens']} | {f['128']['docs_pct']}% / {f['512']['docs_pct']}% / {f['2048']['docs_pct']}% | {f['512']['tokens_pct']}% |")
print("""# Option B corpus for D640 run2 (tensor64 lane t64-optionb-corpus, 2026-11-19)
Owner rule: English only, no code, no math. Filter: tools/corpus_optb (document filter identical to fresh-run-20261119/filter/main.go, plus English stopword check, persona/refusal screen, eval decontamination, exact + MinHash dedup). Tokenizer: frozen 8K (BOS 0, EOS 1); every document is [BOS] + text + [EOS]; every 1000th document (after a seeded shuffle) goes to val.
| slot (trainer name) | real contents | train tokens | docs | val tokens / docs | median / mean / p90 tokens per doc | docs fit whole at 128 / 512 / 2048 | train tokens from docs fitting 512 |
|---|---|---:|---:|---|---|---|---|""")
print("\n".join(rows))
print("\nChecks: byte size = 2 x token count for every shipped train and val file (asserted by assemble_slot.py); no rehash. Per-component token counts are in stats_<slot>.json.")
