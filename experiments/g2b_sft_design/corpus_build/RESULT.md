Incomplete: full build remains in progress (122/320 CC manifests complete; CC tokenizer active); Vault candidate pass and current-mix P2 schema-v3 tokenization are staged; dedup/quality/decontam remain.
Commits: baee04f0 completes approved fit schema; c0bf8d52 joins current P2 text/provenance by raw SHA and emits parquet row pointers.
Test: `python -m pytest -q -p no:cacheprovider experiments/g2b_sft_design/corpus_build/test_tokenize_parquet.py` → 5 passed; P2 job verified 171,929 rows / 208,193,621 D640 tokens.
Schema: t64-tok-sonnet approved; D640 SHA 27ac228a primary; LFM3 8K id8 4918 later on row pointers; final global manifest/header and summary pending.
Next-difficulty: 4.0 Re-tokenize complete sources to approved schema, then global exact/near/quality, decontam and retro share/replay accounting.
