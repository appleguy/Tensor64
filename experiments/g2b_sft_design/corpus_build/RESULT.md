Incomplete: full corpus remains in progress (84/320 CC shard manifests complete; CC and Vault tokenizers active); global dedup, quality, decontam and final manifest/accounting remain.
Commits: 707bf1c0, baee04f0 implement the approved fit row schema; shard receipts record D640 tokenizer SHA 27ac228a… .
Test: `python -m pytest -q -p no:cacheprovider experiments/g2b_sft_design/corpus_build/test_tokenize_parquet.py` → 4 passed; `git diff --check` passed.
Schema: t64-tok-sonnet approved; D640 8K primary, LFM3 8K id8 4918 later on row pointers; approved optional fields and normalization version are included; global header pending.
Next-difficulty: 4.0 Finish full tokenization, then global exact/near/quality, decontam, manifest header/summary and retro share/replay accounting.
