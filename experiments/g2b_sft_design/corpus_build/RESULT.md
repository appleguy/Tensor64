Incomplete: full corpus remains in progress (72/320 CC shard manifests complete; CC and Vault tokenizers live); global dedup, quality, decontam and final manifest/accounting remain.
Commit: 707bf1c0 adopts agreed schema fields `tok_counts`, `utf8_bytes`, `raw_sha256`, `teacher_scored`; per-shard receipts record D640 SHA 27ac228a… .
Test: `python -m pytest -q -p no:cacheprovider experiments/g2b_sft_design/corpus_build/test_tokenize_parquet.py` → 4 passed; `git diff --check` passed.
Schema: t64-tok-sonnet confirmed; D640 8K is the corpus count, and its later LFM3 8K count (id8 4918) reuses row pointers; global manifest header still pending.
Next-difficulty: 4.0 Finish full tokenization, then global exact/near/quality, decontam, manifest header/summary and retro share/replay accounting.
