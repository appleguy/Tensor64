Incomplete: CC worker is live (122/320 old-format shard manifests); Vault old-format counts cover 4 shards/source; v3 re-tokenization, global dedup/quality/decontam and final mix remain.
Commits: baee04f0 completes approved fit schema; c0bf8d52 retokenizes current P2 with raw-SHA join and parquet row pointers.
Test: `python -m pytest -q -p no:cacheprovider experiments/g2b_sft_design/corpus_build/test_tokenize_parquet.py` → 5 passed; P2 171,929 rows / 208,193,621 D640 tokens; log `/Volumes/NVM/Tensor64-Private/working/corpus-build-20261117/logs/current_mix_p2_hashjoin_20261117.log`.
Schema: t64-tok-sonnet approved; D640 SHA 27ac228a primary; LFM3 id8 4918 later on row pointers; final global manifest/header and source summary pending.
Next-difficulty: 4.0 Re-tokenize CC/Vault to approved schema, then global exact/near/quality, decontam and retro share/replay accounting.
