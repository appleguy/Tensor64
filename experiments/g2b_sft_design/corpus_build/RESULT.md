Incomplete: full corpus is still processing (72/320 CC shard manifests complete; tokenizers active); global exact/near/quality, decontam13, audited manifest and mix recommendation remain.
Commit: 23fa6b2f validates the frozen tokenizer SHA 27ac228a… in every corpus tokenizer entry point.
Test: `python -m pytest -q -p no:cacheprovider experiments/g2b_sft_design/corpus_build/test_tokenize_parquet.py` → 3 passed; `git diff --check` passed.
Schema: proposed per-document fields sent to t64-tok-sonnet; agreement pending.
Next-difficulty: 4.0 Full-corpus tokenization, provenance eligibility, global dedup/quality, decontam, and final source/retro accounting remain.
