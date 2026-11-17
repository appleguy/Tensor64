Done: Go dedup (exact + near) and quality tools landed with measured numbers on 3 real shards (32,039 docs).

Commit: 23b17c62 (tools+tests; this file amended in a follow-up commit)  (branch lane/t64-corpus-dedup-20261116-2101)
Code: experiments/g2b_sft_design/corpus_build/dedup/  (`go build -o dedup .`; subcommands exact | near | tune | quality | merge)
Tests: `cd experiments/g2b_sft_design/corpus_build/dedup && go test ./...` -> ok (exact, shingle/minhash, near-from-parquet, quality rules, merge)

## End-to-end (subset_1_1, subset_4_2, subset_7_3; 10,718 + 10,610 + 10,711 rows)
Outputs on Vault: /Volumes/Vault/Tensor64/corpus-build-20261117/dedup/ (dedup_quality.jsonl = merged, keyed by doc_id with dedup_cluster, keep, drop_reason, quality_score)
- exact: 32,039 rows, 186 dropped (0.58%), all common_corpus -> common_corpus (exact_pairs.json).
- near: 31,853 docs, MinHash 128 perms, 5-word shingles, LSH 16 bands x 8 rows, sig-sim >= 0.8; 63 dropped (0.20%); 1,294 candidate pairs; signing 3,309 docs/s on the real shards (parallel across cores), LSH 0.1 s.
- params justification (`dedup tune`, exact-deduped docs, 3,233 true J>=0.8 pairs): 16x8 recall 99.8% with 82 low-J candidate pairs; 9x13 only 89.2%; 20x6 same recall, 503 false candidates. Tuning on raw manifests was inflated by exact dups, so redone on deduped docs.
- quality: 2,058 dropped of 32,039 (6.4%): short 1221, low_stopword 796, garble 84, digit 63, repeated_lines 37, non_ascii 29, symbol 9, boilerplate 3. Per-rule verdicts from 30 dropped + 30 kept samples: QUALITY_NOTES.md.
- merged: 29,944 kept, 2,095 dropped (reasons "+"-joined: exact_dup, near_dup, q_*).

Caveats: quality heuristics are English-oriented (Arabic docs are dropped); thresholds are flags. Near dedup holds all signatures in memory (fine at this scale; ~128 x 4 B per doc).

Next-difficulty: scale near dedup beyond memory (sharded LSH) and add script-aware quality rules before the multilingual D640 mix.
