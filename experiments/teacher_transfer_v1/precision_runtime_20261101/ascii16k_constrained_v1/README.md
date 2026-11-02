# Tensor64 ASCII-constrained 16K tokenizer experiments (WRX80)

2026-11-01, CPU structural evidence, **HOST / UNCLEAN; no model training or inference**.

## Inputs and executed location

- WRX80 local CPU, Python `E:\\z-build\\venv-teacher-bakeoff\\Scripts\\python.exe`, Hugging Face tokenizers 0.23.3.
- Private source: `F:\\Tensor64-TeacherEval\\TOKENIZER_COMPARISON_ASCII_20261101\\ascii_only_train_role_713.jsonl`; SHA256 `d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00`.
- Exactly **713 strictly ASCII train-role excerpts**: 567 design, 146 diagnostic. The 146 are *not* source-family-disjoint held-out data.
- Frozen Ultra tokenizers, all four original teacher families, checkpoints and source IDs are unchanged. The Qwen3.6/Groot/Qwen3.8 ordinary tokenizer is one source family.
- Reproduce `run.py` then `corpus_bpe.py` using the shared NVM drive on WRX80. Existing output filenames are write-once: deliberately choose a fresh experiment version to rerun; never overwrite original artifacts.
- Private tokenizer outputs and aggregate receipts reside in `F:\\Tensor64-TeacherEval\\TOKENIZER_COMPARISON_ASCII_20261101\\ASCII_16K_CANDIDATES_V1`. This Git directory contains scripts and aggregate conclusions only.

## Candidate construction and safety

Four teacher-merge subsequences retain 16,126 reachable merge results with strictly ASCII raw bytes, all 256 ByteLevel base bytes, EOS0, PAD1, full 16,384 vocabulary width, source pretokenization and `ignore_merges` flag. Source NFC normalization is stripped for Qwen/Groot and Ling to retain lossless UTF-8 on decomposed Unicode. Thus ordinary teacher normalization equivalence is claimed on the tested ASCII cohort only. All candidates passed 713/713 exact original text round trips and Unicode byte-level fixtures, no learned high-byte pieces or control-ID collisions, merge dependency closure and serialized-model readback. The strict original teacher merge-prefix scoring theorem **does not apply**.

A fifth candidate used a fresh Hugging Face ByteLevel BPE trained **only** on the 567 design documents, with the identical 16K vocabulary/ASCII/pad/EOS constraints. Its 146 diagnostic records were not included in BPE fitting. The corpus candidate passed the same round-trip and structural tests. No existing Ultra head was remapped.

**Receipt-source erratum:** `run.py` v1's *diagnostic-only metadata* key `last_source_merge_rank_scanned` double-counts dependency skips. Do not use that key as evidence of source merge rank. The independently verified `first_forbidden_merge_rank` (10/28/91/117), retained 16,126 merges, bytes, candidate SHA and tokenization metrics are unaffected. Preserve v1 as the exact executed source; correct the rank counter in a future version rather than rewriting the immutable receipts.

## Matched results, teacher-native C_s and compression

| 16K student tokenizer | Own-teacher C_s, all 713 | Bytes per student token, all 713 |
| --- | ---: | ---: |
| Frozen Ultra | Nemotron 91.78%; LFM 90.37%; Qwen 90.17%; Ling 89.71% | **4.3653** |
| ASCII-pruned Nemotron | 78.88% | 3.7678 |
| ASCII-pruned LFM2.5 | 82.44% | 3.9796 |
| ASCII-pruned Qwen/Groot | 84.09% | 3.9750 |
| ASCII-pruned Ling | 87.46% | 4.1638 |

Every teacher-pruned student has worse compression and worse own-teacher C_s than frozen Ultra, measured on identical source/role data.

| Teacher for corpus-trained BPE | C_s delta vs Ultra on 567 design | C_s delta vs Ultra on 146 diagnostic |
| --- | ---: | ---: |
| Nemotron | +0.92 pp | **-7.07 pp**; paired bootstrap 95% [-7.57, -6.59] |
| LFM2.5 | +2.44 pp | **-5.22 pp**; [-5.81, -4.64] |
| Qwen/Groot | +3.62 pp | **-4.74 pp**; [-5.25, -4.20] |
| Ling | +4.06 pp | **-4.24 pp**; [-4.76, -3.72] |

Corpus BPE bytes/token: design **4.7611** vs Ultra **4.3605**; diagnostic **4.2262** vs Ultra **4.3842**. This is in-domain diagnostic overfit. All-713 aggregate improvements on some teachers conceal the diagnostic regression and should **not** justify promotion or retraining.

## Immutable evidence hashes

- Four-teacher report `COMPARISON_ASCII16K_V1.json`: `4ad2193e03150d0478f23e4c98a76a97e7706c50927ebc0d1417853659bcdea0`
- Corpus BPE report `CORPUS_BPE_ASCII16K_COMPARISON_V1.json`: `9571a80cb2aa81164a78b944763292fd3aaf3043f29a1cd37c7af3ecac62ce93`
- Candidate tokenizers: Nemotron `bffa60bb38efac6ba8a789dfaf40f0cad1900f930f9aa08d3ebc8c57bfaa6624`; LFM `ed6a472eb316dbbd75efd29ebe7cb26ec073be95c1650291e86d0ae4ff53edbe`; Qwen/Groot `42a78f1795270e86fb532e8930b4bcd95ca2f3c3a1771c48543902c062bb281c`; Ling `6b00cdeac146976354ded86955a02bf2ca70d39474c7d4dc6f16db0b63dc940a`; Corpus BPE `eb9ed365e9a60e59d30e6b4156fe2c0af3cbbb1bac8fbc8cd0959912262fe028`.
- Read-only `inspect_results.py` verified the original output hashes, corpus SHA, four candidate hashes and 713/567/146 count consistency; result `READBACK_OK`.

## Disposition and next tests

**Keep original Ultra16K. No new student-training admission** based on these results. An additional read-only WRX metadata screen established that the derived 713-row file has **only `text`, `diagnostic_split`, and `source_role` fields**, with **no lineage/family identifier** for constructing a source-family-disjoint test. Private metadata screen receipt `SOURCE_FAMILY_SCREEN_V1.json` SHA `814fd3ba1067fb4b1bfdf2c871c9dce399d28c66e920ac5f31a07686958aced5`. Do not infer disjointness from the hash partition. To test alternate tokenizers meaningfully, rejoin upstream source-lineage receipts without exporting private rows; collect a larger clean English-only design corpus and a source-family-disjoint, sealed evaluation set; optimize multi-teacher overlap and validate full-logit scoring economics, then preregister at most two challengers. This is CPU-only topology/metric evidence, not KD superiority, student language quality, or physical N64 speed.

At the observed live WRX snapshot, GPU0 was physically occupied by DeepSeek despite a stale lease row, GPU1 RTX4090 UUID `GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9` was physically idle and lease-free, and GPU2 RTX3090 UUID `GPU-67dee5f9-d668-a5de-60c4-44fc348051f3` was fully occupied under the Hy-Memory lease. Any actual future GPU1 run requires fresh admitted CAS lease, full headroom checks and a source-qualified reason; GPU0/GPU2 remain protected. Current student quality evaluation SCO-339 is blocked behind packed numerical ABI SCO-340. Preserve all source and outputs through at least November 30, 2026.
