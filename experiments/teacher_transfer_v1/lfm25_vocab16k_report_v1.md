# SCO-267: LFM2.5 Base 16K CPU tokenizer and row-map report

**Status:** CPU preparation is complete. The artifacts remain **UNCLEAN** and **NOT_TRAINED**. No full checkpoint was loaded and no model weights were written.

## Result

The builder derives one common 16,384-entry tokenizer from the train-ranked Global-mass candidate, keeps all 124 original LFM AddedTokens, retains the pinned ByteLevel pipeline, and emits one row map plus compatible 8B and 24B model/tokenizer configs. The raw candidate was selected using its predeclared train-role structural valid-target rate (91.4883% versus 88.1991% for merge-closed). The final special-preserving variant has not been re-scored; those candidate metrics must not be attributed to its final segmentation.

The raw candidate already includes two original added tokens (`<|endoftext|>` and `<|pad|>`). Keeping all 124 Base AddedTokens therefore requires **122 additional IDs**, which the builder reserves by evicting 122 ordinary candidate pieces. The total remains exactly 16,384 effective IDs.

PAD maps to `<|pad|>`, BOS to `<|startoftext|>`, configured EOS and chat-turn end/EOT to `<|im_end|>`, and turn start to `<|im_start|>`. `<|endoftext|>` remains separate. The target retains all 256 one-byte ByteLevel alphabet entries, keeps the model's `byte_fallback=false`, has no unknown token, and preserves `ignore_merges=true` semantics: exact vocabulary match first, ordered merges otherwise.

All 16,384 target rows copy a byte-identical source tokenizer row. The general fallback for a new target piece is a uniform mean of its source BPE-piece rows; the synthetic fixture proves this path, tied input/output weights, and logit width. The actual model matrix still needs to be transplanted and healed on the training lane. Updating only `vocab_size` would mislabel rows: source tokenizer ID 2 spells `ĊĊĊĊĊĊĊĊ`, while target ID 2 is `Ā`; PAD/BOS/EOS IDs also move.

At hidden size 2,048, the unique tied table is 262,144,000 parameters at 128,000 rows and 33,554,432 parameters at 16,384 rows, an 87.2% reduction. BF16 storage is 500 MiB to 64 MiB. Both model variants share the same tokenizer and row map; their tokenizer configs retain each source revision's distinct local-loading flags.

## Pinned input lineage

| Input | SHA-256 |
|---|---|
| Shared LFM2.5 Base tokenizer | `c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689` |
| Raw Global-mass 16K candidate | `30939f88de1a7560f66a41e444d3fbe1c39f335eedb85854a90c9aeb7bb5e8eb` |
| Raw merge-closed 16K comparison candidate | `4b23b78e0212212f729dfc88237c3e3acdc74c686ce7867b1707b363a8ba0a7d` |
| Train-only token counts | `1fffa879067d7d94d642c5d33e39361dbf43615df7d20f29973097e0ea046dfb` |
| Train ranking receipt | `2f5f12a0a54491722a06491a57ba616e9c56785e493fbe5fd1e74392506dbc2f` |
| Candidate host result | `adc0271d053d4ef7dd5ed9bb048fadca15eb33be7f7e8c9749c6200741f92451` |
| Train-membership receipt | `a0927c91cc72c7d3a636edcf10b8a6ee381cfd591d98db8e25ea42f2a80ddd8a` |

The pinned Base revisions are [LFM2.5-8B-A1B-Base at `52cbf00bba21d7b934ac033e34befb44ad558d89`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base/commit/52cbf00bba21d7b934ac033e34befb44ad558d89) and [LFM2.5-24B-A2B-Base at `9156f24f4a227a259b09011f4e0295aa8f57db01`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-Base/commit/9156f24f4a227a259b09011f4e0295aa8f57db01). Their tokenizer artifact is byte-identical at the hash above. Pinned source config hashes: 8B `95073c73f8c3e2ff746a562cf5953059859db53620ebfe6f575430f6567e5aa3`; 24B `01a93bd87e980b004824ac89aaf0af60768299ce382a3cf25de81dd9cc8289d5`. Both configs specify hidden size 2,048, model vocab 128,000, and tied word embeddings.

## Review follow-up: source IDs and the 16K mapping

The source IDs below come from the pinned Base tokenizer SHA-256 `c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689`. The target IDs are from the verified 16K tokenizer; configs use these remapped values, never the source IDs.

| Token | Base source ID | 16K target ID | Use |
|---|---:|---:|---|
| `<|pad|>` | 124893 | 1 | PAD |
| `<|startoftext|>` | 124894 | 16373 | BOS |
| `<|endoftext|>` | 124895 | 0 | Separate retained token |
| `<|fim_pre|>` | 124896 | 16374 | Added token |
| `<|fim_mid|>` | 124897 | 16375 | Added token |
| `<|fim_suf|>` | 124898 | 16376 | Added token |
| `<|im_start|>` | 124899 | 16377 | Turn start |
| `<|im_end|>` | 124900 | 16378 | EOS and turn-end/EOT alias |
| `<think>` | 124901 | 16379 | Added token |
| `</think>` | 124902 | 16380 | Added token |

Both 8B and 24B configs set `vocab_size=16384`, `pad_token_id=1`, `bos_token_id=16373`, and `eos_token_id=16378`; `<|startoftext|>` and `<|im_end|>` remain distinct. ID 124900 is source lineage only and is not used after resizing.

The review re-ran the package verifier: **PASS**. It confirmed 16,384 contiguous effective IDs, 124 added tokens, 16,384 exact tied-row mappings, and both manifest hashes. The token ID collision check and merge-closure check also pass.

## Private output artifacts

All generated outputs are under `/Volumes/NVM/Tensor64-Private/working/training_panel/lfm25_vocab16k_20261029/`.

| Artifact | SHA-256 |
|---|---|
| Common 16K tokenizer | `893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356` |
| 8B tokenizer config | `457bd78c55af820a759e15fe5618259edd96e0813bb1c936593e3cd5408917b2` |
| 24B tokenizer config | `779ba300749188e57e004650400e947254c95f6ccf9fc42cd272b88ab169af8e` |
| Tied row map, 16,384 rows | `35692c7a101198cea6707eaba3ca0c1defe56e66416be586f1e280bb575d01e3` |
| 8B target config / manifest | `234dc7754a7124a324ee880a3b37996368b30225ee5bc29d95154618e4dcf78f` / `a583b049c244d153a716ae0d8195080785b38d1abc5756639e45ca5bf8831c49` |
| 24B target config / manifest | `1259be12e6635201e3119225911b1ee31d2e11715895eb459a7c1635d0ebd242` / `be6e60db6b6d779fe911c63510f276802aa4f6707f2096b43d2ca008f21c07a4` |
| Runtime measurements | `6db72ff7016fb32bf85e3c91e4d67e214b5124217e7c25f6d62df60c162fa6b9` |
| Synthetic transplant fixture | `e297620152148b576a7fbe77917f7a9e24f1a53cacab6b99bb5deeaeb2492b06` |
| Build receipt / private report | `b6e94415af9b46a2e661d7eb169188b41a926bf6beeb44fc97df9af1fa5cdd25` / `c535fdfe484741b0341f4b333300859e62cf5512d6044bbfc5956383c27e8cd1` |

## CPU verification

`python3 -m unittest discover -s experiments/teacher_transfer_v1/tests -p 'test_lfm25_vocab16k_builder_v1.py' -v`: **5 tests passed**. `python3 experiments/teacher_transfer_v1/lfm25_vocab16k_builder_v1.py verify`: **PASS**, 16,384 contiguous IDs, 124 AddedTokens, 16,384 row-map entries, and both manifests verified. `py_compile` also passed.

Round-trip fixtures cover ordinary English, 1–3 digit grouping, UTF-8 text, and special tokens. The CPU reference encoder measured on macOS arm64 / Python 3.15.1 (1,000 repeats × 3 trials) produced these median byte rates:

| Fixture | Source 125K MB/s | Target 16K MB/s |
|---|---:|---:|
| Normal | 2.516 | 2.293 |
| Digits | 1.519 | 1.449 |
| UTF-8 | 1.039 | 2.495 |
| Special tokens | 5.315 | 4.471 |

These are timings for the pure-Python reference implementation, not the Rust tokenizer library, model inference, GPU, or N64 throughput; short fixtures are smoke measurements, not production comparisons.

## Data label and residuals

The source ranking covers 218,963 pinned train documents and 897,138,352 UTF-8 bytes. Keep this package **UNCLEAN**: 178 train and 4 validation General-root hits remain unmapped; 297 train and 2 Q16 selection lexical candidates were excluded without independent disposition; no semantic/source-family or SFT all-turn scan was done; Stage A and Stage B are selection/confirmation only and must never be cached for training. No lockbox data were used. The final special-preserving tokenizer still needs train-role re-scoring before its segmentation metrics are used.

## Handoff to SCO-266

Tensor64 Training owns any model transplant/healing and GPU work on [SCO-266](/SCO/issues/SCO-266). Start with the 8B tokenizer, `config_8b.json`, `tokenizer_config_8b.json`, `manifest_8b.json`, and shared row map. Re-score the final tokenizer on the authorized train-role panel before using those candidate metrics. Fresh WRX resource admission is required before a GPU job. The 24B package is compatibility metadata, not a launch instruction. No GPU admission was sought or inferred by this CPU task.

## Primary evidence and manual skills

- [Official 8B pinned model revision](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base/commit/52cbf00bba21d7b934ac033e34befb44ad558d89)
- [Official 24B pinned model revision](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-Base/commit/9156f24f4a227a259b09011f4e0295aa8f57db01)
- [Hugging Face Tokenizers upstream BPE implementation](https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/models/bpe/model.rs)
- [Builder](lfm25_vocab16k_builder_v1.py), [CPU tests](tests/test_lfm25_vocab16k_builder_v1.py), and [private output report](/Volumes/NVM/Tensor64-Private/working/training_panel/lfm25_vocab16k_20261029/REPORT.md)

Manually loaded skills: `n64-corpus-navigation`, `n64-platform-overview`, `n64-reference-research`, `n64-reference`, `n64-corpus-retrieval`, `tensor64-codesign`, `t64-ml-research`, `t64-training-knowledge`, `tensor64-branch-workflow`, and `paperclip`. Physical-console and hardware-measurement skills were not needed for this CPU-only task.

**LLM Wiki filing summary:** In the Tensor64 section, record that a CPU-verified tokenizer and tied-row map exist for one common LFM2.5 Base 16K vocabulary, with separate compatible 8B/24B configs. Note that retaining all 124 original added tokens uses 122 ordinary vocabulary slots, and the target configs remap PAD/BOS/EOS to 1/16373/16378. Link this report and the private output path. State that no model was trained, all evidence remains UNCLEAN, and SCO-266 must re-score the final tokenizer and obtain fresh resource admission before GPU work.

**Manual skills loaded for this review:** `tensor64-codesign`, `t64-ml-research`, `t64-training-knowledge`, `tensor64-branch-workflow`, and `paperclip`. N64 hardware, console, capture, and measurement skills were skipped because this review covered CPU tokenizer artifacts only.
