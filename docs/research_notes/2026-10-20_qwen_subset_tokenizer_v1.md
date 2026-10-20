# Qwen-subset ("pruned-Qwen") tokenizer measurement + Qwen3.8 tokenizer check (2026-10-20, Sonnet medium)

Task: `2026-10-20_sonnet_task_qwen_subset_tokenizer_v1.md` (from `t64-codesign`). Labels: MEASURED-LOCAL = Mac CPU, this session, tokenization only (no model inference, no training); REPORTED = HF API/model card. Code: `experiments/teacher_transfer_v1/{pruned_qwen_tokenizer,measure_pruned_qwen}.py`, 4 new tests (`tests/test_pruned_qwen_tokenizer.py`; 27/27 in that dir pass). Artifacts (private, not in Git): `/Volumes/NVM/Tensor64-Private/working/teacher_transfer_v1/qsub/` (tokenizer jsons, `measure_v1.json`, train sample, token frequencies) and `.../qwen38/` (configs + tokenizers only).

## 1. Answer to the owner's overlap question (the decision number)

**Full overlap (every token a Qwen token, Qwen's own merge order and pre-tokenizer, 8,192 slots) costs 3.4% bytes/token on FineWeb-Edu and 6.8% on wikitext vs our frozen 8K** (3.744 vs 3.874; 3.395 vs 3.641). It buys 100% exact teacher tokens (0 expanded vs ~2% of emitted tokens / 387 vocab entries today). The cost is recovered by a larger vocab: **12,288 matches ours (+2.8% FineWeb, +0.07% wikitext), 16,384 is +6.7% / +5.0% better than ours.** At fixed 8,192 the price is real but small; its larger sequence (+3.5% / +7.2% tokens) is the same factor as the bytes/token loss. Whether the +387 exactness is worth it depends on how much the ~2% expanded tokens hurt teacher transfer, which is NOT measured here (no model inference).

Why it costs tokens: our tokenizer is trained on our mix with its own merge order (a mix of FineWeb + TinyStories + instruct); pruned-Qwen picks the most frequent Qwen tokens on FineWeb-Edu only (4,000 docs) and must also carry Qwen-merge parents (595 parent tokens that our 7,803 Qwen-valid tokens would need are not in our vocab), so some slots go to parents rather than useful words. A pruned-Qwen built from the full G1 mix (incl. TinyStories/instruct) would likely recover part of the gap; not done.

## 2. Setup (MEASURED-LOCAL)

- **Train sample**: FineWeb-Edu `sample/10BT` rows 60000-63999 (G1 train range; 4,000 docs) read by row-group range from the HF parquet (`datasets` is broken by a scipy dlopen error in this env). Row indexing verified: row 52000 equals the first doc of Stage 0's `fineweb_edu_eval_v1`. Locked-eval docs: none touched (eval rows 52000-52399 are outside 60000+). **Mix caveat: FineWeb-Edu only**, no TinyStories/instruct (I could not reproduce the G1 mix sampler offline and the task said "G1 train split sample (same sample policy as Stage 0)").
- **Val**: `fineweb_edu_eval_v1` (400 docs, 1,918,118 B) and `wikitext103_test_v1` (62 docs, 1,287,656 B), the Stage 0 sets. **The fixed val windows (`val_rescore_v1` seed 1996 n1024) are NOT available on the Mac** (G1 shards live on WRX80); not measured. The "G1 validation documents" are FineWeb rows 50000+; the eval set is rows 52000-52399 of that range, so these are held-out from the 60000+ sample.
- **Construction** (`pruned_qwen_tokenizer.py`): rank Qwen3.5 tokens by frequency in the sample's canonical Qwen encoding; greedily add each token with its missing merge-parent chain (lowest-rank producing merge) while it fits; all 256 byte tokens kept; leftover room filled by lowest Qwen ids; merges = Qwen's merge list restricted to merges with left, right and result all kept, in Qwen order; NFC normalizer, Qwen pre-tokenizer regex, ByteLevel post-processor/decoder copied. Specials at ids 0,1 = `<|endoftext|>`, `<|pad|>` as in ours, so V counts them (8,190 / 12,286 / 16,382 BPE tokens). Vocab ids are in Qwen-id order after the specials.
- **ours-patched**: strict "keep all 7,803 Qwen-valid tokens of ours, refill 387 slots" is **infeasible**: their Qwen parent chains need 595 extra tokens, more than the 387 freed slots. So `ours_patched_8192` is the ID-preserving variant: the pruned-Qwen 8K selection, with every selected token that is also in our vocab keeping our id (6,151 keep their id; 1,652 of our Qwen tokens drop out; 2,039 new tokens take the other ids). Its segmentation equals pruned-Qwen 8K exactly (same vocab and merges), so every number below is identical; it exists only so existing id-indexed assets partially line up. Honest assessment: only 75% of the ids stay put, so little of any trained embedding/model would carry over.

## 3. Results (MEASURED-LOCAL)

Bytes/token = original UTF-8 bytes / tokens (Stage 0 convention; NFC does not change the denominator). "Exact teacher tokens" = emitted token string is a Qwen vocab string. "Span-equal" = the token's (start,end) span also appears in Qwen's canonical segmentation of the same doc. "Chunk-equal" = for each Qwen pre-token chunk, this BPE alone gives the same token list as Qwen's BPE alone (frequency-weighted over all chunks; the byte-weighted column is by chunk length).

**FineWeb-Edu eval (400 docs; Qwen3.5 full vocab: 4.569 B/tok)**

| Tokenizer | Vocab | Bytes/token | vs ours | Tokens exact Qwen | Span-equal to Qwen canonical (tokens / bytes) | Chunk-equal (chunks / bytes) | Expanded tokens in scorer |
|---|---|---|---|---|---|---|---|
| ours frozen | 8,192 | 3.8743 | - | 97.93% | 65.36% / 72.58% | n/a | 10,266 (2.07%) |
| ours-patched (ID-preserving) | 8,192 | 3.7438 | -3.4% | 100% | 69.58% / 77.51% | = pruned 8K | 0 |
| pruned-Qwen 8K | 8,192 | 3.7438 | -3.4% | 100% | 69.58% / 77.51% | 84.61% / 74.84% | 0 |
| pruned-Qwen 12K | 12,288 | 3.9845 | +2.8% | 100% | 77.66% / 84.01% | 88.81% / 81.66% | 0 |
| pruned-Qwen 16K | 16,384 | 4.1350 | +6.7% | 100% | 83.03% / 88.06% | 91.44% / 85.98% | 0 |

**wikitext-103 test (62 articles; Qwen3.5 full: 4.335 B/tok)**

| Tokenizer | Bytes/token | vs ours | Tokens exact Qwen | Span-equal (tokens / bytes) | Chunk-equal (chunks / bytes) | Expanded in scorer |
|---|---|---|---|---|---|---|
| ours frozen | 3.6409 | - | 97.05% | 59.22% / 67.93% | n/a | 10,451 (2.96%) |
| ours-patched = pruned 8K | 3.3953 | -6.8% | 100% | 63.10% / 72.59% | 80.28% / 68.95% | 0 |
| pruned-Qwen 12K | 3.6433 | +0.07% | 100% | 72.07% / 79.76% | 85.55% / 76.39% | 0 |
| pruned-Qwen 16K | 3.8242 | +5.0% | 100% | 79.07% / 84.67% | 89.10% / 81.69% | 0 |

Scorer vocab coverage (`subset_exact_scorer.build_map`, vs Qwen3.5): ours 7,804 exact / 387 expanded / 1 dropped; every pruned variant (and patched): V-1 exact, 0 expanded, 1 dropped (`<|pad|>`, never emitted on text). So with `subset_exact_scorer.py`-style accounting the 2% of positions that are expanded into finer teacher pieces (and the drift they cause) disappear; the remaining non-canonicality is segmentation, not vocabulary: a pruned-Qwen segmentation differs from Qwen's canonical one on 15% (8K) / 11% (12K) / 9% (16K) of pre-token chunks on FineWeb (wikitext: 20% / 14% / 11%), because missing merges force a finer split. Stage 0's note stands: the teacher is scoring a valid but non-canonical segmentation; **its BPB drift on pruned-Qwen is not measured** (needs a model run).

Round trip: on 200 real FineWeb docs, decode(encode(x)) equals NFC(x) with 0 mismatches for pruned 8K/12K/16K and ours-patched; unit tests check every emitted token is a Qwen vocab string, the vocab is merge-closed with all 256 bytes, merges are an order-preserving subsequence of Qwen's, and ids are preserved in `patch_ours`. Note the NFC normalizer: non-NFC input is not byte-preserved on decode (ours has no normalizer); BPB denominators should stay on the original bytes, as in `teacher_bpb.py`.

## 4. Qwen3.8 check (REPORTED, HF API + downloaded configs/tokenizers only, 2026-10-20)

Official repos found (author Qwen): `Qwen/Qwen3.8-27B` (rev `1d4bf0f2…`, Apache-2.0), `Qwen/Qwen3.8-Flash-Next` (`de4b8e4d…`, license "other"), `Qwen/Qwen3.8-2.4T-A95B` (`207bd685…`, "other"), plus `-FP8` variants of all three. **No small Qwen3.8 models exist (nothing between 0.8B-4B, nothing under 27B)**; Qwen3.6 has 27B and 35B-A3B (+FP8). Qwen3.5 remains the only family with 0.8B/2B/4B bases (note: those are Base; the 3.8 repos shown are post-trained, no `-Base` found by name search).

| | Qwen3.8-27B | Qwen3.8-Flash-Next | Qwen3.8-2.4T-A95B |
|---|---|---|---|
| Params (safetensors total) | 27.78 B | 180.0 B (card: 125B with 6B active + 51B n-gram embedding + 4B MTP) | 2,446 B |
| Class / model_type | `Qwen3_5ForConditionalGeneration` / qwen3_5 | `Qwen4ExpForConditionalGeneration` / **qwen4_exp** (transformers 5.8.0.dev0) | `Qwen3_5MoeForCausalLM` / qwen3_5_moe |
| Layers, d | 64, 5120 (MLP 17408) | 48, 2560, 512 experts / 10 per token, moe_intermediate 640, shared expert 640 | 92, 8192, 512 experts / 10 per token, moe_intermediate 2048 |
| Attention | 3 gated-DeltaNet : 1 full (`full_attention_interval` 4), 24 heads / 4 KV, head_dim 256 | same 3:1 pattern, 24 heads / 2 KV, plus an indexer (budget 2048, compress ratio 4) and `hc_count` 4 | 3:1, 64 heads / 4 KV |
| Vocab (padded) | 248,320, untied | 248,320, untied | 248,320, untied |
| Context | 262,144 | 262,144 | 262,144 |

**Tokenizer**: all three 3.8 repos share one `tokenizer.json`, sha256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`, which is NOT byte-identical to Qwen3.5's (`fe000e3e…2927`). The difference is only 11 extra added special tokens (`<think>`, `</think>`, `<tool_response>`, `</tool_response>`, `<|audio_start|>`, `<|audio_end|>`, `<|audio_pad|>`, `<tts_*>` x4; 22 -> 33 added tokens, ids up to 248076, no existing id moved). The BPE vocab dict (248,044), the 247,587 merges, normalizer (NFC) and pre-tokenizer are **identical** to Qwen3.5's. So a pruned-Qwen tokenizer built from Qwen3.5 is also an exact subset of Qwen3.8's text vocab; switching to 3.8 changes nothing about the tokenizer analysis above.

**"Engram-like memory"** (Flash-Next only; 27B and 2.4T have none): `config.text_config`: `ngram_size 3`, `ngram_vocab_size_base 20,000,000`, `heads_per_ngram 8`, `split_ngram_parts 128`, `make_ngram_vocab_size_divisible_by 128`, `ple_embed_dim 2560`, `ple_layer_ids [2]`, `ple_conv_kernel_size 4`. Model card: "N-gram Embedding: 20,000,000 (bigrams/trigrams at layer 2)", 51B n-gram embedding parameters, presented as a scaling axis "more amenable to offloading than MoE". Checkpoint keys: `model.language_model.layers.N.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` plus `ple.{conv1d,key_proj,norm_*}` and `layer_multipliers`; i.e. a hashed n-gram embedding table split into 128 shards, injected at layer 2 (a per-layer-embedding module). This is DeepSeek-Engram-like in spirit (hashed n-gram lookup at one layer); the exact hashing and gating are in the model's code, which I did not read (UNVERIFIED).

**Implication (REPORTED/inferred, not measured)**: for the teacher-transfer lane, 3.8 offers no small checkpoint to slice or distill from on our hardware; Flash-Next is 180B and needs a `qwen4_exp` transformers build; 27B is the smallest and uses the same `qwen3_5` kernels as 3.5. The n-gram memory idea is a design reference for Tensor64's cartridge-streaming engram, not something transferable from a checkpoint at our size.

## 5. Caveats / not done

- Pruned-Qwen selection used FineWeb-Edu only (4,000 docs, ~2M Qwen tokens); a G1-mix sample would change the 8K numbers (likely small gain on wikitext/TinyStories-like text).
- Fixed val windows `val_rescore_v1` not measured (WRX80 data). No teacher BPB / quality drift measured for any pruned variant; "exact" is vocabulary-level only.
- The span/chunk-equal numbers measure agreement of segmentations, not likelihood; the right test of the 2%-expansion cost vs the 3.4-6.8% bytes/token cost is a teacher BPB run on both segmentations (GPU task, Stage 3 style).
- Qwen3.8 non-Base post-trained repos only; no `-Base` checkpoints checked. Weights not downloaded.
