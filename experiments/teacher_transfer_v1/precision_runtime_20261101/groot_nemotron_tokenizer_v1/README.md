# Tensor64: Groot and Nemotron teacher-specific 16K tokenizer experiments

**2026-11-01, owner-directed.** All actual work here was **CPU-only**, using original pinned Hugging Face tokenizers and synthetic public test strings. **No Groot or Nemotron inference was run.** Checkpoint files were source-verified but not loaded onto any GPU. No model spans two GPUs; no new paid inference, CPU expert offload, production model restart, student training or source-role promotion.

## Decision

- **Groot-19B-A3B-261023:** the new **strict first-16,126-merge-prefix / 16,384-entry student tokenizer** is a worthwhile *separate* 16K student initialization and cross-tokenizer-KD experiment. It preserved all 200 synthetic teacher token boundaries, 200/200 exact text round-trips, and improved student-endpoint alignment against Groot on 24 public synthetic prompts (79.50% existing Ultra → 84.26% candidate), while shortening the same 24 inputs from 355 to 326 student tokens (8.17% fewer). This is not a trained student, benchmark score, guarantee on private/real data, or measured N64 throughput.
- **NVIDIA Nemotron 3.5 Lightning 30B-A3B:** **retain the current Ultra Lightning-derived 16K tokenizer** (SHA `b6f63c50...`). Official Nemotron has the *same* pre-tokenization, normalization and decoder, 16,382 of 16,384 Ultra model pieces, and contains all 23,609 Ultra BPE merge rules, although not as an ordered prefix. A distinct Nemotron 16K candidate yielded **worse** synthetic boundary alignment, 81.37% baseline → 78.92%, despite 344 vs 355 tokens. It does not justify retraining/duplicating the student.
- **One-GPU model fit:** source-pinned GGUF Q8 quality does **not** satisfy the existing 6 GiB post-runtime VRAM reserve on either individual 24GB card. Groot Q8 20,218,578,912 bytes (18.828 GiB) leaves ~4.69–4.93 GiB before allocator/cache; Nemotron Q8 35,004,643,392 bytes (32.601 GiB) exceeds either entire card. Therefore **no full-model GPU inference launch occurred**. Groot Q6_K published weight file 14.55 GiB is only a *weight-fit* candidate, not a measured runtime fit or a waiver of the standing no-below-Q8 preference for teacher labels. The checked Nemotron Unsloth GGUF repo has **no complete checkpoint** at or below the 17.51 GiB weight-only ceiling for a single card with 6GiB reserve; split BF16 shards are not independent models. No half-model or dual-GPU execution is acceptable.

## Exact tokenizer evidence

| Audit | Groot | Nemotron |
| --- | ---: | ---: |
| Teacher original tokenizer SHA256 | `5f9e4d49…` | `623c3456…` |
| Teacher original ordinary vocab | 248,044 | 131,072 (many source added specials) |
| Ultra vocab piece strings present in teacher | 16,174 / 16,384 (98.72%) | 16,382 / 16,384 (99.988%) |
| Ultra merges present in teacher | 11,737 / 23,609 (49.7%) | 23,609 / 23,609 (100%) |
| Existing Ultra original merge-order common prefix | 1 merge | 28 merges |
| Existing Ultra pre-tokenization/normalization matches teacher | No / No | Yes / Yes |
| Custom untrained 16K tokenizer SHA256 | `91df4518…` | `0cddf325…` |
| Custom retained teacher ordered merges | 16,126 strict first merges | 16,126 rank-ordered subsequence after scanning 37,575 merges |
| Custom student endpoints coinciding with original teacher (24 public strings) | 84.262% | 78.916% |
| Existing Ultra endpoints coinciding with same teacher (same 24 strings) | 79.503% | 81.366% |
| Custom 16K / Ultra token counts (same 24 strings) | 326 / 355 | 344 / 355 |
| Exact custom decoded synthetic text | 24/24 + 200/200 | 24/24 + 200/200 |
| Teacher source endpoint is a custom student endpoint (200 deterministic synthetic strings) | 100% | 100% |
| Existing ICLR 2026 ordered-BPE-subset gate, ordinary-text only | **Structural PASS** | **Structural FAIL** |
| Complete chat/tokenizer exact KD proved | **No** | **No** |

The tiny 24-string sample includes English, Unicode, code, JSON and punctuation; the 200-string sample is seeded synthetic text, not private training or selection data. Identical visible token strings are **not** identical token IDs. These are *structural* evidence, not trained-model quality, generalization, multilingual coverage or validated exact conditional distributions.

**Special-token trap:** new student EOS `<|endoftext|>` is ID0 and PAD `<|pad|>` ID1. Groot's original model has 26 added special tokens, native `tokenizer.eos_token_id` 248046; Nemotron original tokenizer has 1,000 added tokens and native chat EOT 11 (different from model config EOS2). These are **not the same native special vocabularies** as the generated student. The original `sco301_subset_bpe_gate_v1.py` therefore correctly rejects the full unmodified pair even when Groot's ordinary merges are a strict prefix. A separate **ordinary-text-only** structural test temporarily removes special tokens solely for the gate and passes Groot; genuine exact KD still requires an explicit EOS/EOT/PAD policy, canonical teacher sequence conditioning, full teacher probabilities and gold loss comparison. Do not treat the gate as an actual likelihood score.

Official publisher `enable_thinking=False` tested in ordinary CPU chat templating. Groot emits a closed empty thinking block; Nemotron uses its official `chat_template.jinja` and emits `<think></think>`. These are verified serialization differences, **not** proof of actual generated answer quality, inference throughput or hidden-thought suppression.

## Reuse existing Tensor64 and upstream methods

1. **No new tokenizer architecture:** the candidates were produced by Hugging Face `tokenizers` from real official BPE JSON, retain original teacher normalizer, pretokenizer, decoder and merge rank, with 16,384 student IDs and EOS0/PAD1. Preserve the current trained Ultra checkpoint and tokenizer untouched. Each alternative tokenizer would need a **new 16K student embedding/head and training run**; changing token IDs against the current trained weights is invalid.
2. **Do not invent new exact BPE scoring:** run the already-written Tensor64 `sco301_subset_bpe_gate_v1.py` from the ICLR 2026 Phan/Khisti/Ullrich algorithm. Groot passes ordinary text's strict merge-prefix structural requirement; it still needs a pinned reference implementation of the paper's O(1) exact likelihood algorithm with teacher history and aligned native stopping. The original upstream paper and code are [ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html) and [reference code](https://github.com/truongbuu/cross-tokenizer-scoring).
3. **Alternative Nemotron:** retain existing Ultra 16K; use the project’s full-131K/16K byte-level first-hop projection, multi-token completion oracle or a general-case cross-tokenizer scorer. Do not claim source prefix proof from shared token strings, 100% merge set overlap or 200 tested strings.
4. **Quality gates:** use identical source-qualified TRAIN data, equal student-position/byte training budgets and held-out byte loss, coherent answer/EOS/repetition and physical N64 text bytes/s. Preserve source-family/semantic/all-turn disjointness. The 16K CE/KD J4 training already occupying GPU1 is not interrupted. No C1 teacher scoring-only data can be silently promoted to student training.

## Reproduction and retained provenance

- `BUILD_AND_COMPARE.py`: source SHA-pinned synthetic candidate construction; original parents fetched only at exact Hugging Face revisions.
- `CHECK_ICLR26_AND_BOUNDARIES.py`, `CHECK_TEXT_ONLY_GATE.py`: existing real BPE structural gate, 200 deterministic synthetic round-trips/boundary checks, and separate ordinary-text-only special-policy caveat.
- `GROOT_TEACHER_ORDER_16K_UNTRAINED.tokenizer.json`, `NEMOTRON_TEACHER_ORDER_16K_UNTRAINED.tokenizer.json`: **untrained** candidates, not production.
- `OVERLAP_COMPARISON_V1.json` SHA256 `f1585d9a380da1eedb312c090f6993c3c1e387e47c0c0092c1996a6fc17223da`; `EXISTING_ICLR26_STRUCTURAL_AND_BOUNDARY_V1.json` SHA256 `a0651bf3c44d9ce0d22db720fd27a8dfd6d02c57ff782c76365bfe0fed3f644c`; `TEXT_ONLY_SUBSET_GATE_V2.json` SHA256 `773fccc03e3bf0750c7436d39190377981a1b11d202102a534f96d941d36181a`.
- `SINGLE_24GB_GPU_QUANT_FEASIBILITY_V2.json` SHA256 `7a303ab2163a72dcc2195cc487e57e8e60dcc9ffe17b665e577430daa9874959`. Weight-only fit is a **necessary condition** and not a successful CUDA model load. Strict single-card 6GiB reserve means maximum weight-only 17.51 GiB, with additional runtime overhead requiring still smaller weights.

Source-verified Groot and Nemotron Q8 GGUF files and original publisher tokenizer metadata remain on WRX80 `F:\Tensor64-TeacherEval\GROOT_NEMOTRON_COMPARE_20261101` and `F:\Tensor64-TeacherModels`. No raw weights were copied into Git. Preserve provenance through **November 30, 2026**. Existing owner and lead: [SCO-301](https://Scotts-Mac-Pro.local/SCO/issues/SCO-301), [SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396). **Decision is preliminary and reversible; no trained student candidate has been selected.**
