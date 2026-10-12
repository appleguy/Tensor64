# CUDA-only 18-step recurrence, Engram and tokenizer research follow-up

**Owner direction, 2026-10-12:** all Tensor64 model training on native WRX80 CUDA only. Mac Pro may coordinate repositories, run read-only tokenizer analysis, host inference and benchmark the physical N64, but does **not** train.

## Existing real output samples (priority)

Preserved **fully generated** QAT-final G8 and G9 output transcripts, generated read-only on WRX80 CPU from independently SHA-verified Windows CUDA checkpoints, equal seed 1996 / temperature 0.7 / top-k 40 / 64 newly generated tokens maximum:

`T:\z-scratch\t64q1\runs\generation_snapshots_G8G9_20261012_v1.json`

These are separate exploratory prompts, **not** locked persona/style/embodiment tests; they contain hallucinations, incomplete thoughts and generic story openings. Particularly G8 produced a fictitious “Nintendo 64 Hotel” in response to an Expansion Pak question, and G9 hallucinated “NIntensive Protocol”. Neither consistently embodied the console persona or followed instructions. Previously archived 16-token persona transcripts: G8/G9 80k `persona_eval_step_80000.json`. Save outputs for all future completed checkpoints with exact seed, tokenizer SHA and checkpoint SHA, and report prompt-conditioned coherence, correctness and naturalness, not just n-gram keyword scores. Never tune on locked 120 style/40 embodiment evals.

## 18 effective steps is feasible architecturally, not certified faster

The model's recurrence loops the same physical blocks inside each streamed group. Doubling/increasing loop count grows **compute**, but does **not** proportionally grow streamed core bytes or the 256-token hot KV when `kv_share_loops=True`. This makes 18 effective steps an essential quality experiment given owner preference for balanced intelligence even at a 2-second-per-token tolerance.

- D12 control: **3 groups × 2 physical blocks × 2 passes = 12**.
- D18 pure depth: **3 groups × 2 blocks × 3 passes = 18**; same physical group/weight geometry and shared-KV allocation, 50% more attention/FFN execution than D12.
- D18 reinjected: identical D18 plus `loop_inject=True`. The token-embedding re-injection gates start at *exactly zero*, preserving control output initially, and are trainable to prevent recurrent fixed-point collapse. No additional streamed core weights; only a few scalar gates.
- Follow-up D18 partition control: **2 groups × 3 physical blocks × 3 passes = 18**; same six physical blocks but different group memory pressure. Consider after G10/G11 equal-depth section comparison completes.

The native N64 current-kernel ~40 ms/effective-layer CPU overhead estimate implies 18 steps can be expensive even when PI traffic remains fixed. G10/G11 and D18 estimates require physical RSP/attention overlap and 256-token/8 MiB high-water validation. Never call 18 *unique trained layers*, or conflate with actual generated tok/s.

Unit tests `test_cuda_depth18_plan.py` check D12→D18 effective depth, identical core PI payload and shared-KV 256 allocation when only loop count changes, and bit-exact zero-gate parity with a working gate gradient.

## Engram evaluation: first CUDA slot after G10/G11

Historical short corrected-MPS 600-step trial: exact-key Engram trained ~614k tokens and produced exploratory FineWeb NLL 6.6736 vs no-memory 6.6953, but independently pinned Pan Docs favored no-memory **6.6673** vs exact-key **6.6942**. This is not a CUDA replication or a robust quality win; MPS-side past input/hash defects further motivate reruns. Exact-key retrieval hits only ~2.8% of FineWeb trigrams at 8,191 slots in that pilot.

The create-only CUDA v5 queue begins with **matched E0 no-memory and EH hashed Engram** on same width512, FFN1792, 2×2×3 architecture and same Windows frozen data, seed 1996, QAT fraction and token budget. Hashed test uses 16,381 slots and dimension64, not the historical 524,287×256-token giant table. This is **only a lightweight hashed-memory control**: it does NOT validate collision-aware exact-key Engram, SD storage, factual recall or general long context. Separate exact-key frequency-admitted, zero-start residual experiments should be admitted after CUDA-hash parity and the hashed/no-memory control are validated; include retrieval-on/off paired interventions and external source-family evaluation, not just perplexity.

`run_cuda_depth18_engram_moe_v5.py` runs **only after** G10 and G11 80k terminal `LONG_SERIES_COMPLETE` and independently rehashes both final and latest checkpoints. It calls the existing safe Windows-native CUDA preflight and owner-private source SHA audit before **each** new arm. It runs create-only 48-step QAT canaries then exploratory 20k steps, sequentially, for E0/EH; D12/D18/D18 reinjection; and A2/M3 CUDA dense/MoE controls. No other training process is launched, no Mac MPS trainer, and no serving process killed. A failed admission halts the queue. Study budgets 163,840,000 tokens/arm; first 48-step canary ~98,304 tokens/arm. Historical A2/M3 Mac 12k scores are not treated as cross-host apples-to-apples comparisons. CUDA 20k equal budget results still require model-size, FLOPs and source-family controls.

## Tokenizer analysis

Current frozen tokenizer SHA256 is `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`. It is **8,192 vocabulary, GPT-like ByteLevel BPE**, special EOS/PAD, plain-text `User:` and `Assistant:` strings instead of distinct native role tokens, and *lossless byte-level fallback* through its byte alphabet, not a Tokenizers `byte_fallback` flag. Static roundtrip tests passed in English, game names, technical words, emoji and Japanese; Japanese 36 UTF-8 bytes needed 36 tokens (1 byte/token). A Zelda/Mario/GoldenEye phrase needed **40 tokens for 82 bytes**; an RSP/SC64/CUDA technical phrase **33 tokens for 55 bytes**.

At width512, INT4 tied embedding / output projection scan costs roughly **2.11 decimal MB streamed per token** at 8k vocab, 4.22MB at 16k, or 1.06MB at 4k before scaled/metadata and any optimization. Therefore simply enlarging the vocabulary may **reduce** generated characters/sec even if tokens/character fall, and may inflate ROM usage. Tests should compare:
- Frozen 8192 control and **4096, 6144, 12288 (or 16384)** alternative BPE vocabularies, each trained on the *same rights-admitted training-only corpus*, with no heldout contamination.
- Tokens/character, N64-era names/terminology, dialogue control tokens, technical modern knowledge, UTF-8/emoji, exact byte-level decode parity, training convergence, **head PI bytes / UTF-8 character**, and model quality on source-family independent data.
- Factorized/tied head and adaptive short-list versus full vocabulary projection on the physical RSP/PI path; model output sampling can dominate transfer cost. Do not add reserved role tokens to the existing tokenizer in-place, or compare models trained on incompatible token IDs.

**Recommended immediate change:** standardize better instruction/role format and output evaluation using the current frozen 8k tokenizer first; conduct tokenizer replacement as separately versioned retokenized runs only after above gates.

## Evidence and safety

No gold-independent downstream task claim: declared Pan Docs family is outside training mix but raw FineWeb near duplicates remain unexcluded. Legacy evaluation item overlap and synthetic persona samples can make keyword metrics deceptive. Owner-private training authorization is not release clearance. Locked 120 style and 40 embodiment items never train. 8 MiB, 256 hot KV and ~11.98MB/s measured optimized PI remain deployment constraints. Untracked Nintendo Power library, production tape, existing inference, historical checkpoints and unrelated agents untouched.

## Critical physical throughput admission for depth-18

The **queued 3×2×3 FFN1792 D18** is a *quality/compute study*, not currently a deployable 1.0–1.5 tokens/sec leader. `footprint_report` with full 8192-token vocab returns **12.417 decimal MB streamed/token** for both D12 3×2×2 and D18 3×2×3, hence even at the **measured 11.98089 MB/s** physical PI rate, the *bus-only* upper bound is **0.965 tokens/sec** before CPU/RSP latency. Shared KV is **384 KiB for 256 positions**, unchanged by loop count. The model-only RDRAM estimate is **5.323 MiB D12**, **5.329 MiB D18** (streamed group plus full-layer prefetch; not full runtime).

A more promising **unimplemented** follow-up is asymmetric 2 groups × 2 physical layers with group-specific pass counts **[4,5]**, totaling **18 effective steps but only 4 unique blocks**. If it streams the same four blocks as G8, its *idealized* PI traffic stays around **8.983 MB/token**, or **1.334 tokens/sec bus-only**; CPU/RSP compute rises by 50% versus the 12-step 2×2×3 architecture. This requires a versioned `loops_per_group` model/trainer/runtime extension, new step-embedding and checkpoint geometry, group-specific KV-reuse tests, and physical RSP/CPU headroom. None of these asymmetric 18-step claims is a measured decoder or currently trained model. Consider it ahead of larger unique-group depth after the queued equal-budget 18-step quality probes.
