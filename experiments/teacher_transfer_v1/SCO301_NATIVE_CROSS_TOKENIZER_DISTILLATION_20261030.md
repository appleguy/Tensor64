# Native teacher → Ultra student: cross-tokenizer distillation without vocabulary surgery

**Date:** October 30, 2026 PDT. **Issue:** existing [SCO-301](/SCO/issues/SCO-301) and downstream SCO-295/SCO-302. **Evidence:** HOST CPU / source-pinned static tokenizer topology and synthetic numerical gradient; NOT model-quality evidence, not GPU scoring or new training. The previously paused FP32 vocabulary-only healing recipe remains paused. The current Ultra product target is a fun, coherent N64 convention demo, not general assistant or test-time thinking/memory.

## Decision

**Keep both models' native tokenizers unchanged.** The original Base LFM teacher has 128,000 output logits, 125,017 effective tokens and native EOS ID124900. The actual Ultra student uses the *Lightning-derived* 16,384-token vocabulary (SHA256 `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`), EOS ID0 and PAD ID1. The LFM-derived 16K tokenizer tested under SCO-301 is **NOT** the production Ultra student's tokenizer. A teacher can provide checked final-answer text for student CE without any matching vocabulary. Richer soft-label distillation can operate through decoded byte spans rather than token IDs.

## Why the simplest exact ICLR 2026 method is not directly applicable

Phan, Khisti and Ullrich, *Cross-Tokenizer Likelihood Scoring Algorithms for Language Model Distillation* (ICLR 2026), https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html, prove fast exact next-token probabilities for an **ordered BPE merge-prefix subset**. Our older **LFM-derived 16K** selected by train frequency is not that: 293,320 source merges, 23,765 kept target merges, not a prefix, 256,371 earlier merges skipped before the last kept one, and `ignore_merges=true`. This does not rule out the paper's *general-case* algorithms; it makes the constant-evaluation subset shortcut an unproven/invalid fit. A toy oracle shows why just looking up source next-token probability of `a` (0.2) cannot stand for target next-byte `a` probability (0.9) when teacher `ab` has 0.7 probability. The gate `sco301_subset_bpe_gate_v1.py` rejects applying the shortcut on this real configuration.

## Implemented: first-byte 381-event auxiliary baseline (LFM original→LFM 16K candidate)

`sco301_byte_marginal_kd_v1.py` maps each original teacher output ID to the first emitted ByteLevel byte (256 classes), matching native added-token spelling (124 classes), or an **explicit unmapped bucket** (one class). It uses the original full 128K logit normalization, not a top32-only cache. Actual LFM model uses 2,983 output IDs without a tokenizer entry; target 16K has none. On random synthetic logits, native Windows CPU PyTorch's differentiable 381-event student loss produces finite nonzero gradients (L1=0.616764) and agrees with pure Python grouping within 7.59e-7, while rejecting high orphan mass. This is only a common next-*byte* event, not a next-word or full student-token probability. It requires canonical same-text prefix alignment.

## Implemented: full 16K student-vocabulary byte-prefix target, no teacher tokenizer surgery

Inspired by Wang et al. 2026 *Cross-Tokenizer On-Policy Distillation via Byte-Prefix Marginalization* (BPM), https://arxiv.org/abs/2607.22334. For each ordinary teacher token, take its raw ByteLevel bytes and find the longest ordinary student token whose bytes are a **prefix** of them. Route probability to that student ID. Exact native special mappings are deliberate. Teacher unknown output IDs remain explicit residual mass. This is **first-hop**, not a complete reproduction of BPM's multi-step n:1 chain factorization, residual policy or empirical >99% exactness claim. The paper's math/code results are REPORTED, not Tensor64 measurements.

Two SHA-pinned maps:
- Original LFM→older LFM-derived 16K (comparison only), SHA256 `7376b380f92c15fb6ea708ba67a37b467663bfc590b95672a994261ebbd045a1`: 16,260 byte-exact ordinary pieces, 108,633 mapped to a shorter student prefix, 124 native specials mapped by spelling, 2,983 orphan output IDs, **zero** ordinary byte-prefix coverage gaps. An independent byte-class grouping cross-check passes for all 128K IDs.
- **Original LFM→REAL Ultra Lightning-derived native 16K**, SHA256 `9c6db7ff93bb9801f57466705f08e3de9d460122036e568e7380607b47b8e3c7`: 16,308 byte-exact ordinary pieces, 108,585 shorter-prefix pieces, explicit LFM model-config EOS124900 (`<|im_end|>`) → Ultra EOS0 (`<|endoftext|>`) ONLY, 123 other original AddedTokens → residual, 2,983 teacher output holes → residual. Total **3,106 residual source IDs**. No source ID maps to student PAD1. The other LFM 123 special identities are not falsely equated with Ultra's two native specials. Actual residual *probability mass* is not yet measured; a high mass must fail closed.

`sco301_byte_prefix_bpm_v1.py` includes a differentiable dense student KL over the 16K projected teacher distribution using full 128K teacher logits. `sco301_ultra_native_byte_prefix_bridge_v1.py` binds Ultra EOS/PAD and fail-closes on source changes. On **synthetic** native Windows CPU tensor logits (not real models), projected mass sums to one, there is zero teacher mass at student PAD, the EOS path is correct, student gradients are finite/nonzero (L1=1.479418), and high source residual is rejected. Synthetic KL=3.127088 nats. These numbers are **software verification only**, not a quality score or training result.

## Critical common-prefix feasibility, train role only

A separate fixed-source analysis of **200 SCO-301 optimization-only documents** encoded each string under the original teacher tokenizer and the **actual Ultra student tokenizer**, comparing decoded visible text endpoints. Results: 195,606 original teacher tokens, 216,273 Ultra student tokens; 215,882 unique student token endpoints, with **194,104 also original teacher token endpoints (89.9121%)**. Some duplicate offsets are due to ByteLevel normalization. **3,200 sampled shared endpoints were independently decoded by both tokenizers and matched the exact visible string prefix, 3,200/3,200.** This is feasibility, not a population statistical claim: 200 training-role documents are UNCLEAN, and shared-offset membership was only exhaustively checked by offsets, while exact prefix decode checks were sampled. Other ~10.1% student endpoints require span masking or a stronger alignment algorithm.

No private evaluation/selection/confirmation/lockbox text was used.

## Literature alternatives and tradeoffs

- **Singh et al., *Cross-Tokenizer LLM Distillation through a Byte-Level Interface*, ACL CustomNLP4U 2026**, https://aclanthology.org/2026.customnlp4u-1.9/: project teacher byte-level distributions and train a temporary student byte decoder head. Paper reports competitive performance on 1B–8B settings, inconsistent across tasks. Temporary head can be discarded after training; a width512 x (10-byte x256) head would need approximately **1.31M weights**, ANALYTIC, not N64 deploy cost. Unlike our simple first-byte projector, the paper computes conditional probabilities along multiple byte positions.
- **BPM**, https://arxiv.org/abs/2607.22334: full-student-vocab byte-prefix projection with residual and n:1 chaining; our implementation covers only a first-hop baseline. Exactness fractions in reported math/code tasks do not transfer without LFM-specific validation.
- **General Online Logit Distillation (GOLD)**, Hugging Face TRL experimental docs: https://huggingface.co/docs/trl/gold_trainer. It aligns native logits by decoded text spans and uses hybrid matching/ranked distribution supervision, a usable off-the-shelf research control. Experimental API may change; no installation made.
- **SeDi**, AAAI 2026: https://ojs.aaai.org/index.php/AAAI/article/view/40637. Aligns semantic and distributional vocabularies with re-encoding; stronger than unverified token-ID overlaps.
- **Event-Set Completion Distillation**, arXiv 2609.34738: handles student continuations inside a partially emitted teacher token, a major unresolved weakness of first-hop BPM here. REPORTED preprint, not yet implemented.

## Why top32 teacher caches are inadequate as input

The probability mass for a given student piece can arrive from **many teacher tokens**, including ones outside the source top32. The correct sequence is **full native teacher logits → softmax with all 128,000 dimensions → byte-prefix projection with residual → optionally compress the already-projected 16K distribution with an explicit tail mass and measured fidelity**. Do not interpret top32 teacher probabilities as if they were the full vocabulary. EOS and native special mapping must be retained, and high unmatched mass must cause skipped examples rather than silent probability renormalization.

## Minimal next real experiments (not launched)

1. **Source-scoped model scoring**: when the WRX80 single heavy-model slot becomes available under fresh native GPU admission/lease, score only accepted TRAIN-role pairs with original unmodified teacher; measure actual residual mass per prefix, coverage at valid byte boundaries, projected entropy, top32/64/128 post-projection retained mass, and scorer tokens/s. Never preempt GLM or reuse a previous admission.
2. **Student pilot**: matched teacher-authored answer CE-only versus CE + first-byte auxiliary vs CE + full16K first-hop BPM; independent HELD-OUT evaluation and same deployment quantization. No teacher tokenizer adaptation is needed. Compare quality, clean EOS and words/sec at equal student training positions.
3. **Teacher-token completion**: implement exact/approximate continuation when a student token spans multiple teacher tokens, plus an on-policy student-prefix alignment audit; compare against BPM and BLD before adding code complexity to the production trainer.
4. **BLD auxiliary-head competitor**: validate finite byte-level conditional teacher probabilities over multiple positions, teach a train-only small student byte decoder, remove head for N64. Compare quality against BPM, not just loss.

**Current resource condition:** Existing WRX GPU2 GLM service remains the heavy host reservation; GPU0/1 being lease-free does NOT mean another heavyweight model can launch. No model load, new training, paid inference or SC64 use in this work. The owner's pause on previous long vocabulary-only healing is preserved. Source owner issues SCO-301/SCO-295/SCO-302 and SCO-309 remain independent of this static mapping work.

## Reproduction / receipts

Committed code in `experiments/teacher_transfer_v1/`:
`sco301_subset_bpe_gate_v1.py`,
`sco301_byte_marginal_kd_v1.py`,
`sco301_byte_prefix_bpm_v1.py`,
`sco301_ultra_native_byte_prefix_bridge_v1.py`, and their CPU tests. Sources are SHA-pinned and fail on other vocabularies.

Private aggregated artifact root:
`/Volumes/NVM/Tensor64-Private/working/training_panel/sco301_native_bridge_20261030/`.
Complete raw tokenizer mapping ID arrays are local/private; only summaries, hashes and method are written in this repo/issue. This is a bounded implementation, **not** a trained or qualified distillation winner.
