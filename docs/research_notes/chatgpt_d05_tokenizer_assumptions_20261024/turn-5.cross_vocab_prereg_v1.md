# Tensor64 teacher-selection v3: turn-5 cross-vocabulary scoring preregistration (draft)

**Date:** 2026-10-24. **Lane:** M, Models & Quality. **Type:** analysis and draft, outside repository. **Evidence:** read-only source inspection plus synthetic CPU tokenizer/validator tests, no trained checkpoints, GPUs, private data, downloads, hardware, repository edits or commits. Tensor64 HEAD observed during final verification as e3938509a71ced3490459d7b80edddcb56475c1d; another agent appears to have moved main since turn 4's 9e958bc. Existing unrelated dirty/untracked repository paths were left alone. The q16_exact_once_scorer.py SHA256 remains identical to the source hash recorded in turn 4; q16_screen_verdict.py was also hash-observed this turn, without a prior comparison.

## Decision and what this turn accomplished

Retain **16K as a conditional challenger, not a frozen sole student tokenizer**. Keep teacher-independent 8K CE anchor and 12K option. The largest unanswered methodological question after turn 4 was **how to score the same bytes across different tokenizers without changing the contextual history at every 256-token reset**. This turn supplies a separately versioned scorer policy and its deterministic synthetic implementation. This changes neither the existing Q16 scorer nor its 1024-document within-Q16 pilot.

- Task artifact: turn-5.cross_vocab_scorer_draft.py, a self-contained CPU-only in-memory ByteLevel-BPE candidate and exact-once receipt validator. All outputs stay in the task directory.
- Receipt: turn-5.cross_vocab_scorer_receipt.json, created atomically by Python os.replace. Eleven synthetic tests passed after repairing a simple test-variable typo on the initial run. The first run's NameError was in the test assertion only, not the scoring logic.
- Synthetic results: three **toy** tokenizer vocabularies of **270, 300 and 360** entries, 3 original docs, 26 common byte spans, **1,180 source bytes / 1,179 NFC-canonical bytes**, one document changed by NFC, and **0.700000 bits per canonical byte** in all three mock-scoring arms. The mock NLLs were constructed to have this value; it does not establish that differently tokenized real models have equal likelihood or quality.

**What remains unknown:** quality of a trained 8K/12K/16K student; loss under actual Qwen/Nemotron/Gemma soft labels; full P1 Torch paths; rank-128 versus dense model quality; exact sequence-marginal scoring; and genuine N64 byte-throughput.

## 1. Audit of the previous answer: corrections and missing details

**A. Seven native plus one static was reported as "eight passing checks".** Turn 4's eighth check parsed Torch-dependent source; it was not an executed PyTorch test. The new turn-5 result is **11 actually executed synthetic tokenizer/validation tests**, with no Torch import and no claim of model forward scoring.

**B. The Q16 scorer is real but not a cross-vocabulary benchmark.** The live Q16 policy Q16_BPB_256_CHUNK_RESET_EOS0_BOS_NO_EOS_TARGET_v1 scores all 16K text targets exactly once, resets state every 256 student tokens and omits EOS target. Even if 8K and 16K use identical 256-token limits, they see different byte contexts, so a naïve 8K-vs-16K comparison would have a confounded conditioning window. Existing Q16 source was retained read-only and unchanged.

**C. Same canonical bytes alone do not equalize trained model geometry.** An 8K model can have more autoregressive positions than 16K for the same string, different total parameters, and different effective positional/Engram behavior. Fixing *byte spans* controls the **text context** provided at each reset, not the model's entire computation or inductive bias. An architecture-package comparison is acceptable if labeled, but it is not an isolated tokenizer causal effect.

**D. "Whole document" scoring may be infeasible at the 256-token architecture limit.** Concatenating a whole 1024-doc heldout without a defined recurrent/KV sliding policy is not automatically a fair replacement. Conversely, 48-byte toy windows are too short to extrapolate to natural dialogue quality or the model's native deployed 256-token context. Two distinct score views are appropriate, not an unqualified single BPB.

**E. Tail mass and teacher boundary frequency are separate again.** The new scorer is a **student canonical-path CE evaluator** and should accept per-target model NLL only; it does not decode teacher top-k or P1. Teacher comparisons must still freeze canonical teacher-replay versus expansion policies and report effective valid-mask/soft-label exposure. Do not use 9-19% boundary mismatch as a proxy for either target probability mass or student-quality loss.

**F. Normalization and special tokens are protocol, not aesthetic details.** The Qwen-derived candidate may normalize NFC while frozen8 may differ. Source raw byte hashes and canonical byte hashes must both be frozen. A literal "<|endoftext|>" occurring in text may be intercepted as an added special by tokenizer libraries even when add_special_tokens=False. The synthetic validator deliberately **rejects** any special ID among scored targets. Production must specify escaping, text segmentation or corpus exclusions before promising exact full-corpus coverage; no silent skipping is acceptable.

## 2. Proposed new policy: T64_CROSS_VOCAB_NFC_FIXED_BYTE_SPAN_BOS0_EOS_UNSCORED_DRAFT_v1

This is **a preregistration candidate**, not an approved replacement for Q16. Its primary estimand is the length-normalized **canonical student-token path NLL** under identical, independently reset UTF-8 text spans. It is **not** the exact probability marginal across every student token sequence decoding to the same complete byte string.

### 2.1 Corpus and normalization

1. Freeze a held-out set with stable document IDs, original source byte SHA256 and eligibility/contamination proofs **before** tokenizer selection or hyperparameter decisions. Tokenizer training is permitted on training-only data, **not heldout**. Keep task-specific conversational and OOD strata separately identified.
2. Normalize each document **once** to NFC Unicode. Store SHA256 and length of source UTF-8 bytes and canonical UTF-8 bytes and an explicit nfc_changed flag. Never compare numerator on canonical text with a denominator from the raw unnormalized text.
3. All vocab candidates receive the **same exact NFC canonical byte stream**. Decode-equals-byte-stream must hold at the whole-span level. Do not insist that every intermediate BPE token represents standalone valid UTF-8; byte-level token fragments may be incomplete by themselves.
4. Score a text-only target: no BOS/EOS/PAD/control ID counted as a gold text target. BOS is an input sentinel with each independent span. Adopt a fixed exact special ID policy for each architecture and validate mapping; toy examples used BOS0/PAD1.

### 2.2 Span selection and comparable text context

1. Make common UTF-8 span boundaries **without consulting tokenization** or model predictions. Fixed maximum UTF-8 bytes per span, cuts only between full Unicode scalars. Do not split the encoded 2-4-byte sequence of one scalar. Validate every proposed span is independently NFC-stable after slicing; reject plans that would alter Unicode normalization across cuts.
2. For each span [start_byte,end_byte), re-encode the **span in isolation** under each candidate. A full-document BPE token may straddle this split; that is intentional. It is *not* copied or truncated. Require full decoded byte roundtrip of each independently encoded span.
3. Each candidate must fit the complete span under its target token cap, e.g., <=256 text targets for a 256-position BOS-shifted decoder. If **any** candidate overflows, fail the **entire common plan**. Never drop only that candidate's hardest examples or select an easier subset after seeing NLL results. A smaller byte cap may be predefined using training-only tokenizer length analysis; changing it requires a new policy version.
4. Score every target token once with x=[BOS]+ids[:-1], y=ids, fresh KV, attention positions and Engram left-context sentinels for each span. Cross-span attention and Engram context never carry. No prompt/answer suffix or EOS contributes to numerator unless a separately versioned contrast explicitly says so.
5. Use a **small common context diagnostic** for experimental comparability, and a **distinct native deployment-context diagnostic** for quality sensitivity and useful bytes/s. The two are different estimands, neither should silently replace the other.

The toy fixture uses maximum **48 UTF-8 bytes per span**, not a production recommendation. A practical prereg might screen a deterministic **192-byte cap** as a conservative diagnostic for <=256 text targets when every tokenizer token covers one or more output bytes. That size still needs candidate-specific verification, special-token checks, and a validation gate; it may be too short to judge richer conversational behavior. Also preregister larger common byte-span or whole-message diagnostics if and only if all arms can score them completely.

### 2.3 Receipt schema and exact-once rules

Pin the following independent values in a signed and immutable plan:

| Layer | Required data | Fail-closed condition |
|---|---|---|
| Corpus | source ID/hash, source byte count/hash, canonical byte count/hash, normalization version and heldout split hash | Missing or changed source/canonical bytes |
| Span | document hash, start/end byte offsets, span SHA256, common span ID, split policy | Overlapping/gapped spans, mid-UTF8 or normalization-unstable cut |
| Tokenizer arm | exact tokenizer.json SHA256, ordered vocabulary, normalizer, pretokenizer, decoder, byte-fallback semantics, BOS/PAD/EOS IDs | Any decoded span-byte mismatch or added control token within targets |
| Target | ordered target token IDs, count, target-ID SHA256, input-ID SHA256 and maximum positions | Missing labels, truncation, special target, oversized span |
| Checkpoint | weights SHA256, body/head/Engram geometry, precision, code revision, seed, training exposure | Wrong arm, checkpoint, loss or model geometry |
| Score rows | plan SHA256, arm, seed, span ID, all target hashes, ordered finite nonnegative per-target NLL nats | Duplicate, missing, extra or inconsistent window |
| Metric | per-doc sum NLL and canonical bytes, aggregate corpus BPB, stratum and seed | Averaging per-doc BPB unweighted instead of summing losses and bytes |

The synthetic script implements **part** of this contract: byte/span/tokenizer hashes, input/target hashes, score target counts, finite values, normalization, special-token and coverage checks. It does not implement checkpoint metadata or a model adapter. These remain requirements **before** GPU scoring. A future revision should add explicit plan SHA256 to every row and deterministic float serialization, then verify against an immutable plan receipt. Do not promote this toy source to a production scorer as-is.

### 2.4 Statistical comparisons and selection rule

Let nll_(a,d) be sum of **canonical-token** NLL nats for model arm a and document d, B_d the same canonical byte count for both arms. Define:

BPB_a = sum_d nll_(a,d) / (ln2 * sum_d B_d).

For comparing 16K against 12K, the signed, byte-weighted paired difference is:

Delta_BPB = sum_d (nll_(16,d) - nll_(12,d)) / (ln2 * sum_d B_d).

Negative Delta favors 16K. Document bootstrap draws documents *paired across arms*, recomputing the full ratio for each resample. Report per-seed differences separately and the two-seed (or higher) variation in training outcomes. A document-only interval is **conditional on the trained checkpoints**; it is not an uncertainty interval over training seeds. Preregister practical delta thresholds rather than adopting the within-Q16 CE-vs-KD 0.003-BPB margin automatically.

Do not select solely on BPB. Also require answer-level instruction compliance, English dialogue coherence, repetition, response length, tokenizer rare-token support, target answer bytes per wall second, resident head/prefill and N64 physical feasibility. If 16K cannot clear these constraints and a paired quality advantage, choose the smaller 12K or 8K contender. A 12K that wins practical cost with statistically noninferior quality should remain preferred even when 16K compresses more.

### 2.5 Minimal studies and separation of effects

**Teacher effect study T:** teacher A vs B with same fixed 8K student tokenizer, head, loss, training text and exposure policy. The CE baseline is teacher-independent. Compare full teacher-specific valid masks as the operational recipe and intersection-valid mask as sensitivity for equivalent KD exposure. Train nothing until specifically admitted by owner/training queue.

**Vocabulary effect study V:** one teacher selected by ability/quality first; compare frozen8K, candidate12K and candidate16K on same **original data** with common heldout canonical strings and frozen scorer policy. Where body is fixed but head rows differ, label it architecture+vocab treatment. Add fixed-total-param sensitivity and head-rank/tied-untied ablations only as separate arms.

**Distillation-algorithm effect study D:** P1 aligned, expansion, ALM, exact/approximate likelihood and hard/sequence teacher labels, using the same teacher+student tokenizer. Freeze tail denoms and projected mass; never mix global omitted teacher softmax tail with conditional student-bin top-K tail.

## 3. What was run and what was not

**Executed synthetic checks (11/11 pass, 0 failures/0 errors after one test-variable fix):**
1. Three distinct in-memory ByteLevel BPE toy tokenizers produced 270, 300, 360 vocab entries.
2. Every shared byte span was contiguous, gap-free and within a frozen byte cap, with no partial UTF-8 scalar.
3. NFC changed exactly one source document; source and canonical hashes recorded separately.
4. Mock NLL aggregation yielded the same **0.7 BPB** in all three toy tokenizer arms despite differing token counts.
5. Duplicate score-window row rejected.
6. Missing window rejected.
7. Mutated tokenizer, target-ID and input-ID hashes separately rejected.
8. Negative and NaN NLL rejected.
9. Tiny target-token cap overflow rejected for the entire plan.
10. Mid-UTF8 byte fragment rejected.
11. Literal EOS spelling falsely returned as special target rejected rather than scored.

The generated receipt records **3 synthetic docs, 26 byte spans, 1180 source bytes / 1179 canonical bytes**, three distinct vocab sizes, all scores 0.7 and the evidence class SYNTHETIC_CPU_ONLY. No real model was scored. Source-code test coverage is limited to the draft script; Q16 source was inspected, not reexecuted here.

**No Torch:** preexisting Mac Python venv has tokenizers and NumPy but not PyTorch. This task did not install dependencies, import real checkpoint modules or call other computers. Native P1 Torch and rank128 quality are still unverified.

## 4. Next bounded, high-value tasks

1. **Finalize this new policy, without altering Q16:** review normalization, EOS literal handling, independent span resets and max-byte cap with t64-training; assign new policy and plan SHA, freeze only after approval.
2. **Use real tokenizer files only after approved access** to validate every gold doc and the named 8K/12K/16K tokenizer hashes, without accessing private text in this task. Require a common corpus plan and zero candidate-specific drops. The toy tokenizer values (270/300/360) are not measured Tensor64 vocabularies.
3. **Unblock real model scoring separately**, using authorized existing Torch inference with frozen 8/12/16K checkpoints. Record per-target NLL, checkpoint hashes, seed and code version. Model inference must not be inferred from the mock test.
4. **Compare teacher-cache coverage and quality separately**, including aligned-mask fraction per original byte, projected full-softmax mass and conditional top-K tail; only after correct projection/teacher logits are available.
5. **N64 gate:** retain measured 8K fullrank baseline, but measure and report 12/16K head, separate input, Engram hash, and useful byte throughput on physical hardware before final adoption.

**Handoff to t64-codesign and t64-training:** The task-local policy, implementation draft and 11-test receipt specify a concrete scorer that no longer conflates fixed *token* contexts with fixed *byte* contexts. They do not choose the final student tokenizer or unpause any GPU work. The next valuable step is protocol review, plan-hash extension and real-tokenizer dry-run after proper access, rather than another unconditional Qwen16 freeze.

STATUS: CONTINUE
