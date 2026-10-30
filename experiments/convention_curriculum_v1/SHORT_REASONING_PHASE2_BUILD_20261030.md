# Ultra phase 2: controlled short-reasoning student dataset and evaluation gate

**Date:** 2026-10-30. **Project:** Tensor64. **Existing mission:** `lightning-teacher-match`. **Paperclip:** SCO-309 (train-role sources), SCO-295 (native teacher scoring), SCO-302 (matched student iterations).

## Shipped in this phase

- `prepare_short_reasoning_arms_v1.py`: assistant-drafted, source-bound *visible* rationale labels for eight existing Training-lane source-summary-content-pass cases, compared with the exact same final answers in a direct arm. Four arms: `direct`, `reason_8`, `reason_16`, `reason_30`. Rationale budgets cover the actual encoded `Reason: ...\n` prefix; full output latency additionally counts `Answer:` formatting.
- Uses **the exact selected Lightning Global-mass 16K student tokenizer**, SHA-256 `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`. No alternate tokenizer is accepted.
- `verify_short_reasoning_arms_v1.py`: independently recomputes file SHA-256, candidate seals, per-arm question/previous-turn equivalence, final answer bytes/hashes, each rationale token budget, total output-token cap and evidence-role isolation.
- `test_prepare_short_reasoning_arms_v1.py`: CPU-only positive and negative fixtures for tokenizer, roles, source identity, output tampering, idempotent writes and short-rationale budget.

**Actual private dataset (verified, not training-promoted):**

`/Volumes/NVM/Tensor64-Private/working/training_panel/ultra_short_reasoning_20261030_v6/`

Contains four JSONL arm files, `PREPARE_RECEIPT.json` and `VERIFY_RECEIPT.json`. Eight paired source-family examples yield **32 records**. No source or evaluation role was reassigned. The original model-generated answers are preserved byte-for-byte across arms. The small rationale strings were drafted by this assistant in source code and are **not** stripped large-model hidden reasoning. They are proposed annotations pending factual/curriculum review. No student weights, service, GPU lease, scorer caches or locked evaluation data changed.

**Important acceptance distinction:** `paired_complete=true` and `verify.passed=true` certify only fixture structure, identity, token counts and answer equality. `eligible_for_training=false`. The eight source-summary-reviewed originals and new rationale annotations are not independently fact-checked, globally decontaminated or serialized through the actual student native EOS/assistant masks.

## Behavior to compare

Primary controlled experiment, existing SCO-302:

1. Reuse one pinned trained student initial checkpoint, tokenizer, architecture, optimizer, QAT scheme and train-family manifest. Compare direct answers with a <=8-token visible reasoning prefix. Only if signal emerges proceed to 16 and 30 tokens.
2. Three paired seeds minimum for *exploratory* signal, not final proof. Keep cumulative **supervised target token counts** equal across arms. The reasoning arms have more tokens per example; adapt sampling/step budgets rather than claiming equal compute from identical example counts. Report source repeats and total FLOPs separately.
3. Keep recurrence R=4 in the first comparison. Then compare R=3 versus R=4 with direct answers at matched parameter size and measured wall-time, testing whether depth helps independently from visible token reasoning.
4. Use a predeclared, source-family-disjoint dev set **not constructed from these train facts**, plus a separate locked confirmation role with only one prespecified look. Do not re-use v5/v6 teacher test items as novel held-out questions.
5. Report correct final answer, causal explanation correctness, false premise correction, self-contradictions, EOS, response length and first-token/wall-time. Repeat all metrics on the N64 physical INT4 runtime before promoting an arm.
6. Explanations cannot become fabricated fact memories. Compare hard-label-only versus qualified teacher soft-label controls after exact student-visible-prefix alignment; never score teacher probabilities conditioned on an omitted hidden chain-of-thought.

**Why no student launch in this phase:** Only eight reviewed source-summary cases, unresolved source-family / legacy selection/confirmation contamination receipts, native serializer/EOS/mask binding not yet proved, and SCO-302's active dependency on SCO-309. The right result of this implementation turn is a **real, token-verified preflight dataset and tests**, not a false student-quality claim from training on eight examples. Existing Training ownership, Paperclip blocker, GPU reservations and unrelated agents remain intact.

## Execute/validate again on Mac Pro

```sh
cd '/Volumes/NVM/AI Coding Projects/Tensor64/experiments/convention_curriculum_v1'
/Volumes/NVM/AI\ Coding\ Projects/Tensor64/.venv/bin/python -m unittest -v test_prepare_short_reasoning_arms_v1.py
```

Builder (choose a **new** private output directory; never overwrite the immutable receipt):

```sh
python prepare_short_reasoning_arms_v1.py \
  --reviewed /Volumes/NVM/Tensor64-Private/working/training_panel/convention_sco309_20261030/UNCLEAN_lfm_v3_content_pass_candidates_v1.jsonl \
  --sources ./starter_sources.jsonl \
  --tokenizer /Volumes/NVM/Tensor64-Private/working/training_panel/lightning16k_ce_globalmass_v1_final/tokenizer.json \
  --out /Volumes/NVM/Tensor64-Private/working/training_panel/ultra_short_reasoning_NEW_UNIQUE_DIR
```

Verify independently with `verify_short_reasoning_arms_v1.py --dir DIRECTORY --tokenizer PINNED_JSON --report DIRECTORY/VERIFY_RECEIPT.json`. The script fails closed on modified outputs or changed tokenization.

## Next data work and ownership

SCO-309 / Training: source-grounded Qwen curriculum examples already exist as 16 structurally normalized, **unclean** candidates, and existing LFM content-pass subset is eight. Audit and repair source-level entailment, factual completeness, near-duplicates and scene safety before expanding. Preserve the private original response hashes and source/fact groups. Do not turn synthetic variations of one source fact into a holdout.

SCO-295 / Data: bind approved train-only output to the native Lightning 16K tokenizer roles/EOS, exact assistant-only loss mask, context cap, projection and source-family containment. Record full hashes and residual acceptance; no duplicate GPU job.

SCO-302 / Training: use this experimental arm fixture as a reference contract for the eventual expanded, disjoint dataset and paired training command. It may generate toy fixtures now, but it must not claim a trained-model win until source and native serialization gates complete.

The independent N64 performance/quality workstream can prepare latency counters without SC64 ownership or console access. The expected extra N64 delay is **extra serialized output tokens divided by measured generated tokens per second**; do not omit the `Answer:` wrapper or fixed decoding overhead.


## Completed CPU reference token compilation

The additional `compile_short_reasoning_reference_v1.py` verifies the paired fixture again, then emits for each of the four arms:
- little-endian 16-bit token IDs,
- an exactly aligned uint8 assistant-only loss mask,
- source/fact-family-bound document spans and per-turn assistant offsets,
- a frozen file-hash manifest.

It uses 16,384 tokenizer IDs, EOS=0 and PAD=1 for the exact pinned tokenizer and enforces <=256 total serialized tokens per record. Prefix role labels are tokenized separately; the binary output is explicitly a **reference serializer**, not a validated current student's actual runtime ABI. The existing 8K `build_document_disjoint_corpus_v2.py` cannot be treated as 16K-ready, and its recorded legacy sampler limitation (assistant masks may be ignored) remains.

Private verified compilation:
`/Volumes/NVM/Tensor64-Private/working/training_panel/ultra_short_reasoning_20261030_reference_tokens_v4/`

| Arm | Records | Reference tokens | Supervised assistant/EOS tokens | Unsupervised prompt tokens |
| --- | ---: | ---: | ---: | ---: |
| direct | 8 | 385 | 194 | 191 |
| reason_8 | 8 | 459 | 268 | 191 |
| reason_16 | 8 | 494 | 303 | 191 |
| reason_30 | 8 | 557 | 366 | 191 |

The reference compiler compared the **actual masked prompt token IDs**, not just counts, and found them identical across the four arms. Each arm has immutable SHA-256 checksums for tokens, masks and document spans. These totals quantify why equal numbers of examples would **not** mean equal training positions. For a future matched ablation, Trainer must target the same cumulative supervised positions and separately report compute/FLOPs and example repeats. At most 8 records is a functional fixture, not a sufficiently powered student training corpus.

`test_compile_short_reasoning_reference_v1.py` adds six native-CPU tests for role exclusion, two-assistant dialogue masks, EOS, 256-token cap and compiled doc offsets. **20 relevant tests pass total**, including the earlier 8 preparation integrity and 6 offline inventory tests.

**Promotion gate remains explicit:** `training_ready=false`, `sampler_assistant_mask_consumption_proven=false`, `serializer_consumer_proven=false`, `source_disjointness_proven=false`. The builder did not create a queue job, load a model or touch GPUs.
