# Tensor64 Assumptions Register

Seeded 2026-10-18 from the decision ledger and the two Sol reviews; refreshed against the latest owner decisions recorded in the ledger. This is a decision-facing index, not a second research library. External source notes and preserved papers live in the local-only repository at /Volumes/NVM/t64-ml-research.

Evidence labels follow the research brief: MEASURED = Tensor64 observation; CLAIMED = external paper, report, or model-card result; DERIVED = arithmetic from stated inputs; HYPOTHESIS = proposed transfer or setting. Owner direction is labeled separately from evidence. Status values are Holds, Challenged, or Retired.

## A-001 — The working target is a small dense looped backbone (measured 11.4M unique params) with a large hashed n-gram table

- **Current position:** The research brief's target is about 25M dense parameters plus an approximately 100M-parameter INT4 hashed n-gram table, intended for N64 cartridge SDRAM execution. Correction 2026-10-19 (ledger, brief 068f2eb): the current recipe (L255) measures 11.4M unique dense params; '25M' counted the 3 physical layers once per loop (x4). Engram table 67.1M (1x rows) / 100.7M (1.5x rows).
- **Evidence:** Owner-provided project constraint; not a literature result or completed end-to-end hardware result.
- **Status:** Holds as the research target.
- **Would change if:** The owner changes the target or a measured quality/latency/memory frontier shows the design cannot meet its goals.

## A-002 — Keep the 8,192-token vocabulary fixed during the current architecture freeze

- **Current position:** Use the frozen student tokenizer while comparing data and training changes.
- **Evidence:** Owner/project constraint in the research brief and Sol's senior strategy review.
- **Status:** Holds.
- **Would change if:** A separately scoped tokenizer comparison shows an evaluated improvement large enough to justify retraining and deployment changes.

## A-003 — Keep the current lookup geometry for the v3 N64 port

- **Current position:** INT4 values, 1.5x rows, 4x64 heads, and n-gram orders 2+3 remain frozen; WSD is now the default schedule.
- **Evidence:** Decision ledger lines 122–123 and 126. The fixed-set 1.5x-row result replicated; head-geometry sweeps did not establish a better option.
- **Status:** Holds as the current implementation choice.
- **Would change if:** A pre-registered, paired comparison on fixed validation and deployment measurements reverses the result or identifies a material failure.

## A-004 — The 1.5x INT4 row result generalizes beyond fixed-set likelihood

- **Current position:** Do not assume this. Fixed-set general NLL improved in two paired seed comparisons, but free-form gains did not replicate.
- **Evidence:** MEASURED. Ledger lines 122–123: mean fixed-set gain about 0.017 NLL; free-form scores moved in opposite directions across the two pairs.
- **Status:** Challenged.
- **Would change if:** A source-disjoint evaluation with paired seeds shows consistent improvement on factuality, free-form quality, and deployment cost.

## A-005 — INT4 table values are quality-equivalent to INT8 values

- **Current position:** The fixed-set INT4-versus-INT8 difference is about +0.005 NLL, comparable to the current 0.006 two-run spread; this does not establish broad quality parity.
- **Evidence:** MEASURED, ledger line 122; Sol senior strategy review also cautions that good perplexity alone does not establish knowledge retention.
- **Status:** Challenged.
- **Would change if:** Paired factual and general evaluations with a stable noise estimate establish parity or a meaningful gap.

## A-006 — WSD with a 10% linear cooldown is a useful default

- **Current position:** Adopt WSD and preserve stable pre-decay checkpoints for new arms.
- **Evidence:** MEASURED fixed-set NLL 3.1499 for L249c versus 3.1766 for L240, with cooldown as the schedule change; see ledger lines 119 and 122. MiniCPM v3 reports a CLAIMED 10% decay for its 36M setup; SmolLM2 v1 uses CLAIMED 20% decay in its 135M/360M recipe. See the [MiniCPM note](/Volumes/NVM/t64-ml-research/library/notes/2024-minicpm-wsd.md) and [SmolLM2 note](/Volumes/NVM/t64-ml-research/library/notes/2025-smollm2.md).
- **Status:** Holds as a Tensor64 default; Challenged as a universal optimum.
- **Would change if:** A paired schedule replication or a different target endpoint materially reverses the gain.

## A-007 — Repeating the same factual examples is an effective way to increase factual capacity

- **Current position:** Do not increase the facts share by simple repetition; broader exposure should use diverse, grounded views if tested.
- **Evidence:** MEASURED L249a: tripling the facts share from 16% to 48% worsened general and held-out factual loss. Sol's strategy review says controlled knowledge-capacity literature motivates signal/exposure studies, not blind repetition.
- **Status:** Retired for the tested repetition method.
- **Would change if:** A matched experiment with fact-set diversity and fixed exposure shows improved held-out factual retrieval.

## A-008 — The clean-data milestone is 50B unique tokens

- **Current position:** Build toward 50B unique screened tokens before treating a 10B-token run as representative of fresh-data training.
- **Evidence:** Owner decision recorded in the 2026-10-18 12:55 PDT ledger entry; the earlier 5B initial target in Sol's recommendation is superseded.
- **Status:** Holds as owner direction.
- **Would change if:** The owner updates the target after measured source yield or training results.

## A-009 — Build one 150B-token screened superset and select deterministic run views

- **Current position:** The owner selected a 150B-token superset, with 50B first, per-document metadata, and deterministic run views. The current label plan records education quality (0–5), assistant-likeness (0–3), persona/refusal flags, and an old-language score for later view selection. A 10–20% DCLM score-2 view versus a high-score control is an adopted experiment proposal, not an established mix.
- **Evidence:** Owner decisions in the 2026-10-18 13:25 and 13:55 PDT entries and the 14:20 PDT research update. This is a data-system direction, not yet a verified corpus yield or validated classifier.
- **Status:** Holds as owner direction.
- **Would change if:** Admission receipts show source coverage, quality, or storage constraints that require a revised plan, or the owner changes scope.

## A-010 — Current English data policy excludes code, math, non-English, and refusal text, while retaining persona material

- **Current position:** Keep persona/roleplay text with a persona marker; add conversational English and reference/how-to sources. Exclude code, math, non-English, and refusal text. The Sol review flags a likely reasoning cost from excluding code and math, but it is unmeasured on Tensor64 and does not change the owner's policy.
- **Evidence:** Owner decisions in the 2026-10-18 13:25 and 13:40 PDT ledger entries.
- **Status:** Holds as current data policy.
- **Would change if:** The owner changes policy after repeated audits or measured quality regressions.

## A-011 — Engram's reported gains predict a similar gain for Tensor64

- **Current position:** Engram supports the mechanism, but its large-model results do not establish transfer to Tensor64's 11.4M-unique-param looped backbone or INT4 table.
- **Evidence:** CLAIMED in Engram's paper; reviewed in Sol's memory/data review and preserved in the [Engram note](/Volumes/NVM/t64-ml-research/library/notes/2026-engram.md). Tensor64 evidence is separate and specific to its fixed-set row comparison. The 2026-10-18 14:20 PDT ledger adopts three candidate checks: injection location at fixed lookup count; a same-fresh-data, same-SFT core-only control plus memory-muting evaluation; and a reduced-route Lngram-style pilot under a fixed cartridge byte/read budget.
- **Status:** Challenged as a direct transfer claim.
- **Would change if:** A pre-registered Tensor64 experiment reproduces the gain on held-out data and the intended memory path.

## A-012 — Qwen3.8-Next confirms that an Engram-like n-gram table is used in a released model

- **Current position:** The exact released name is Qwen3.8-Flash-Next. Official materials report a 20M-entry bigram/trigram embedding table at layer 2, with 51B table parameters stored off accelerator beside 6B active model parameters; the placement sweep selects layer 2. The report says table optimization uses Adam without weight decay, while K/V projections use Muon. This is a mechanism-level analogue, not evidence of identical internals or Tensor64-scale transfer.
- **Evidence:** CLAIMED by the official Qwen report/model card; see the [Qwen source note](/Volumes/NVM/t64-ml-research/library/notes/2026-qwen38-flash-next.md).
- **Status:** Holds for the existence of the mechanism; transfer is unproven.
- **Would change if:** A report or pinned release artifact contradicts the n-gram memory description.

## A-013 — Gemma 3n PLE is another token-indexed capacity mechanism, not lexical n-gram retrieval

- **Current position:** PLE indexes per-layer embeddings by token identity and gates them with hidden state. It is relevant to auxiliary capacity and offload, but differs from Engram-style contextual n-gram keys.
- **Evidence:** Source-derived behavior from pinned Gemma code and CLAIMED Google documentation; see the [Gemma PLE note](/Volumes/NVM/t64-ml-research/library/notes/2025-gemma-3n-ple.md).
- **Status:** Holds.
- **Would change if:** The implementation or a later primary source shows n-gram-conditioned addressing in Gemma 3n PLE.

## A-014 — Large-model memory results establish an N64 memory/latency outcome

- **Current position:** They do not. Host-memory offload measurements and large-model training results do not establish SC64 PI timing, N64 cartridge behavior, or end-to-end Tensor64 quality.
- **Evidence:** CLAIMED primary-source results in the local library; MEASURED N64 evidence is tracked separately in assigned hardware records.
- **Status:** Retired as an inference rule.
- **Would change if:** A reproducible Tensor64 end-to-end measurement connects the exact model/table implementation to the physical memory path.

## A-015 — Cross-tokenizer logit KD is ready for the current student

- **Current position:** Keep it out of the current run until vocabulary alignment, scoring cost, and cache requirements are established.
- **Evidence:** Sol's senior review: the 8,192-token student vocabulary is not established as compatible with the teacher; truncating logits by index is invalid. MobileLLM-Pro reports a CLAIMED +4.4-point average from FLOP-aligned full-logit KD, but its student and Llama 4-Scout teacher share a 202,048-token vocabulary; this does not resolve Tensor64's cross-vocabulary mapping/cost. See the [MobileLLM-Pro note](/Volumes/NVM/t64-ml-research/library/notes/2025-mobilellm-pro.md). The review recommends a bounded compatibility/cost audit before a pilot.
- **Status:** Challenged.
- **Would change if:** A validated alignment method and teacher-forced cost estimate show that a small pilot is feasible.

## A-016 — Current prompt-strict and factual metrics are forecasts of general assistant ability

- **Current position:** Treat the MC600 >=0.28 gate and the 15% first-arm prompt-strict target as operational screening criteria, not literature-derived guarantees or significance tests.
- **Evidence:** Sol's senior strategy review, the current ledger, and the [BabyLM note](/Volumes/NVM/t64-ml-research/library/notes/2024-babylm-second-challenge.md), which reports at most 58.4% on hidden EWoK world knowledge for the 100M-word challenge. The same review recommends paired examples, multiple seeds for finalists, and an untouched confirmation set.
- **Status:** Challenged as a generalization claim.
- **Would change if:** Larger source-disjoint evaluations with paired uncertainty establish predictive validity.

## A-017 — Gemma 3n E2B has an unambiguous published raw-parameter count

- **Current position:** The saved Google developer guide says 5B total parameters, while the saved Hugging Face model card says 6B.
- **Evidence:** CLAIMED in two preserved model materials; source comparison is documented in the [Gemma PLE note](/Volumes/NVM/t64-ml-research/library/notes/2025-gemma-3n-ple.md).
- **Status:** Challenged.
- **Would change if:** A primary model configuration or an explanatory erratum reconciles the counts and defines which components each includes.

## A-018 — TinyStories results establish open-domain factuality and assistant ability near 25M parameters

- **Current position:** They do not. TinyStories evaluates a narrow synthetic story domain with a GPT-4 grader; its own paper reports that a 1M model fails tested factual prompts while larger models perform better on that constrained distribution.
- **Evidence:** CLAIMED in TinyStories v2; see the [TinyStories note](/Volumes/NVM/t64-ml-research/library/notes/2023-tinystories.md).
- **Status:** Challenged.
- **Would change if:** An 11.4M-unique-param (looped) Tensor64 model performs on frozen source-disjoint open-domain factual and assistant evaluations.

## A-019 — Gutenberg should be admitted as a flagged family with view-level modernity filters

- **Current position:** Admit PG-19 as a separate flagged family (1612–1918). The default view rule is publication year >=1850 and archaic-word score <3 per 1,000 words, with a <=4% cap per view; the ledger reports this keeps 71% of words. A stricter LLM archaic-language threshold may be tried later.
- **Evidence:** Owner decision in the 2026-10-18 13:55 PDT ledger entry. These are operational view rules, not measured evidence that the retained text matches modern English quality or assistant use.
- **Status:** Holds as current owner direction; quality transfer remains unverified.
- **Would change if:** Sample review or later labeling shows the filter retains unsuitable material, corpus statistics change, or the owner revises the view rule.

## A-020 — Current first 10B training run is not a fresh 10B-token corpus test

- **Current position:** Start the owner-directed first 10B-token run on G1 when its receipt lands; the current plan contains about 5B unique tokens, so the run is expected to revisit data. Interpret results with that exposure in mind.
- **Evidence:** Owner decision in the 2026-10-18 13:55 PDT ledger entry; the unique-token estimate is recorded there as a planning figure pending the G1 receipt.
- **Status:** Holds as current run plan; exact data exposure remains pending receipt.
- **Would change if:** The G1 receipt reports a materially different unique-token count or the owner changes the run plan.

## A-021 — Tensor64 is the first small language model with lookup memory

- **Current position:** Do not claim this. Over-Tokenized Transformer reports modulo-hashed hierarchical n-gram input embeddings, and product-key memory predates Tensor64 as a learned-addressing design. These are different lookup mechanisms and scales, so novelty claims need a narrower, evidence-defined scope. The combination of a small looped model, INT4 memory, and a real N64 cartridge path remains a potentially distinctive system property, not a verified first claim.
- **Evidence:** The 2026-10-18 Sol review and primary-source notes for [Over-Tokenized Transformer](/Volumes/NVM/t64-ml-research/library/notes/2025-over-tokenized-transformer.md), [Product Key Memory](/Volumes/NVM/t64-ml-research/library/notes/2019-product-key-memory.md), and [PKM for pretrained LMs](/Volumes/NVM/t64-ml-research/library/notes/2020-large-product-key-memory-plms.md). The former reports a 2.4M-parameter synthetic CFG case plus large hashed-input tables; the PKM papers study learned query/key retrieval.
- **Status:** Challenged.
- **Would change if:** A scoped primary-source comparison defines “small,” “lookup memory,” model scale, precision, and hardware requirements, then verifies that no earlier work meets that exact scope.

## A-022 — Falcon-H1-Tiny's short DPO gain predicts the Tensor64 DPO result

- **Current position:** Falcon-H1-Tiny reports IFEval 50.11 before DPO and 66.08 after DPO for its SFT-pretraining English model, while more than one DPO epoch degraded other results. This supports a one-epoch comparison, not a Tensor64 outcome forecast.
- **Evidence:** CLAIMED in the [Falcon-H1-Tiny note](/Volumes/NVM/t64-ml-research/library/notes/2026-falcon-h1-tiny.md); the Tensor64 teacher-SFT-to-one-epoch-DPO plan is separate.
- **Status:** Challenged as a transfer claim.
- **Would change if:** A paired, source-disjoint Tensor64 pre/post-DPO study reproduces instruction-following gains while preserving factuality and other quality measures.

## A-023 — Falcon-H1's memorization-window estimate establishes a safe repetition rule for Tensor64

- **Current position:** It does not. The report estimates 100–500 GT for FalconMamba-7B and linearly projects about 5 GT for a 100M model; the authors characterize the method as early-stage. It does not validate the exposure pattern in Tensor64's first G1 run.
- **Evidence:** CLAIMED in the [Falcon-H1-Tiny note](/Volumes/NVM/t64-ml-research/library/notes/2026-falcon-h1-tiny.md), “Data Strategy.”
- **Status:** Challenged.
- **Would change if:** A matched Tensor64 study separates repeat exposure from unique-data growth and measures held-out loss, factuality, and memorization effects.

## A-024 — Gemma 3 270M QAT establishes INT4 quality for Tensor64

- **Current position:** It does not. Gemma 3 270M makes qualitative BF16/INT4 claims for an embedding-heavy 270M model and its released QAT checkpoint needs a separate Q4_0 conversion. MobileLLM-Pro reports large 1B mobile-model QAT-vs-PTQ aggregate differences, but its CPU/accelerator quantizers, training budget, and lookup path do not match Tensor64. Neither source establishes N64 behavior or a paired Tensor64 comparison.
- **Evidence:** CLAIMED in the [Gemma 3 270M note](/Volumes/NVM/t64-ml-research/library/notes/2025-gemma3-270m.md) and [MobileLLM-Pro note](/Volumes/NVM/t64-ml-research/library/notes/2025-mobilellm-pro.md).
- **Status:** Challenged as a transfer claim.
- **Would change if:** A paired test on Tensor64's dense weights and table uses the target quantizer and measures both quality and deployment behavior.

## A-025 — A high DCLM education-score cutoff is optimal for Tensor64

- **Current position:** This is unproven. The owner has adopted a 10–20% policy-clean score-2 view against a high-score control to test style/domain diversity; the proposal has no outcome yet. The pinned viewer preview confirms score-2 rows are present (779,950 of 1,135,674 exposed rows), but the response is partial and does not establish the full-corpus distribution. The card's 360M gains are not uniform across tasks, and its 360M threshold still differs between `>3` prose and a `>=3` example.
- **Evidence:** The 2026-10-18 Sol review plus the [pinned DCLM-Edu card note](/Volumes/NVM/t64-ml-research/library/notes/2025-dclm-edu-card.md), preserved card/figures, and viewer metadata/statistics. The score-2 comparison should preserve the same token budget, source-disjoint evaluation, and relevant domain accounting; do not treat preview proportions as the full corpus.
- **Status:** Challenged as an established optimum; active experiment proposal.
- **Would change if:** A matched view comparison shows that score-2 material consistently improves or harms held-out language quality and assistant usefulness; keep score-3 inclusion as a data-construction detail to verify from the exact pinned pipeline.

## A-026 — SmolLM3's reported instruction-following and reasoning results predict Tensor64 quality

- **Current position:** Do not assume transfer. SmolLM3 is a 3B model with a reported 11.2T-token multi-stage recipe, reasoning/context mid-training, SFT, and APO. Its IFEval values are author-reported; the material does not isolate the contributions of scale, data, or post-training, and its training mixture differs from Tensor64's policy.
- **Evidence:** CLAIMED in the pinned SmolLM3 card and official report; see the [SmolLM3 note](/Volumes/NVM/t64-ml-research/library/notes/2025-smollm3.md). The source's 11.2T headline and separately described 100B context phase have an unresolved accounting boundary; do not add the phase twice.
- **Status:** Challenged as a transfer claim.
- **Would change if:** A controlled Tensor64-scale evaluation establishes instruction-following and reasoning outcomes under its own tokenizer, data policy, and held-out evaluation, with post-training stages compared on matched checkpoints.

## A-027 — The small GPT-2 SFT-DPO study establishes a broad DPO benefit for tiny assistants

- **Current position:** Do not assume this. The 124M GPT-2 study uses label-derived correct/incorrect preferences for paraphrase classification and Shakespeare sonnet continuation. Its best classification difference is small, and each configuration was run once; neither task is a broad assistant instruction-following evaluation.
- **Evidence:** CLAIMED in the paper's Tables 5–8 and §5.4.4; see the [small SFT-DPO note](/Volumes/NVM/t64-ml-research/library/notes/2026-small-sft-dpo-study.md). The separate [Falcon-H1-Tiny note](/Volumes/NVM/t64-ml-research/library/notes/2026-falcon-h1-tiny.md) provides another model-specific, unreproduced DPO result, not a transferable effect size.
- **Status:** Challenged as a general DPO claim.
- **Would change if:** A paired, repeated Tensor64 SFT/DPO comparison on source-disjoint assistant prompts shows reproducible gains without degrading factuality or other target quality dimensions.

## Seed sources

- [Current decision ledger](ULTRA_DECISION_LEDGER.md), especially the 2026-10-18 entries through 14:20 PDT.
- [Sol senior strategy review](2026-10-18_senior_strategy_review_sol_v1.md).
- [Sol conditional memory/data review](2026-10-18_memory_and_data_sota_review_sol_v1.md).
- [Preserved local ML research index](/Volumes/NVM/t64-ml-research/INDEX.md).
- [BabyLM second-challenge note](/Volumes/NVM/t64-ml-research/library/notes/2024-babylm-second-challenge.md).
- [Falcon-H1-Tiny note](/Volumes/NVM/t64-ml-research/library/notes/2026-falcon-h1-tiny.md).
- [Gemma 3 270M note](/Volumes/NVM/t64-ml-research/library/notes/2025-gemma3-270m.md).
- [Over-Tokenized Transformer note](/Volumes/NVM/t64-ml-research/library/notes/2025-over-tokenized-transformer.md).
- [Product Key Memory note](/Volumes/NVM/t64-ml-research/library/notes/2019-product-key-memory.md).
- [PKM for pretrained LMs note](/Volumes/NVM/t64-ml-research/library/notes/2020-large-product-key-memory-plms.md).
- [DCLM-Edu card note](/Volumes/NVM/t64-ml-research/library/notes/2025-dclm-edu-card.md).
- [SmolLM3 note](/Volumes/NVM/t64-ml-research/library/notes/2025-smollm3.md).
- [Small SFT-DPO study note](/Volumes/NVM/t64-ml-research/library/notes/2026-small-sft-dpo-study.md).
