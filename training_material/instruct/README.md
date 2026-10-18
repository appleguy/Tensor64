# Tensor64 English-only Instruction SFT (2026-10-15)

**Lane M. Owner requirement (superseding mixed-domain proposals): NO code, mathematical training material, or non-English text may be admitted to new training.** Applies to prompts, targets, system messages, data augmentation/teacher examples, SFT, DPO and any new pretraining corpus. Do not reinterpret "English-only" as "English-labelled". Favor false rejection over allowing suspect samples. This is an intentionally **research-only**, unreleased corpus.

## Current implementation and boundaries

- `acquire_instruct_sources.py` downloads a bounded set of raw Hugging Face assets with pinned full repository SHAs, exact file SHA256 and upstream declared licenses under **Mac-private** `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/raw`. Never point a trainer at raw archives.
- `filter_english_sft.py` constructs user/assistant conversations, OASST rank/review-filtered message chains, rejects code/math/non-English/uncertain language/PII, imposes conversation length limits, and splits by full upstream OASST tree or normalized prompt group. Exact conversation duplication is removed; source-level train/test boundaries are preserved. Every turn with sufficient text must pass an English detector, and the aggregate must pass; non-ASCII alphabetic text is rejected. The implementation is **conservative heuristic**, not a perfect non-English/code/math classifier.
- `verify_clean_sft.py` independently loads SHA-pinned candidate outputs, checks conversation layout, deterministic policy and train/heldout group isolation, and scans all accepted text again. A report of this stage is **necessary but insufficient** for training approval; evaluate semantic contamination and sample quality before trainer ingestion.
- `test_english_sft.py` exercises the important negative-case filtering behavior. Run with private isolated Python installed with `pyarrow==26.0.0` and `lingua-language-detector==2.2.0`; do not alter system or resident Python.

New sources with pinned private manifests: Databricks Dolly 15k (CC BY-SA 3.0), OpenAssistant OASST1 (Apache-2.0), HuggingFaceH4/no_robots (CC BY-NC 4.0), and Ai2 Tulu3 personas instruction-following (ODC-BY with upstream usage caveats). **Model/dataset repo-license is not a grant covering all third-party or synthetic examples.** For private noncommercial Tensor64 research, these sources are candidates; do not release model or redistribute text without separate per-source rights clearance.

Existing **8.20 GB** pinned corpus includes SmolTalk (Apache-2.0) and UltraChat (MIT) raw data. These are valuable additional SFT candidates but are NOT clean by virtue of their licenses and must pass the same independent filter. Pythia/OLMo/SmolLM2 full pretraining mixes can contain code/math/non-English and must NEVER be copied whole into this admission path. The older Python-Edu shard holds metadata, not program text; exclude it regardless.

## Completed small private reproducibility pilot

- Six new raw data files from four families: **104,899,277 bytes** downloaded and individually SHA verified.
- Full 20% source-wide deterministic sample (v1) admitted 8,513 training + 592 heldout conversations; second-stage **v2** conservatively excluded a further 514 examples, leaving **8,036 training + 555 external heldout**.
- `clean_v4_strict` was independently verified: **all 8,591 retained conversations re-scanned**, no detected code/math/non-English violations under the frozen v2 heuristic, no exact conversation duplicates, no train/heldout group overlap.
- A private compiled dialogue-only document-disjoint corpus was successfully built from the retained training split, preserving the original frozen 8192-token tokenizer: **2,658,088 train tokens + 79,220 builder-validation tokens; 2,137,165 assistant-target tokens**. The six generated token, mask and document-span files all passed independent SHA/length and mask-byte verification. Compiled `build_manifest.json` SHA-256: `e6db675692cb09bbbbc58d6bb9747457e1499abf87883914a0b9d3582ccf91bd`.
- Raw, filtered, QA receipt, source manifests and compiled output all live privately in `/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/`. **No GPU job launched; no E: transfer.** Full report: `docs/research_notes/2026-10-15_english_only_sft_acquisition_and_training.md`.
- These are **heuristically screened private research candidates**, not guaranteed completely free of subtle math/code/non-English content, not semantically decontaminated against all locked evals, not rights-cleared for public distribution and not admitted to GPU training.

## New mandatory admission steps (no autonomous heavy job)

1. Finish acquisition with raw SHA receipts. Strictly separate archives from normalized candidates. Check every record's user/system/assistant text, not only user prompts.
2. Run negative tests. Freeze script SHA, detector language list, sampling fraction, language/topic exclusions, dataset/source revisions and output SHA. Independently validate all accepted examples (not just a sample); review a stratified batch with the owner/coordinator.
3. Construct a **new dialogue-only** v2 document-disjoint corpus with the repository's `build_document_disjoint_corpus_v2.py`, pinned original 8192 BPE tokenizer, source-group split, assistant-only loss masks, and independent heldout exclusions. Reject a corpus missing the explicit clean-policy receipt at training time.
4. Train only after admission to the existing Windows-native **one-GPU** WRX80 queue, respecting live work and all disk free-space thresholds. No raw dataset transfer to E: currently: E: was ~25 GiB free. Keep saved checkpoint copy/hash and original training/eval records.
5. Matched small SFT pilots: (A) curated natural dialogue only; (B) same tokens but add human-written Dolly/No Robots/OASST; (C) add Tulu IF. Fix seed/tokenizer/model/optimizer/sampling epochs, compare common English-only heldout NLL plus full 48×128 responses, instruction-following accuracy, coherence, repetition, and style. Compare at multiple seeds for survivors. Stop/reject any run that does not preserve zero code/math/non-English filter contract.

**Priority:** New user instruction supersedes `experiments/t64_quality/open_slm_repro_pilot_specs_v1.json`, now explicitly blocked. That R0/R1 92/8 and 70/30 reasoning pilot cannot be used: the reasoning corpus is not certified math-free. Existing WRX80 long CUDA queue is currently running on legacy English/facts data that has NOT passed this stricter policy. Do not describe older training as clean; coordinating/preserving the active checkpoint is required before changing the autonomous queue schedule. No active GPU job was interrupted by this work. This report does NOT claim current historical jobs conform.

## Training knowledge gained from reproducible open SLMs

1. **Pythia** and **OLMo** have unusually explicit checkpoint/data-order reproducibility. Replicate their deterministic training sanity checks locally; don't ingest the original Pile or OLMo general mixture under this clean-data policy.
2. **SmolLM2** teaches staged data quality and mixing, while its Nanotron final/pre-decay states preserve optimizer context; the existing pinned source repo includes the 135M training config. Use the optimizer/seed/logging disciplines, not unfiltered math/code data.
3. **MobileLLM-R1** provides stage-specific pretrain, midtrain and SFT mixes. The blend is a control variable; better curricula require matched budgets and independent evaluation. Do NOT confuse public source percentages with exact original data order.
4. **Tulu 3** discloses post-training datasets and recipes but its full SFT mix includes substantial math, code, multilingual and potentially restricted synthetic material; use only vetted instructional subsets plus row-level gates.
5. **Anthropic HH-RLHF** dataset authors warn explicitly against using the preference corpus directly for dialogue SFT. Do not ingest it as instruction targets. **WildChat-1M** contains many languages and de-identified user conversations: low-priority until PII, consent, language and content review.

## Immediate coordinator message

On principal coordinator resumption, read this document before queuing new training. Do not enqueue superseded reasoning pilot or use unscreened data in any new research training. Do not change active L-series job state mid-run. Block future noncompliant admissions, then prioritize already-trained L200/L210b clean English SFT in serial order once filters and heldout gates pass. Avoid new schedulers/daemons. For N64 quality, evaluate character, helpfulness and recall, not math/code ability.

## Owner rule 2026-10-16: no refusal / safety-behaviour dialogues (applies to every newly admitted SFT set)

Drop the WHOLE dialogue if any assistant turn refuses, deflects or moralises, or if the dialogue exists to elicit refusals / red-team:
"I can't/cannot/won't help with ...", "I'm sorry, but ...", "I must decline", "As an AI (language model) ...", AI-limitation disclaimers
("I don't have personal opinions", "I can't browse"), policy/guideline mentions, unsolicited safety warnings and disclaimer boilerplate
("it is important to note/remember/be aware ...", "not a substitute for professional advice"), "consult a professional" boilerplate,
crisis-line/emergency redirects, "I'd rather not", deflect/redirect phrases, assistant identity/vendor claims, role-play persona
instructions, and user-side jailbreak / harmful-request / refusal-elicitation / "who made you" prompts.
Genuine factual uncertainty ("I'm not sure", "I don't know", "it is unclear") is deliberately NOT matched (the eval has an uncertainty category).
Implementation: `refusal_filter.py` (named patterns -> countable drop reasons; extends the REFUSAL_PATTERNS of
`experiments/t64_quality/filter_existing_assistant_sft.py`), applied by `screen_existing_sft_v1.py` to SmolTalk, UltraChat and the
previously accepted `clean_v4_strict` rows. Counts by pattern, 30-kept / 30-dropped manual spot checks and false-positive findings are in
the Lane M note `docs/research_notes/2026-10-16_lane_m_models_quality.md`.

## Owner persona policy change 2026-10-18 (pretraining corpus; review regularly)

Owner selector 2026-10-18 (relayed by the T64 Lead): "Please don't filter out persona." Persona / roleplay-style text is no longer excluded from the
**pretraining** corpus screen (G1/G2, `g1_screen_v1.py`, screen variant `persona-flag-v2`); such documents are admitted and carry a per-document
`persona_marker` flag so a training view can include or exclude them. Refusal text, code, mathematics and non-English stay excluded. The earlier
persona exclusion in the pretrain marker scan (928 FineWeb-Edu + 126 Cosmopedia G1 rejects) is re-admitted when a document passes every other rule
(refusal-rejected documents stay out). The SFT rules above are unchanged unless the owner extends this change. **Review item:** "persona policy"
row on the owner review list; revisit regularly.

## Existing-download expansion (Lane M, 2026-10-16)
`screen_existing_sft_v1.py` screens the EXISTING SmolTalk shard 0 (115,057 dialogues) and UltraChat shard 0 (69,289) without re-downloading:
structure -> code/math subsource exclusion (self-oss-instruct) -> system turns -> length (<= 9000 chars, <= 8 turns) -> refusal rule above ->
`filter_english_sft.filter_text` (English-only ASCII, code, math, PII, per-turn lingua) -> contamination vs the 48 locked prompts and the
700 factual-likelihood items (exact normalised phrase + 8-gram) and the external SmolTalk test first-prompt SHA lock -> exact + normalised-first-prompt dedup.
Verify with `verify_clean_sft.py` (also rescans refusal rules), then `compile_clean_sft.py`.
