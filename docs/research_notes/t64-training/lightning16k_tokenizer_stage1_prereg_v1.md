# Lightning 16K tokenizer match — Stage 1 preregistration

Written: {{dt}}. Status: preregistration only; no candidate-specific measurement has run. The teacher comparison remains **UNCLEAN** until the item-level train/selection/confirmation/lockbox receipt exists. This note does not close that hold.

## Question and scope

Choose the 16,384-entry tokenizer drawn from the Lightning teacher vocabulary that makes the teacher easiest to adapt to, while reporting the N64 bytes-per-token cost. Stage 1 covers tokenizer construction, Q16 re-encoding, byte-boundary alignment, the Stage A teacher-mass diagnostic, and Dory copy-only T0. No training, optimizer updates, or GPU work is part of this stage.

The existing reference tokenizer is `rebuilt16k_nemotron35_lightning.json`, SHA-256 `1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db`. The existing baseline Dory result is HOST CPU, four threads, BF16 compute with MXFP8 weights exact-dequantized, two loops: native 0.9885 vs copy-only T0 1.3575 bits/byte on the same 16-document Stage A subset, a +0.369 gap. Treat those as existing reference numbers, not a new measurement. The prior whole-panel alignment result is HOST CPU: 85.52% aligned and 14.48% unaligned rows. The earlier Q16 re-encode manifest contains 219,260 train documents and is the pre-exclusion export; it is not an eligible vocabulary-ranking input.

## Candidate set (three alternatives plus the reference)

Every candidate has exactly 16,384 entries, keeps the reference tokenizer's full byte-coverage token set and the shared-special policy, and uses the Lightning teacher vocabulary for ordinary pieces. Teacher EOS 2 maps to student end-of-text 0. Student pad 1 receives no teacher mass. Candidate JSON and token-ID outputs stay under `/Volumes/NVM/Tensor64-Private/working/training_panel/lightning16k_tokenizer_stage1_v1/`; do not put token strings, text, or private corpus material in Git.

1. **Reference-1888** — current tokenizer SHA above; baseline only.
2. **Global-mass** — retain the protected byte/special set, then fill remaining slots with Lightning teacher tokens by descending occurrence count in the eligible Q16 train text. Ties use ascending teacher token ID. This is teacher-token occurrence coverage, not softmax probability mass.
3. **Merge-closed** — rank by the same eligible-train occurrence count, but admit a compound token only when its complete transitive Lightning BPE merge ancestry fits in the remaining vocabulary budget. The emitted merge list is restricted to selected outputs. Preserve the protected byte/special set. If an exact-size, byte-complete vocabulary cannot be made without breaking ancestry closure, record this candidate as failed; do not relax the rule.
4. **Group-balanced-mass** — retain the protected set, then fill remaining slots by descending unweighted mean of each source group's normalized Lightning-token occurrence frequency in the eligible Q16 train mix. Group names and membership come only from the pinned Q16 train manifest. Ties use ascending teacher token ID.

The ranking source is train-only. Do not use the Q16 selection split, Stage A/B, locked prompts, confirmation, or lockbox text to select candidate tokens or merge rules. Exclude the 297 unique current-Q16 train candidates from the reproduced M1/M3 scan before ranking. A separate earlier General-root scan verified 178 train and four validation documents with true locked-prompt text, but the available handover artifacts do not map those 178 train hits to current Q16 rows. Do not treat them as 178 verified Q16 exclusions or treat the current clean-membership digest as excluding them. Before any candidate ranking, require a reproducible keyed-HMAC crosswalk from the legacy hits to current Q16 train/selection membership; if it is unavailable, stop candidate-specific ranking and record the blocker. Keep validation, selection, Stage A/B, confirmation, and lockbox material out of training and token selection. Join only through the existing keyed-HMAC membership pipeline; never print or copy the HMAC key, raw document hashes, snippets, or text. The disjointness hold remains open even after the current 297 rows are excluded.

## Frozen measurements

For each candidate, verify exactly 16,384 entries, full byte coverage, shared-special mapping, and document-level decode/re-encode round-trip against every pinned source document SHA. Store only token IDs, hashes, counts, and aggregate metrics.

- **Eligible Q16 train mix (HOST CPU):** documents, tokens, UTF-8 bytes, bytes per non-special token, and teacher-token occurrence share outside the candidate subset. This occurrence share is a training-only vocabulary-selection diagnostic; do not label it teacher probability mass.
- **Stage A panel (HOST, teacher inference route recorded separately):** aligned-row share from cumulative UTF-8 byte-end equality between student and teacher tokenization; bytes per non-special token; and teacher softmax probability mass outside the exact candidate subset. Report the 64-document full panel and the currently unflagged panel separately, per document and pooled. The probability-mass measure requires real full teacher logits on the fixed windows. If no validated logits are available, leave it `UNMEASURED`; do not substitute token counts or vocabulary overlap.
- **Dory copy-only T0 (HOST CPU):** same 16-document Stage A subset, bytes, 1,024-byte windows and BOS/reset policy as the existing baseline. Copy exact embedding/head/per-token-scale rows by token match, run no training, and report native and T0 bits/byte plus paired per-document gaps and a document-bootstrap 95% interval. Report full and currently unflagged panels. Higher bytes/token means fewer generated tokens per sentence on the N64, and that cost stays visible beside quality.

Candidate creation and Q16 statistics use only the eligible train view. Stage A and the 16-document Dory subset are evaluation-only. Report the full panel and the currently unflagged panel; “unflagged” means only absent from the enumerated sidecars and is not a clearance.

## Recommendation rule

A tokenizer failing byte coverage, exact round-trip, special mapping, or (for Merge-closed) ancestry closure is ineligible. Among eligible candidates, prefer the smallest paired full-panel Dory T0 gap to native Dory only when its paired 95% bootstrap interval supports an improvement over Reference-1888. If none does, recommend Reference-1888 and report that no alternative demonstrated an easier copy-only transfer. For close or non-dominating candidates, show the Pareto tradeoff in teacher mass retained, aligned-row share, Dory gap, and bytes/token; do not compress these into an unregistered weighted score. The Stage A teacher-mass result is a separate direct check, not a substitute for Dory T0.

## Execution and stop rules

Mac only, CPU only: three threads at nice 10; no Metal/MPS and no concurrent heavyweight model load. Dory T0 runs alone after its input and the current Mac model state are checked. Re-encode each document in memory, verify the pinned byte SHA, and never write decoded raw text. Preserve failed receipts and outputs. Label measurements `HOST`; existing values remain `EXISTING/HOST`. Teacher probability mass is deferred until a validated Lightning teacher-logit path is available. The adaptation decision, CE-only request, and GPU healing work remain separate from this no-training Stage 1.

Pre-registration commit is captured by the run manifest before any candidate-specific measurements.

## Pre-measurement correction

The wording above is corrected from the initial preregistration commit after checking the item-level receipt and independent reviewer result. The expected legacy General-root HMAC sidecar was not available in the scoped source set, and the available artifacts did not reproduce the crosswalk. The current clean-membership digest covers the 297 M1/M3 train candidates and two selection candidates only. No candidate-specific ranking or measurement has run; stop until the legacy-to-current Q16 mapping is reproduced. Evidence: `docs/research_notes/t64-training/lightning16k_disjointness_receipt_v1.md`, `docs/research_notes/t64-training/lightning16k_candidate_dispositions_v1.md`, and `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/reviewer/RESULT.md`.

## Lead disposition before candidate measurements

Recorded on queue item `qitem-20261027185218-7fc7d8cbb04525d7`: t64-lead unblocked Stage 1 despite the unreproduced legacy General-root crosswalk. Proceed with the pre-registered train-only occurrence ranking, retaining the 178 legacy train hits plus four validation hits as an unresolved limitation. The earlier approximately 0.08% General-root prevalence and current train-only candidate-count rationale support proceeding as a provisional sensitivity study; they do not prove current-Q16 disjointness, exclude those rows, or close the teacher-comparison leakage hold. Label any recommendation “provisional until the legacy-hit crosswalk is resolved.”

Keep the existing 297 reproduced M1/M3 current-Q16 train candidates excluded, and keep the two selection candidates and all evaluation splits out of ranking. Attempt the requested one-time legacy-hit sensitivity only if a local text-match screen can identify rows for exclusion without emitting text, token strings, or raw identifiers and without relying on the missing sidecar; if not, skip it and state why. This screen may only remove matched train rows from the ranking input; evaluation material cannot contribute ranking features. Preserve full and currently unflagged evaluation panels separately. No GPU work or training is authorized by this disposition.
