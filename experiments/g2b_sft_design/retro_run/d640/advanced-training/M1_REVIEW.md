# M1 evidence audit and carried-forward review

Provenance: independent, tool-enabled review by /root/d640_evidence_review in this live finalization session, supplemented by /root/d640_recipe_audit and /root/d640_corpus_audit. The existing M1 was already delivered according to tensor64-lead's Agent Mail receipt 8382. This artifact records the additional audit used by the current M2; it is not a claimed return from an old queued request, and no review was re-dispatched.

The original briefs were found in queue/t64/sent/. Their presence alone does not establish review completion. Lead confirmed that the prior synthesis was integrated under closed bead b-75xmk, with parent t-train.27. Preserve that lineage and issue only a delta integration.

## Required corrections

| ID | Finding and required closure |
|---|---|
| C1 | Sequence-512 is completed at step 50,000. Distinguish the actual accumulation-32 profile (262,144 tokens/update) from the hypothetical constant-token accumulation-16 profile (131,072). Do not recommend another resume. |
| C2 | Separate correlated checkpoint improvement from causal sequence effects. Distinguish VRAM allocation, GPU utilization, historical timing, current CPU timing, teacher-forced CE, generated stopping, and packed-runtime parity. |
| C3 | Use all eight canonical topics in GOAL.md, with two consecutive unchanged decision passes per topic and at least three final query rounds. A new local finding that changes the selected intervention resets that topic. |
| C4 | State review provenance and preserve existing M1/integration. Independently review the revised synthesis, implementation and tests as M2 without duplicating queued briefs. |
| C5 | Report source ledger rows, unique URLs and numbered notes separately. Ledger row position is not source ID. Source IDs must resolve to the URL inside their notes. |
| C6 | The old projected top-32 KD candidate was not an unbiased full teacher distribution. Audit alignment, missing support and objective implementation; use actual local comparative evidence to select CE or KD. |
| C7 | Research completion is separate from model acceptance. Generated coherence and packed numerical parity remain downstream model work, not reasons for endless literature looping. |
| C8 | Rank all three stages with effect, risk, cheapest discriminating check and evidence tier. No optimizer/router/table/QAT redesign has a demonstrated D640 gain that warrants replacing the current trained contract. |

The initial independent M1 assessment provisionally preserved CE+KD with a CE-only control. That recommendation was superseded during finalization by the newer local comparison supplied by tensor64-lead and independently audited from saved per-item receipts. This is the only intervention-ranking change in the closing rounds.

## C9: newer local evidence supersedes provisional KD rank

Plain CE is the selected default. The tested LFM3 top-32 KD configuration is parked. The source experiment is an extra epoch from an existing SFT checkpoint, with one seed, one KD weight, and a specific corpus cache. It is not a general verdict on distillation and not a raw-final50k experiment.

Required M2 checks:

- Pair records by ID and validate identical answer-token counts and mismatched-question partners.
- Recompute the confidence interval of KD-minus-CE directly; overlapping separate-arm intervals are not equivalence.
- Interpret eos_own as reference-terminal EOS NLL, not generated stopping.
- Treat projection coverage as a count ratio unless probability mass is actually measured.
- Distinguish the scorer's inspected 256-token context from 512-token training and note source-provenance limits.
- Preserve the owner's one coherent run rule; do not launch another comparison.
- Exercise the real inline sft_open objective, because the existing sparse helper tests do not reach that code.
- Leave source/trainer files outside advanced-training unchanged; report their concrete hazards to the lead.

## Evidence read

Reviewed GOAL.md, RESULT.md (including P92–94), CURSOR.md, SOURCES.tsv, SEARCHES.tsv, source notes supporting the shortlist, TASK.md in the t64-recipe-next lane, D640 recipes, checkpoint evals, SEQ512_SWITCH.md, the completed private coherence curve, D640_POSTTRAIN.md, the launcher, trainer and SFT implementation.

Reopened primary sources for Engram table optimization, elastic recurrence, per-token convergence, full versus truncated BPTT, sparse-logit sampling and compute-optimal QAT. The final reopens are explicitly indexed in sources/FINAL_SOURCE_INDEX.tsv and FINAL_SEARCH_ROUNDS.json.

## Inventory before final additions

The audit measured 508 source ledger rows, 458 unique URLs, 175 search rows and 504 numbered source notes. S204/S205/S269/S271 are numbering gaps, not automatically four missing studies; none is referenced by SEARCHES.tsv. Some old ledger rows record inaccessible URLs, and there is no standardized historical access-status column. Do not infer an exact number of opened unique papers by subtraction.

## Acceptance

M2 should close C1–C9 against SYNTHESIS.md, SATURATION.md, validation receipts, the tested implementation and the integration receipt. A newly launched training job, model server, GPU allocation or console action is unnecessary for this research acceptance.
