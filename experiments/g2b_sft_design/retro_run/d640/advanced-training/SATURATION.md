# Final decision-saturation record

Scope: the eight existing advanced-training topics and the decisions needed for this D640 run. Saturation means two successive evidence passes add no source changing the scoped recommendation. It does not mean every paper was discovered, every mechanism replicated, or D640 quality established.

Exact queries, opened-primary crosswalks, search order and source identities are in FINAL_SEARCH_ROUNDS.json. Primary reopens were batched and may inform more than one query set; a reused paper is not counted as an independent replication.

## Closing rounds

| Round | Queries | Purpose and decision |
|---|---:|---|
| R95 | 8 | Recheck schedule/data, context, recurrence, router/table optimization, averaging/QAT, KD, evaluation and implementation. No public source changed the provisional intervention ranking. |
| R96 | 8 | Challenge the same eight topics with alternative query formulations and primary implementation/evaluation sources. No public source changed the provisional ranking. |
| Local update | — | New lead-supplied LFM3 KD/CE receipts changed the post-training default to CE. Earlier KD stability is discarded. Paired reanalysis later strengthened that decision without changing the selected intervention. |
| R97 | 8 | Recheck all eight topics against the corrected local baseline. Keep CE, preserve the completed continuation, retain diagnostic-first post-coherence ordering. |
| R98 | 5 | Focus on KD failure/variance, sparse support, cross-tokenizer alignment, completeness and paired evaluation. No primary source overturns the corrected CE decision or supplies a D640-ready alternative. |

All three complete rounds exceed the required five-query minimum; R98 is an additional closing round for the topic whose decision changed. There are 29 new queries, not 29 independent experiments.

## Topic-by-topic closure

| Canonical topic | Last decision-changing evidence | Consecutive stable closing passes | Final prescription and main evidence |
|---|---|---|---|
| T1 Recurrent stability / loop-depth MoE | Existing local trained architecture and earlier recurrence evidence | R96, R97 | Keep full BPTT and trained loop/routing semantics. First inspect state norm/delta, output KL and route reuse; S511/S517/S518/S519/S531. |
| T2 Sequence/context and WSD cooldown | Completed 50k continuation and corrected token budget | R96, R97 | No second resume. Preserve actual schedule; distinguish accumulation-32 history from accumulation-16 comparison; S509/S510/S529 and checkpoint receipts. |
| T3 Data mix/exposure, curriculum, replay | Existing mix and piecewise accounting correction | R96, R97 | No new data anneal. Match repeated exposure and unique bytes before a future mix comparison; S509/S520/S529. |
| T4 Router/z-loss/LR and Engram table optimization | Existing trained contract; sparse-row optimizer report adds a candidate within the same deferred category | R96, R97 | Do not transplant large-model coefficients or switch optimizer state mid-run. Inspect row/expert updates first; S512/S524/S530. The new author report did not change the ranking or readiness. |
| T5 Averaging, QAT and curriculum interactions | Earlier QAT/alignment evidence | R96, R97 | Keep step-zero QAT and untouched checkpoints; exact packed checks precede any later averaging/allocation experiment; S513/S528. |
| T6 Teacher-scored KD/SFT | New local paired CE/KD experiment; plain CE selected | R97, R98 | CE default, tested LFM3 KD parked; no new sweep. Projection/tail and seed limits remain; S514/S515/S521/S525/S532/S533 plus validation/paired_kd_ce.json. |
| T7 Post-coherence experiments/evaluation | Local EOS/paired-CI interpretation corrected | R97, R98 | Generated-answer/stop review remains separate from teacher-forced NLL; item CIs do not estimate seed variability; S516/S526/S527 and inspected scorer sources. |
| T8 Implementation/launch readiness | Existing launcher and current code audit | R96, R97 | Reuse existing CE path; verify full configuration fields and real inline objective. Keep optimizer group/state semantics; S522/S523 and focused tests. |

The cheaper additional research did not uncover a ready D640 intervention that outranks the selected CE path and completed sequence extension. Continuing broad search would not resolve the remaining model-quality question; the next useful evidence comes from generated answers and exact deployed arithmetic.

## Source integrity

After final additions: 533 source access rows, 470 distinct ledger URLs, 204 search rows, and 529 numbered source notes. The final session added 25 explicitly opened notes S509–S533, including reopens of existing URLs, with a separate source-ID crosswalk. Those counts are not a claim of 533 unique opened papers.

One additional attempted arXiv open, 2610.15589, returned DisabledError. Its indexed abstract is recorded as a discovery only in FINAL_SEARCH_ROUNDS.json; it is not used as an opened primary authority. Historical inaccessible entries and pre-existing numbering gaps remain documented rather than fabricated or silently repaired.

## Review and integration

M1_REVIEW.md records carried-forward review and the independent current audit, including the local-evidence correction. M2_REVIEW.md accepted final closure. Tensor64-lead acknowledged the delta in mail 8433 and closed parent t-train.27; prior b-75xmk integration is preserved. No duplicate research dispatch or integration item was created. The lead queued the selected CE checkpoint's fixed95 generation with Training and requested no further research rounds.
