# D640 prospective continuation: candidate evaluation panel

The private panel is separately authored for this comparison. The repository
holds only its hash and aggregate feasibility receipt. No model output was
generated. Use an independent evaluator who has not seen assignments or
prior outcomes; the author of the items should not grade this comparison.

- **Story coherence (12 raw openings):** Evaluate both freshly trained arms
  and retain the unmodified parent as a descriptive anchor. Freeze matched
  sampler, seed, input tokenization and generation cap. For the primary
  paired comparison, shuffle and mask the two continuations. Require
  continuity, causal progression, and a resolved local story goal together;
  report each individually as well as paired gains and losses. Length is not
  a success criterion.
- **Termination (12 separate stories):** Starter and authored ending are
  separate fields. Compare free-run EOS-before-resolution, EOS after
  narrative resolution, cap truncation and unexpected control
  separately. Obtain completion from blinded text ratings before joining
  the token tapes. Report EOS conditioned on each authored complete ending
  as a separate teacher-forced diagnostic; do not count model-generated
  text as incomplete just because it differs from the authored ending.
- **Retention (12 independent non-narrative prose samples):** Compute
  reference-only loss with the prompt masked, compare candidate minus
  control and each arm versus parent. This is a small in-domain sanity
  check for nonstory prose, not evidence of general capability retention.
  Keep a separate broader retention gate before promotion.

The preflight verifies raw-document template prefixes at ctx256, unique
declared works, and normalized eight-word disjointness within the new panel
and against the old exposed 12-opening panel. It does **not** check final
training arms, semantic contamination or parent exposure. Keep panel and
references out of training manifests. Requires independent content review,
audit against both exact training arms, wider retention confirmation, and
a separate launch gate. No launch is authorized by this receipt.

### Bounded source-overlap replay

The overlap gate now checks exact normalized training-document equality
against a panel part or a joined prompt/reference, and catches normalized
eight-word spans that cross the prompt/reference boundary even if
neither individual part contains the span. This matters for free text
which entered training as one document. The existing four-gram
containment, per-part eight-word and declared-work checks still apply.

The [diagnostic receipt](prospective_story_panel_overlap_diagnostic_20261118.json)
screens all 36 sealed rows (60 parts) against **2,048 Job31 training
documents, 96 Job31 validation documents, and 407 publisher candidates**
from the two pinned inventories. It flagged no matches. Each publisher
document was reconstructed at its pinned revision and verified against
both the catalog's source-file and extracted-text hashes. Input details
and replay are retained privately in `d640-panel-leak.XYx1EZ`. No
panel text was published or used as training input.

This does not clear the unknown incumbent recipe slice or certify
original parent pretraining, provenance, semantic disjointness, or
rights. Repeat on both final manifests before any admission, and keep
independent review and broader retention as separate gates.

### Freeze blinded ratings before joining generation stops

`python -m experiments.g2b_sft_design.retro_run.d640.score_prospective_story`
has `freeze PANEL CONTROL_TAPE CANDIDATE_TAPE TOKENIZER PRIVATE_DIR` and
`score PRIVATE_DIR RATINGS RECEIPT_SHA RATINGS_SHA` commands. Freeze and retain
a receipt for each matched training seed separately. The freeze command checks
the sealed panel and tokenizer hashes, identical prompt IDs/text, valid stop
positions, and that displayed text decodes from the emitted token IDs.
Send only `ratings_input.jsonl` to the independent grader: no stop reason,
original ID, checkpoint/arm name, or reference is included. Grader returns
`{id,A:{criterion:bool},B:{criterion:bool}}` with exactly the displayed rubric.
Freeze the returned ratings digest before opening the private assignment key.

The primary statistic is the difference in all-three pass rate across the
same 12 coherence prompts, with explicit wins, losses, and ties. The exact
two-sided discordant-pair calculation is descriptive evidence on these items,
not independent replication across training seeds. Report each seed separately;
do not multiply the sample size by pooling repeated prompts across seeds. On
the other 12 rows, join blinded completion to actual stop positions to separate
premature EOS, resolved EOS, cap, and unexpected control. The authored-ending
teacher-forced diagnostic, reference loss, and broader retention are separate,
not computed by this scorer. The scorer does not prove checkpoint provenance
or matched sampling: pin and independently check run receipts before scoring.
No model was run and no actual quality result is implied by the smoke test.

### Proposed general-task retention gate (before model promotion)

Do not substitute the 12 prose-loss items for task correctness. Build an
independently reviewed, private 120-item panel: 20 each of extraction,
constraint following, grounded Q&A, quantitative reasoning, faithful
rewrite and structured output. Use independent source/work and task
templates where feasible. Predefine strict correctness per item, including
required output shape and allowed equivalents; exclude ambiguity before
either continued arm is evaluated. Freeze all items and leakage-screen
both final arms against the prompts and references. Check that the CE
parent actually solves enough items; if not, finalize a more informative
panel before any continued-arm evaluation, then refreeze. Never drop
items based on candidate results. Free-form and mechanically assessed tasks
both need an independently checked rubric or answer key.

For each paired training seed, randomly permute parent/control/story into
slots A/B/C per item and freeze the private assignment manifest before
grading. The grader sees anonymous responses and rubric, not assignments.
`python -m experiments.g2b_sft_design.retro_run.d640.audit_story_general_retention ASSIGNMENTS ASSIGNMENTS_SHA RATINGS RATINGS_SHA`
checks the frozen digests, current CE parent pin, complete ratings and
family sizes, and separately compares story against the unchanged CE
parent and the continued current-recipe control. Assignments contain
`training_seed`, `checkpoint_sha256` by arm, `panel_sha256`,
`sampler_receipt_sha256`, and `items` with `id`, `family`, `order`
(the three arm names in A/B/C order). Ratings contain
`assignment_sha256` and a `ratings` map keyed by the same anonymous IDs,
each with exactly three Boolean fields A/B/C.

The proposed margin is **5% of responses each anchor would have gotten
right**, not five percentage points of net accuracy. Count lost correct
responses without offsetting them with newly solved items. Use a one-sided
97.5% exact binomial upper bound for each comparison (two comparisons
within one seed). Zero losses require at least **72 anchor-correct items
per comparison**; one loss needs **110**; two need **142**, unattainable
on 120. Zero supported items means unknown, not retention. Report losses
by family and review concentration; the aggregate bound is not a
per-family guarantee and assumes independent items. Report seeds
separately, and do not pool repeated items across seeds.

This is a candidate rule and sizing result, not a measured retention pass.
The program does not verify the external sampler receipt, blind packet
creation, independent grading, or source disjointness. Those remain
required alongside actual retained coherence gains. No model was run.

#### Incumbent development screen: a strong floor effect

Do not freeze the final retention panel from the first proposed task mix.
The unchanged CE checkpoint (native host INT4 export, active Engram,
one-turn G2-B instruction ABI) ran four deliberately short, locally
authored calibration prompts per family. On this exposed development
set, T75 got **0/24** exactly correct and terminated; signed-Q6 greedy
got **1/24** (one rewrite). T75 nevertheless emitted EOS on 21/24 and
greedy on 23/24. The T75 answers were generally substantively wrong,
not just differently formatted. Rank, tie behavior, prompt history and
terminal tape checks independently agreed with the C sampler at every
sampled step. Switching to greedy did not remove the floor on this set.

The exact-answer rubric includes explicit formatting and only enumerated
variants. These small purposive examples do not estimate a population
accuracy or prove zero general capability. They do show why a 120-item
panel of similarly difficult tasks cannot be assumed to have 72
anchor-correct examples. Calibrate on new development items, with a
separate content-only diagnostic to separate ability from strict
formatting, identify capabilities this checkpoint actually exhibits, and
then have an independent reviewer freeze disjoint items in those
capability bands. Keep the strict structured tasks as a separate
development frontier, not the sole retention gate. If anchor support
is still insufficient, report task-level retention as inconclusive;
do not lower the threshold, count an EOS as correct, or substitute prose
loss for general correctness. Story coherence is a distinct gate.

[Aggregate replay receipt](retention_development_native_receipt_20261118.json).
Private output and input in `d640-retention-dev.67ldez/` in Tensor64's
results store. Reproduce with
`python -m experiments.g2b_sft_design.retro_run.d640.replay_retention_development PANEL TOKENIZER EXPORT ARMS OUT PANEL_SHA`
and use a separate `OUT` for `--greedy`. No candidate or control was
run, and no training, N64 hardware, or model promotion followed.

#### Swapping option labels does not rescue the development set

Recast the same 24 exposed tasks as two-choice contrasts, with one
authored wrong answer per item. For every item run both orderings of the
exact same options. Compare the signed-Q6 scores for the single-token
labels A and B, both bare and space-prefixed. Report raw next-token
selection separately; the constrained comparisons are not actual output.

| Labels | Correct in both orders | Wrong in both | Same label in both | Accuracy across orders |
|---|---:|---:|---:|---:|
| Bare A/B | 2/24 | 3/24 | 19/24 | 23/48 |
| Space-prefixed A/B | 0/24 | 0/24 | 24/24 | 24/48 |

The raw top token was any of the four labels on only 16/48 prompts.
The space-prefixed comparison preferred A with either ordering on 23/24
items. No item survived both label spellings and both option swaps.
A one-order multiple-choice tally on this set is too sensitive to
label priors to select retention items. Even the counterbalanced test
could understate competence because it requires interpreting a quoted
request and an unfamiliar choice format; it does not prove lack of
understanding or fix free-generation correctness.

Use independently scored short free responses with flexible wording
to find real anchor-supported skills; do not backfill the sealed panel
with label-choice wins, or eliminate general-task evaluation. If no
meaningful general-task anchors can be reliably supported, no
task-retention certification is available for a promotion decision.
This does not prevent qualifying the matched arms and independent
story endpoints.

[Aggregate receipt](retention_choice_development_native_receipt_20261118.json).
Replay using `replay_retention_choice_development` with the private development
panel and `foils-v2.json` in the same private results folder as above.
The pinned host export, exact label IDs, independent native top-token
checks and both orderings are recorded; outputs are not published.

#### Wording-flexible historical check also found no fully correct anchor

To separate inadequate free answers from overly literal format scoring,
sampled 16 of the 60 question triples from the existing blinded Fixed95
diagnostic by a stable prompt digest, without selecting by answer or arm.
These historical items exclude the reserved coherence and EOS panels.
The single model reader used the supplied reference as an answer key,
allowed different wording, and froze all 48 ratings before opening
the identity map. A complete correct answer must address the real
question without a material false claim. A right core with a substantive
error or missing rationale is separate from a partial observation.

| Same CE checkpoint; saved decoding condition | Complete correct | Correct core only | Partial | Incorrect |
|---|---:|---:|---:|---:|
| Archived Python answer | 0 | 2 | 1 | 13 |
| Host INT4 greedy | 0 | 1 | 1 | 14 |
| Host INT4 T75 | 0 | 2 | 0 | 14 |

This is not a population score or a cross-runtime parity test. On these
questions, however, relaxing wording and reusing archived Python
generations did not remove the floor: some outputs stated the right
short answer and then added an error, while others invented content or
answered a different question. There is no basis here to blame choice
labels, exact output matching, or the native sampler alone. The next
useful probe is fresh, grounded one-step free response with no fragile
output-format requirements and separately scored content and unsupported
claims. If meaningful anchors still cannot be demonstrated, preserve the
incumbent, treat retention as inconclusive, and do not promote on
coherent storytelling alone.

[Aggregate receipt](retention_archived_development_receipt_20261118.json).
Replay `score_archived_retention_development ARCHIVE SAMPLE RATINGS RATINGS_SHA`
against `diagnostic_blind_v2` and private
`d640-retention-archived-review.bTDkoB`. No generation, training, or
runtime change was needed to grade these retained answers.

#### Fresh grounded free response still does not support a retention anchor

Twelve held-in development contexts contain two short facts and a
plausible competing answer. Use the same facts in two forms: an ordinary
chat question with no exact wording or output-format demand, and a
native raw-document continuation with an incomplete statement. The
latter directly scaffolds the response, so it is a diagnostic contrast,
not an instruction-retention substitute. Verify the known answer
really extends the raw token prefix, and verify signed-Q6 rank
independently at each emitted token. Both forms use the same CE
checkpoint, exported host INT4, active Engram, T75 and cap32.

| Host form | Target correct | Correct with no unsupported claims | EOS |
|---|---:|---:|---:|
| Chat | 0/12 | 0/12 | 8/12 |
| Scaffolded raw completion | 4/12 | 2/12 | 12/12 |

The one development reviewer knew the prompt form and scored target
content and unsupported claims separately; no exact output matching.
Several responses used the competing fact (e.g. shifted an attribute
to the wrong entity), and others invented details despite a sufficient
context. Raw scaffolding occasionally recovered the target but often
did not preserve the immediately stated relation. These results do not
isolate the role of prompt format, training data, quantization, or
Engram. Normal stopping is not evidence of grounding. Do not carry
these items to the sealed panel or claim 72 anchor-correct support.
Keep the instruction checkpoint incumbent, keep general retention
inconclusive, and proceed separately on the vetted matched data and
sealed story comparison rather than iterating cosmetic chat formats.

The [aggregate receipt](retention_grounded_development_receipt_20261118.json)
binds both tapes, manual development ratings and exact checkpoint.
Replay using `replay_grounded_retention_development run` and `rate`;
private input and traces: `d640-retention-grounded.vPRisw`.

## Results (partial, before ratings)

Sources are named per line. Checkpoint SHAs are deferred to the managed reader (story and control are `null` in `retention-job42.json`).

Jobs (`t64-gpu2-queue/done/status.log`, `logs/`):
- 40 matched train, rc=0, 17:42:18Z to 17:47:31Z (`logs/40-d640-matched-train.log`).
- 41 ARL generation, rc=0, 18:32:22Z (`status.log`); 60 items (`logs/41-d640-arl-generation.log`).
- 42 retention loss, rc=1 at `receipt_sha` (receipt `None` for an unreceipted arm), 18:33:14Z (`status.log`, `logs/42-d640-retention-loss.log`).
- 43 retention loss rerun from `code-score-8b7dc3d8` (commit `8b7dc3d8b`), rc=0, 18:38:02Z to 18:39:57Z (`status.log`, `logs/43-d640-retention-loss-rerun.log`). Output kept as `eval/retention-job42.json`; no partial output existed.

Training (`train-7de69b91-micro4/`, `*/sft_log.jsonl`, `*/matched_manifest.json`):
- Updates: 511/511 (story and control `sft_log.jsonl`, `"updates": 511`).
- Consumed labels: story 880,411; control 878,400 (`*/matched_manifest.json` `consumed_labels`, each arm's block).
- Train wall time: story 176.09 s; control 135.08 s (`logs/40-d640-matched-train.log`, 176.0896 and 135.0812).

Checkpoints (paths and mtimes from `RESULT.handoff-terra-20261119T1801Z.md`; story and control sizes and mtime ns from `retention-job42.json` `checkpoint_identity`):
- Parent: `t64-d640-posttrain-run-s1997-ce/sft/final.pt`, 3732607463 bytes, mtime 2026-11-18T06:06:29.064656383Z.
- Story: `t64-d640-matched-story-pair-20261118/train-7de69b91-micro4/story/final.pt`, 3732607463 bytes, mtime 2026-11-19T17:45:11.700228079Z.
- Control: `t64-d640-matched-story-pair-20261118/train-7de69b91-micro4/control/final.pt`, 3732607463 bytes, mtime 2026-11-19T17:47:26.682406596Z.

Held-out loss (`retention-job42.json`, values as written; geometry labels 246917, records 2198, windows 698):

| arm | loss_nats_per_label | delta_to_parent |
|---|---|---|
| parent | 2.1263244703310127 | n/a |
| control | 2.274878720395543 | 0.14855425006453027 |
| story | 2.4677852615366764 | 0.34146079120566375 |

Blinded ratings input (60 items, rated; unblinded below): `Tensor64-Private/working/d640-matched-story-20261119/eval/ratings_input.jsonl`. The A/B/C key stays on WRX80 and is not copied.

## Results (unblinded story ratings)

Rater: `ratings-luna/ratings.jsonl` (60 items x 3 arms) from `Tensor64-Private/working/d640-matched-story-20261119/eval/`. Unblinded on WRX80 against `eval/arl-job41/private_assignment.json`; the key was never copied off WRX80. Criteria follow `score_blind_arl.py`: `coherence` = continuity AND causal_progression; `joint` = all three primary criteria. All 60 items are coherence openings; this run has no separate EOS/retention split.

Every response is `premature_eos` (60/60) and `complete_ending` false (0/60) for all arms, so `joint` is 0/60 and every joint comparison is 60/60 ties. `coherence` is the discriminating pass.

| arm | continuity | causal_progression | complete_ending | coherence pass | joint pass | repetition |
|---|---:|---:|---:|---:|---:|---:|
| parent | 25 | 11 | 0 | 6 | 0 | 0 |
| control | 1 | 0 | 0 | 0 | 0 | 3 |
| story | 41 | 48 | 0 | 36 | 0 | 1 |

Story wins/losses (win = story passed, anchor did not):

| comparison | criterion | wins | losses | ties |
|---|---|---:|---:|---:|
| story vs parent | coherence | 33 | 3 | 24 |
| story vs parent | complete_ending | 0 | 0 | 60 |
| story vs parent | joint | 0 | 0 | 60 |
| story vs control | coherence | 36 | 0 | 24 |
| story vs control | complete_ending | 0 | 0 | 60 |
| story vs control | joint | 0 | 0 | 60 |

Source: `Tensor64-Private/working/d640-matched-story-20261119/eval/ratings-luna/ratings.jsonl`; assignment `srv/wNVM/AI_Agent_Runtime/t64-d640-matched-story-pair-20261118/eval/arl-job41/private_assignment.json` (WRX80).
