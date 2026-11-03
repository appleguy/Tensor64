# Curriculum W1 review and single-iteration release

Reviewed November 3, 2026. This is an execution optimization, not a new curriculum or Mission.

## Findings and changes

| Finding | Optimization | Acceptance consequence |
| --- | --- | --- |
| P0 bundles source setup, tokenizer engineering and a two-provider comparison into one large gate. | Separate TEXT_READY, REVIEW_READY and EXPORT_READY within P0. An author calibration needs a pinned approved source packet and a fixed question plan, not a finished tokenizer adapter. | No native positions or training clearance are claimed before the export gate. P0 remains open until its actual checks pass. |
| ChatGPT Web is a chat-only executor, not a remote shell. | Supply all source text, source hashes, canonical persona and output schema in the actual task description. | The response contains artifacts as JSON; it never claims to read files or execute tests. |
| The process adapter automatically closes the task after reply capture. | Use one bounded child of P0 for the single author iteration. Do not dispatch P0 itself. | Child done means reply captured, not independent content acceptance or P0 completion. No child-to-parent blocking edge is added. |
| An author cannot independently approve itself in one turn. | This iteration has exactly one author, eight calibration-only drafts and zero critic/repair follow-ups. Independent review stays unassigned. | Every output remains fixture-only, unreviewed, no training/scoring admission. |
| A 16-draft two-route screen spends inference before proving one useful route. | First use one available strong route on four fixed two-example mini-packets. A second route is optional only if a later quality decision needs it. | No unsupported ranking or best-model claim from eight examples. |
| Backpressure is underspecified. | After future activation, cap each producer at two unreviewed packets; stop drafting when the oldest packet has a material unresolved source defect. | Increase throughput only after two accepted source-to-review cycles; preserve the two-repair cap. |
| Model/provider routing and roles have changed since planning. | Read the live hierarchy at dispatch; preserve the retired Web agent and all existing queues. Provision only the minimal replacement Web executor needed for the owner-authorized single job, without timers or additional permissions. | No legacy wakeups, paused-agent resurrection, model eviction, or paid API. |
| Global scope/counts can drift. | Keep source families, draft variants, exact tokenizer-specific supervised positions, teacher-valid positions and student-consumed positions separate. | Original 40-unit/320-draft production budget and 5M checkpoint do not change. Calibration is outside production credit. |

## Gates and current release

TEXT_READY: immutable permitted sources, inherited family roles, source-specific scope, canonical persona, fixed question/scenario plans, ASCII output contract, fixture-only flag, no held evaluation sources.
REVIEW_READY: structurally valid raw author output and hash-bound independent critic input. A second model call requires separate owner release in the current one-iteration mode.
EXPORT_READY: current student-native tokenizer and controls verified on CPU, loss masks/stop behavior and lengths measured, approved source/rights/role checks, independent content review, duplicate/lineage audit and immutable readback.

The seven producer/reviewer native dependencies remain on P0 and all original W1 issues stay unassigned backlog. CPU preparation and prospective source discovery may be parallelized only after a later owner release; this turn dispatches ONE bounded author child. No monitor, retry schedule, automatic critic, continuation, comparison call or follow-on agent is authorized.

## First iteration

Eight fixture-only records: two N64 source-bound factual explanations, two original museum short-story/prose examples, two visible-context correction/follow-up dialogues, two Ultra identity/limitation examples. Four source families, each with its own forge packet and exactly two records. This small calibration does not purport to cover every curriculum subject.

The question/scenario plan is frozen before the model call. Required output is one JSON object with four packet batches, ready for existing forge normalization. One unknown send is a stop, not permission to resend. Use a one-use run gate plus the existing dispatcher's durable send marker. Keep raw bytes and model-route receipt privately; no self-reported token counts, timings, model revision or independent review.

## Stop and retention

After one captured reply, stop. Leave P0, all production and review lanes unassigned. Reconcile/import on CPU without invoking another model only when the reply exists. Do not relabel fixture output as production accepted. Keep preimages, the source fixture, gate and run receipts through November 30 and final review; archive under this task thereafter. The retired runner remains retired. No other hierarchy changes.
