# Tensor64 curriculum launch wave 1

Version 1.1, reviewed November 3, 2026. Deadline: November 30, 2026.
**PRODUCTION LANES HELD / ONE AUTHOR-CALIBRATION CHILD RELEASED.** The owner authorized exactly one ChatGPT Web iteration after review. PLAN_REVIEW_v1_1.md defines this narrow exception. W1 and P0 are not dispatched or completed; no other assignment, model call, monitor, retry or continuation is authorized.

## Native organization

Reuse Project Tensor64 `3fc929dc-4663-41c9-b3b4-a5022901d135`, parent Mission Convention education and teacher data `a58ce6c0-6d8f-49d9-9a8c-8b70ede4b10f`, C1 Curriculum Definition and Coverage `93bbf43e-4a28-4548-b7ac-adfdd6c96eb8`, and C2 Curated Dataset Generation and Qualification `7425d4b9-223d-453e-804d-a53744e0be9e`.

This is a bounded C2 launch wave beneath existing SCO-309, not a new Project, Mission, permanent lead, scorer or training queue. One unassigned wave-control issue carries the plan, with eight unassigned children: preflight, five producers, two independent reviewers. All new issues are backlog with null agent/user assignees, no watchdog and no scheduled continuation. Existing Mission owners, SCO-309/SCO-295/SCO-301/SCO-302/SCO-339/SCO-365/SCO-396 assignments and recovery state remain unchanged. Publish on the NEW unassigned issue, not via comments or recovery-triggering edits on assigned legacy issues.

SCO-309 retains overall curriculum integration; C1/SCO-365 own the frozen contract and registry. SCO-295 retains scorer/provenance integration, with current teacher/tokenizer engineering in SCO-301/SCO-396. SCO-302 retains the matched schedule experiment. Physical N64 convention-demo Goal `3d204f9e-540a-4525-8837-5fb8d82285a4` remains ultimate acceptance. Native issue IDs and readback are in PAPERCLIP_MAP.json.

## Verified starting state

The authoritative kit is `experiments/convention_curriculum_v1/`, especially `contract_v1/CONTRACT_v1.md`, its spec, registry, ledger and deficit matrix, plus PERSONA.md. Untracked root-level alternative specifications are not canonical.

C1 revision 2 accepted **1,200 historical Ultra16K assistant/EOS positions, 51 rows, nine families**. The previous author/critic run produced 64 drafts, 37 model accepts, 27 repair verdicts; 21 records passed its source/format gates. Source breadth and accepted quality, not draft count, bound expansion. Analog-controller prerequisite is still missing: SCO-309 saved a Nintendo manual and four pending drafts; reconcile them, do not call that another independent source family.

Later SCO-295 receipts supersede the earlier no-teacher-scoring statement: the historical C1 panel has actual post-trained LFM full-native predictions over **26 contexts / 660 teacher-native positions**. These are not additional student curriculum positions or unrestricted production KD labels. Batch-2/4 BF16 scoring variants were rejected for numerical divergence, and LFM is now parked as an archived control. Read the active teacher registry at dispatch; this plan selects no prediction teacher.

Current SCO-396 owner direction is a NEW ordinary-English/ASCII student. Provisional W1 candidate SHA256: `66dd4a5464a7aaa646b25c0e0b6c4dbd7e78b12e7ee443df360ec390e43eccfa`; 16,384 IDs; BOS0, EOS1, EOT2, PAD3, SYSTEM4, USER5, ASSISTANT6, THINK_START7, THINK_END8. It is an untrained candidate, not a final model choice. P0 must verify the current exact receipt. Historical tokenizer `b6f63c50...` and EOS0 artifacts stay immutable. Never pass this new vocabulary through an EOS0-only compiler or pool counts from different tokenizers.

The current runtime issues are continuation/recovery blocks on SCO-309 and native reconciliation on SCO-295; several model workers are paused or busy. These are operational gates, not grounds to claim all GPUs are unsafe based on an old event. Source authoring is independent of teacher GPU scoring.

## Work decomposition

First wave: **40 TRAIN concept/fact-cluster units, up to eight primary drafts each, maximum 320**. This is not an acceptance quota or a claim of 40 independent publishers. Multiple concepts in one source family count once for source breadth; persona units share canonical policy. Repairs and voice variants retain lineage and are not new facts.

| Lane | Separate output | Concept units | Max drafts |
| --- | --- | ---: | ---: |
| P0 | Frozen current source/tokenizer contract and bounded strong-model calibration | n/a | 16 calibration-only fixtures |
| P1 | Retro hardware/game concepts; analog input first, then controllers, storage, memory, game mechanics and rendering | 14 | 112 |
| P2 | Everyday science, animals, nature and simple geography outside held families | 10 | 80 |
| P3 | Clear English, explanatory prose, cause/effect, comparison, sentence completion, original complete stories | 8 | 64 |
| P4 | Visible-context follow-ups, corrections, constraints, uncertainty and scope limits | 6 | 48 |
| P5 | Ultra identity, truthful limits, expressive range and neutral/in-character pairs | 2 | 16 |
| R1 | Independent factual/source review for P1/P2 and externally factual paired variants | n/a | Review manifests, not new TRAIN quota |
| R2 | Independent language/dialogue/persona review for P3/P4/P5 | n/a | Review manifests, not new TRAIN quota |

The 14/10/8/6/2 planning split is NOT the sampling mixture. Preserve topic targets **35/25/20/15/5** and format targets **45/45/10** by actual supervised positions. Follow C1 joint cells: grounded-conversation topic is neutral dialogue; explicit Ultra topic is persona dialogue. A science fact voiced by Ultra remains science-topic/persona-format. Reserve persona-variant slots within each packet rather than secretly enlarge the pilot.

P1 must qualify the existing controller source rights rather than copy publisher text. P2 excludes held Moon/seasons/astronomy under OV-001 and existing volcano/groundwater exclusions. P3 uses original premises, not imitation of copyrighted stories. P4 starts from its own original micro-world premises and need not wait for other producers. P5 begins with canonical identity/limits and accepts approved factual parent packets later.

## P0: minimal preflight, not another syllabus

Read C1 and the latest SCO-396 contract; freeze a versioned W1 source/encoder profile with SHA, control IDs, assistant/EOT/EOS masks, ASCII validation, length and context limits. Reuse forge.py, batch_prepare.py, source registry and the current tokenizer-lab native encoder. Make only the small versioned adapter correction required; do not rewrite the toolkit or old exports. Give shared serializer/registry edits one writer. CPU positive and negative tests must catch mismatched tokenizer, stale review hash, overwritten raw output, role injection, wrong stop IDs and mask leakage.

New text is ordinary English using printable ASCII plus TAB/LF/CR. Reject unsupported Unicode explicitly; no silent normalization, transliteration, unknown-character replacement or arbitrary-Unicode vocabulary. Typed native controls are distinct from literal text. No hidden reasoning traces or references enter student-visible context. Prefer 24-64 actual student tokens per answer, stories at most 96, without padding correct shorter replies. System/user/role markers are masked; assistant content and turn/conversation stops follow the exact encoder. Keep native limits versioned.

Register lane source/fact-family partitions, inherited splits and development reservations BEFORE paraphrases. Need one usable source packet per active lane, not approval of every future source. Producers submit later source proposals in separate namespaces; the existing integrator registers them before authoring. No per-example Board approval is introduced.

Calibrate ONE verified strong author route first on FOUR source-bound two-example mini-packets: eight fixture-only drafts. A second route and a fresh independent critic are separate later authorizations, not hidden follow-up calls within this iteration. Questions/scenarios are pinned before authoring. TEXT_READY permits this bounded author calibration without tokenizer engineering; REVIEW_READY and EXPORT_READY remain distinct gates. The current one-turn result cannot select a best author/critic pair or claim token/mask acceptance. See PLAN_REVIEW_v1_1.md.

Default model hypothesis: verified existing subscription Claude Sonnet/Opus or GPT-6.1-class author, preferably a different-family high-reasoning critic. Already admitted GLM-5.3 Flash and DeepSeek V4.1 Flash are optional author/repair/cross-check routes, not automatically idle slots. Verify exact revision, entitlement, quota, project permissions, saved adapter and co-present-session ownership at launch. Do not confuse the Haiku smoke agent with an Opus route. A weaker model may gather sources or validate JSON but cannot silently replace strong author/critic acceptance. No new paid API, cloud spend, agent account, scheduler or direct inference bypass. P0 needs one viable pair, not every optional provider working.

## Iterative producer and reviewer turns

One assignee owns each activated issue. Preserve that issue and its cursor across turns; model/session changes do not create another task. Reuse the milestone-driven lead pattern through the existing owner, not a new lead service.

A producer turn handles one source/fact-family packet, ordinarily 4-8 drafts. After two successful cycles, permit up to four packets per turn only when independent review keeps up. Never allow more than two unreviewed packets per producer; repair material source defects before drafting more. Stages: source-ready -> questions-bound -> authored -> structurally-valid -> reviewer-ready -> reviewed -> repaired if needed -> export-candidate. Questions precede answers in separately hashed artifacts and are never training labels.

Critic gets pinned source, canonical persona, visible messages and candidate hashes in a fresh context, without author rationale, prior verdict or hidden evaluation answers. Check every material claim, omission, causal/inferential support, relevance, completion, duplication, format/difficulty and persona limits. Produce accept/repair/reject and explicit defects. A model verdict is editorial evidence, not independent ground truth. All accepted outputs also pass deterministic source/role/token/mask gates.

Repair into NEW versions with parent hashes and fresh critique. Maximum two repair rounds per candidate in this pilot; unresolved cases remain held/rejected. Never modify an approved answer or raw review file. Preserve evidence of failures and every content-changing revision.

At meaningful checkpoints update ONE issue cursor/document: contract/tokenizer SHA; claimed family, source and role; packet versions; accepted/held/rejected counts; actual supervised positions; independent review receipt; next command/action; exact blocker and responsible boundary; paths, usage and previous cursor revision. If interrupted, reconcile existing receipts before retrying. Unknown generation/send outcome is not permission to resend. Use the existing supported continuation mechanism only after activation; this plan arms no monitor.

## Parallelism and dependency graph

All producer and reviewer issues have a real native blockedBy edge to P0. They do NOT wait for other lanes to complete. Review readiness is per immutable packet; no whole-producer blocker prevents rolling review. Source-qualified packets can be handed to the existing scorer before all 320 drafts finish.

Suggested rollout AFTER owner release: two producers plus one reviewer; after two successful source-to-review cycles, scale to five producer owners plus two reviewer owners where actual routes support it. Logical parallelism does not authorize seven model processes. Existing local model admission may remain serial per host, and hosted entitlement/concurrency applies. No preemption of live inference/training/SC64 work.

Raw source/generation/review work uses create-only private paths:
`/Volumes/NVM/Tensor64-Private/working/convention_curriculum_w1_20261103/<issue>/<packet>/<stage>/<attempt>/`.
Producers write only their own packets/proposed source additions; reviewers only their own verdict/eval receipts. A single existing integrator merges canonical registry, ledger, shared code and release manifests. No parallel writers to the same file. Use canonical main, path-scoped commits, no extra worktrees or cleanup of other work. Manifests are artifacts, not a parallel task database or scheduler.

R1 reserves four genuinely disjoint development source/fact-family units; R2 reserves four original narrative/conversation premise families. Up to four unfamiliar questions per unit gives a 32-question source-family-disjoint development target, subject to real semantic audit. Also create 12 unseen persona behavior/composition probes. Persona shares canonical policy, so those are behavior/wording holdouts, NOT source-family-disjoint factual evaluation. Existing 18 style probes remain development-only. Development answers never enter TRAIN author context. Do not read locked Stage A/B or lockbox data.

## Qualification and rolling scale

A releasable packet requires supported original content; rights disposition; inherited source/fact-family role; no prohibited unresolved overlap edge; exact independent review-to-candidate hash; structural/ASCII checks; native token lengths; correct roles/EOT/EOS/PAD/masks; duplicate/lineage audit; manifest and readback SHA. Hold unknown rights/unsupported content rather than fill quotas. Historical global residuals stay UNCLEAN.

Deliver immutable text and native-input shards to existing SCO-295/SCO-396. This is not teacher logits. The companion lane supplies current teacher weights/tokenizer/template, equal visible-byte conditioning, native probability/mass/cache receipts and fresh GPU admission. Archived targets cannot be transplanted into a new tokenizer lineage. Scoped scoring qualification and production student training permission are separate states. Unresolved global source clearance still blocks unrestricted student training, not every source-authoring step.

Report unique source bytes, distinct works/semantic/fact families, concepts, question forms, unique records, repairs/variants, repeated exposures, native loss-bearing positions, teacher-valid target positions and actual student-consumed positions separately. Legacy 1,200 counts remain in the old-tokenizer ledger; any new-tokenizer re-encoding gets its own version and denominator. No paraphrase or repeated exposure is counted as a new source fact.

Milestones after activation:

1. **P0:** independently tracked TEXT_READY, REVIEW_READY and EXPORT_READY gates; current pinned interface, source partitions, CPU tests, eight-fixture initial author calibration and later independent review. A second provider is optional, not a prerequisite. A captured author reply alone does not complete P0.
2. **First 72 hours:** real reviewed packets in unblocked topics, at least one native export, source/format/defect report. Missing topics are named, not filled with weak labels.
3. **Days 4-7:** disposition all 40 planned TRAIN concept units and up to 320 primary drafts; bounded withheld suite; repeatable accepted snapshot for the existing scorer/student-comparison owners. Low acceptance is a result to fix, not conceal.
4. **Remainder through November 30:** expand productive source/format/model combinations at measured 10k then 50k accepted-position checkpoints; approach 250k-position shards only when unique-source supply and student quality warrant it. The 5M checkpoint includes qualified existing corpora, not five million newly invented QA tokens. Do not spend the month perfecting taxonomy.

At the preferred 24-64 answer tokens, 320 drafts represent roughly 7,680-20,480 answer tokens BEFORE rejection and formatting, not a guaranteed yield or meaningful fraction of 5M. Do not manufacture scale through repetition.

Preserve staged versus integrated as an ordering-only comparison: same student architecture/init, tokenizer, source multiset, teacher targets, optimizer, QAT schedule, cumulative supervised positions and seeds. Integrated schedule remains 20% at 70/25/5, 60% at 45/45/10, final 20% at 20/65/15. Assess factuality, unfamiliar wording, follow-ups, stopping, repetition and persona independently. Host samples never count as physical N64 execution.

## Blocking questions, retention and rollback

**No unanswered owner question blocks staging this plan.** Defaults are existing subscriptions/admitted local routes only, no new spend, existing persona/topic/format weights, English/ASCII for new candidates, original owners and source roles preserved, and no production launch. The current express release covers exactly one bounded ChatGPT Web author-calibration child, not the entire P0 or W1.

Technical gates: healthy authorized runner, pinned current tokenizer/control serializer, real source/rights/semantic qualification, current scorer integration. Optional route/source failure does not block other eligible lanes. Paid inference, moving held source roles, weakening acceptance or evicting a live model needs a new owner decision; none is a default fallback.

Evidence: SCO-309 source/recovery discussions; SCO-295 full-native scoring/archive and reconciliation; SCO-365 revision-2 acceptance; current canonical C1 files; SCO-396 ASCII-native handoff; current Paperclip plan-to-task and milestone-driven-lead guidance. Readback receipts are private under `/Volumes/NVM/Paperclip/ops/convention-curriculum/launch-plan-20261103/`.

Rollback cancels/archives ONLY this plan's new unassigned items and retires its documents, retaining receipt hashes. No Mission/agent/source/model/GPU/SC64 state changes are part of rollback. Preserve plan and failed-candidate lineage through November 30 and final review, then archive under the same issue IDs. Raw provider/source material stays private; never publish raw Desktop Commander logs.

## Native slice map

All items below were created in backlog with no agent/user assignee. Producer/reviewer dependencies are stored natively, not only described here.

| Key | Native issue | Scope | Native prerequisite |
| --- | --- | --- | --- |
| W1 | [SCO-517](/SCO/issues/SCO-517) | Curriculum W1: unassigned parallel production launch | None; owner release still required |
| P0 | [SCO-518](/SCO/issues/SCO-518) | Curriculum W1 P0: pin export contract and calibrate strong author/critic routes | None; owner release still required |
| P1 | [SCO-519](/SCO/issues/SCO-519) | Curriculum W1 P1: retro hardware and game-concept authoring | SCO-518 (P0) |
| P2 | [SCO-520](/SCO/issues/SCO-520) | Curriculum W1 P2: everyday science nature and geography authoring | SCO-518 (P0) |
| P3 | [SCO-521](/SCO/issues/SCO-521) | Curriculum W1 P3: explanatory English and original short narratives | SCO-518 (P0) |
| P4 | [SCO-522](/SCO/issues/SCO-522) | Curriculum W1 P4: grounded follow-ups corrections and constraints | SCO-518 (P0) |
| P5 | [SCO-523](/SCO/issues/SCO-523) | Curriculum W1 P5: Ultra identity truthful limits and voice pairs | SCO-518 (P0) |
| R1 | [SCO-524](/SCO/issues/SCO-524) | Curriculum W1 R1: independent factual review and disjoint development suite | SCO-518 (P0) |
| R2 | [SCO-525](/SCO/issues/SCO-525) | Curriculum W1 R2: independent prose dialogue and persona review | SCO-518 (P0) |


## Authorized single iteration

[SCO-537](/SCO/issues/SCO-537) is the only released author-calibration child of P0. Eight fixture-only drafts in one Web reply; no independent review, export approval, automatic retry or further assignment. Original W1/P0 and the seven lanes remain held. A completed reply closes only this child.
