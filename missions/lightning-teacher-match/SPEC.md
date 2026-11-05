---
id: OPR.99.0.1
mission: lightning-teacher-match
stage: wip
updated: 2026-10-30
intent: "Produce a source-grounded convention education and qualified teacher targets that the actual tiny N64 student can consume."
paperclip_goal: a58ce6c0-6d8f-49d9-9a8c-8b70ede4b10f
---

# Mission: Convention education and teacher data

## Current contract

Produce the source-grounded education and supervision for the short, coherent, charming Ultra answers in the root [SPEC.md](../../SPEC.md) and [USER_REQUIREMENTS.md](../../USER_REQUIREMENTS.md), targeting the physical convention demonstration by November 30, 2026. Ultra is the cheerful N64 herself; persona is taught from early education alongside general science and the 35/25/20/15/5 topic mix. Sources: owner reopening November 4 in [T-44 (source-of-truth repair)](https://mac.local/T/issues/T-44); [SCO-864 (Tensor64 major thread), Path to Nov 30](https://mac.local/SCO/issues/SCO-864#document-plan-nov30), workstream A.

Use the tokenizer of record: 16,384 IDs derived per teacher, English-only generation, byte fallback for input, and Markdown/thinking/control representation. Frozen Ultra16K is a rejected deliverable, retained as a research control. Source: [SCO-864 decision card, Tokenizer scope](https://mac.local/SCO/issues/SCO-864#document-decision-card).

The current November plan uses sequence-level supervision; logit KD is shelved pending a larger own 16K model. Preserve existing cache, teacher, tokenizer and matched-run evidence, but do not treat the old exact-Base-only selection or soft-target-cache completion below as the current universal training prerequisite. Current recipe/split work is [SCO-869 (G2-B recipe)](https://mac.local/SCO/issues/SCO-869) and [SCO-873 (evaluation integrity)](https://mac.local/SCO/issues/SCO-873). Source: plan-nov30 workstream A. This reconciles the mission contract; it does not edit slice owners' work or launch compute.

## Readiness and evidence

**`active` means in scope, not runnable.** This applies to this mission and its slices: resolve the actual data/artifact dependencies and obtain fresh resource admission for the specific job. Current assignments and readiness live in SCO-864 and the assigned issues, not the legacy scaffold's order/status fields. Source: [mission-hierarchy synthesis, Source-of-truth gaps](/Volumes/NVM/Vision/linked/tensor64-project_mission_hierarchy_synthesis.md); T-44.

Keep source/split lineage, accepted and rejected examples, measured lengths/coverage and UNCLEAN residuals. Score coherence, factuality, clean stopping and persona separately; never train evaluation/lockbox roles. Preserve historical PROGRESS/PROOF and other agents' dirty files. Sources: root SPEC standing project constraints, plan-nov30 quality workstream and the preserved mission proof contract below.

## Superseded — 2026-11-05

The former mission outcome, teacher/cache selection and dependency snapshot are retained below as evidence. The current contract above and SCO-864 supersede conflicting execution wording. The legacy mission path and slice names remain for reference continuity.

<details>
<summary>Previous mission contract (retained)</summary>

## Project investment and outcome

Tensor64 is the long-lived investment in N64-native language capability, hardware execution, data and reusable scientific evidence. This Mission succeeds when a bounded, factually supported, public-safe Ultra education and verified soft targets actually feed student training. A beautiful prompt, a synthetic fixture, or a successful agent exit is not a produced training cache.

The legacy `lightning-teacher-match` path is retained to preserve references. The October 27 Lightning-only selection and OpenRig operating instructions are historical; current owner direction permits the qualified published exact-Base LFM2.5 8B teacher and a source-bound convention curriculum. No custom teacher quant, post-trained substitute, private-chat import, new paid inference or automatic GPU2 use is authorized. Original Lightning and tokenizer evidence remains intact.

## Measurable mission success

- Grounded topics, original fiction and explicit fictional character rules are kept distinct; source groups and concept families inherit splits before variants are created.
- Local author/critic models produce short complete examples; exact draft/source/review hashes, rejected examples, measured student-token lengths, and realized topic/format counts are retained.
- The real teacher cache binds exact published weights, native teacher and student tokenizers, projection, final role/EOS formatting, supervised spans, valid prefixes and retained probability mass. At least one completed shard is read back and verified; corpus coverage and useful production rate are measured.
- Student consumption and matched evaluation use those same artifacts without hidden author-reference context, training on held-out data, or treating a metadata check as semantic truth. Remaining UNCLEAN data uncertainty is explicit.
- The physical demonstration ultimately generates new coherent text on the N64. Teacher/cache work supports that parent mission; it does not substitute for it.

## Bounded slices and real dependencies

| Slice | Current native owner/work | Outcome and real prerequisite |
|---|---|---|
| `01-teacher-quant-cache` | Tensor64 Training, SCO-309 (successor of SCO-278); scorer provenance from SCO-265/139 | Source-bound authoring, accepted topic data and the bounded first target-cache coverage round. Each ready shard needs its own valid data/projection and fresh actual GPU admission, not a complete persona corpus or a healed 16K teacher. |
| `02-tokenizer-match` | Existing Training adaptation successor; preserve its live native owner | Optional vocabulary adaptation with its own measured semantics/quality evidence. It is not a prerequisite for using the working full-vocabulary teacher. |
| `03-student-iterations` | Tensor64 Training, SCO-302 under the existing matched-quality Mission | Same-data staged/blended comparison. Native dependency is SCO-309's accepted common dataset/cache; CPU design can proceed earlier. |
| `04-eval-integrity` | Existing producer/reviewer ownership | Preserve actual split/mapping checks and unresolved evidence. Findings constrain claims, not a new general permission gate. |

The authoring implementation is `experiments/convention_curriculum_v1/`; `PROJECT_MISSION_SLICES.md` maps the same native objects. There is no second queue, new standing agent, or task per prompt stage. Native Paperclip comments/documents hold live state. Historical `PROGRESS.md`/`PROOF.md` and original cancelled issues remain provenance; do not revive their execution or overwrite another agent's dirty notes.

</details>
