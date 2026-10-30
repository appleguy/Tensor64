---
id: OPR.99.0.1.3
slice: 03-student-iterations
mission: lightning-teacher-match
stage: wip
updated: 2026-10-30
paperclip_issue: SCO-302
paperclip_mission: 74459cd3-9c64-4396-9053-4c170adcac77
paperclip_owner: Tensor64 Training
intent: "Choose staged or blended convention education using a genuinely matched student comparison."
depends_on: [01-teacher-quant-cache]
---

# Slice: Compare staged and blended student training

Native work: **SCO-302**, under the existing **Matched student quality and memory fit** Mission. The local historical path is retained for continuity, not another task. SCO-279, SCO-196 and SCO-256 are predecessors/evidence; an uncertain prior external prompt must not be resent automatically.

## Success and actual dependency

Use the explicitly accepted common source and teacher-cache snapshot from SCO-309 to compare the training order. The native SCO-302 -> SCO-309 dependency is already present. CPU sampler/configuration preparation can proceed before that snapshot, but model training cannot claim a matched comparison without it. A full new 16K teacher, blanket senior review and all future curriculum coverage are not prerequisites.

## Bounded comparison

- Preserve useful existing checkpoints. Two identical copies may run continued education; do not describe that as proof about training from scratch. A from-scratch claim needs matched fresh initialization.
- Match architecture, tokenizer, source/fact-family splits, teacher/cache/projection, base/init, sequence length, optimizer/LR schedule, deployed quantization schedule, cumulative supervised positions and paired seeds. Track forward/input tokens, unique source bytes, repeats and GPU-hours separately.
- Control: the same 45% prose, 45% grounded dialogue and 10% persona target positions presented sequentially. Challenger: first 20% of training at70/25/5, middle60% at45/45/10, final20% at20/65/15. The cumulative mixture is identical. Initial ratios are hypotheses, not established optima.
- Start with two paired seeds at a meaningful matched horizon when resources permit. Report uncertainty and null/unfavorable outcomes; do not declare victory from an early noisy loss or a different amount of data.
- Joint MoE/router/Engram learning must have useful gradients, causal table lookups and exported deterministic routing. No forced one-topic-per-expert scheme or personal-memory feature. Student quantization-aware training uses its actual N64 format; teacher checkpoints remain professionally published exact-Base selections.

## Acceptance evidence

1. Tested deterministic mixture/loss-mask accounting and frozen matched arm manifests/commands.
2. Native admitted training receipts with UUID-matched leases and output checkpoint identities; no unrelated job/GPU2 disruption or paid inference.
3. Source-disjoint selection and confirmation results: shared-byte loss plus generated coherence, relevance, factual accuracy, short constraints, repetition, clean stopping and public-safe persona scored separately. Preserve actual accepted and rejected samples privately. Never train on those evaluation roles.
4. Deployed-precision/export checks and source-backed N64 memory/latency evidence; no HOST or synthetic-pipeline result is promoted to coherent PHYS generation. An exact whole-model measurement may remain pending and must be labeled so.
5. Clear adoption decision or unresolved trade-off returned to the Mission owner. Preparation, queued jobs, running jobs and evaluated checkpoints are distinct states.

Existing broad architecture alternatives remain in the parent quality Mission. This slice compares education order, not unrelated architecture, data amount or tokenizer changes. No universal Tick-before-ROM gate, independent review requirement, separate scheduler, or additional owner settings click is introduced.
