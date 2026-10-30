---
id: OPR.99.0.1.1
slice: 01-teacher-quant-cache
mission: lightning-teacher-match
stage: wip
updated: 2026-10-30
paperclip_issue: SCO-309
paperclip_owner: Tensor64 Training
intent: "Deliver source-bound convention teaching examples and a read-back-verified first round of teacher targets."
depends_on: []
---

# Slice: Record convention-topic teacher targets

Native work: **SCO-309**, successor of SCO-278. Keep Source Worker A's existing scorer ownership and WRX Lead's host authority. This slice is bounded by the initial 5M accepted-target coverage round; its first roughly 250k-position shard is a useful early checkpoint, not a universal minimum before other useful work can begin.

## Inputs and genuine dependencies

The authoring kit is installed at `experiments/convention_curriculum_v1/`. Existing reviewed teacher evidence is SCO-265: published exact-Base LFM2.5 8B Q4; all future runs still pin their actual artifacts. Source registration, exact final native formatting/projection and fresh atomic GPU admission are needed for the corresponding shard. No dependence on a new 16K teacher, an absent 24B quant, external senior-review reply, or completion of every topic before ready topics proceed.

## Measurable acceptance

1. **Authoring implementation:** source-bound prompts, question-to-answer lineage, persona rewrites, critic/repair, split-aware export and deterministic tests pass. Fixture results remain explicitly not scoring eligible; no local-model response is claimed without actual execution.
2. **First real authoring batch:** register source/fact families before expansion; request approximately 40 concept families with up to eight drafts each when sources are ready; record actual accepted/rejected counts and real target-token shares. Never manufacture facts to meet a quota. Eight small curated starter packets provide a first 64-draft round, not the whole corpus.
3. **Text-to-scorer interface:** only source-permitted, content-hash-reviewed, token-budgeted train rows enter the native adapter. Preserve UNCLEAN/model-review labels, exact teacher/student tokenizer and projection hashes, native role/EOS boundaries and assistant-only loss spans. References and critiques stay out of student input.
4. **Actual target delivery:** at least one completed new topic shard is closed, read back and hash/row/mass/valid-prefix verified. Report accepted target positions, topic/format totals, source coverage and useful end-to-end positions/sec. Finish the initial five-million coverage snapshot or publish the exact smaller valid manifest and documented shortfall; do not relabel plans as logits.
5. **Continuation:** source and cache identity prevent duplicate work; free admitted 4090 slots consume disjoint ready shards through the existing queue. GPU0/1 only under current host policy, no preemption, no GPU2/GLM, no new paid inference/cloud. Observe genuine host/lease/disk constraints without periodic LLM status polling.

## Evidence and exclusions

A model-generated syllabus is a plan. A quoted passage and critic approval do not prove semantic factuality or global decontamination. Evaluation-role rows, fiction labeled as fact, stale reviews, hidden reference context and unqualified teacher substitutes are rejected. Existing owner acceptance of disclosed data residuals remains valid; no new Board/human approval per example is added.

Successor student comparison SCO-302 consumes the explicit accepted snapshot from this slice. The native dependency remains real; its CPU preparation may happen before that snapshot. Raw training text and generated outputs remain in approved private storage. Original SCO-278 documents and failed attempts remain evidence.
