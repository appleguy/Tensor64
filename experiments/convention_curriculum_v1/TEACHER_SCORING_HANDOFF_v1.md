# Tensor64 teacher-scoring handoff v1 (2026-11-01)

**Status: HOST / MODEL-REVIEWED / UNCLEAN / NOT YET TEACHER-SCORED.** This is a verified student-native candidate shard, not a completed logit cache and not authorized as a production training set.

## Source of authority

- Frozen C1: `contract_v1/CURRICULUM_SPEC_v1.json`, `contract_v1/SOURCE_FAMILY_REGISTRY_v1.json` (SCO-365, commit `997dfc5d`).
- OV-001 outcome C: preserve source roles, hold Moon/seasons and four NASA exploratory INNER_DEV families (SCO-309, commit `ef60cf20`).
- Existing teacher/tokenizer work: SCO-301; source scorer/data owner: SCO-295; matched student trial: SCO-302; student baseline: SCO-339.
- Native Ultra16K ABI: exact `tokenizer.json` SHA `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`, vocab 16384, EOS=0, PAD=1; 256 total-token context; 96-token max assistant answer.

## Immutable private input

Base: `/Volumes/NVM/Tensor64-Private/working/convention_curriculum_v1_20261101/ULTRA16K_TRAIN_EXPORT_v1_C1_FINAL_20261101/`

- `ULTRA16K_TRAIN_EXPORT_v1.json`: SHA256 `cff97d4a5053119befe47723db1f87966ae1aaac53777fe01a864086f6d57708`.
- `TEACHER_SCORING_INPUTS_v1.jsonl`: 21 scoped candidate records with source/fact-group identity, rights class, native tokenizer pin, author/independent-critic review hashes, student-visible messages, EOS and mask hashes.
- `train_ultra.bin`: little-endian uint16 token IDs, 1,266 total positions.
- `train_ultra.assistant_mask.bin`: one byte/position, sum=733 supervised assistant and EOS positions.
- `train_ultra.doc_spans.jsonl`: all 21 contiguous documents, source provenance, role segments, per-document SHA, EOS and exact prefix hashes.
- `tokenizer.json`: exact 16K student tokenizer.
- `READBACK_VERIFICATION_v1.json`: entire corpus independently re-read, hashes/mask geometry, no PAD or user-label leakage verified.

All files are read-only inputs to the **existing** scorer program. Do not lift source, evidence snippets, critic text, answer keys, or author instructions into the student prompt. The student serialization omits forge's generic system message to match the existing `User: ` / `Assistant: ` Ultra16K ABI; no source context was slipped in.

## Qualification funnel

Nine authoring packets; 64 actual stronger-model drafts; 37 model-review accepted, 27 repair-held. Of those 37, 16 are **not** admitted by C1: six seasons OV-001, five neutral identity answers in an Ultra-persona-only format cell, and five in-character conversation answers in a neutral-dialogue-only cell. Final 21 = 37 minus 16, no fabricated accepted rows. Source and family roles were never relabeled.

Author: subscription Claude Sonnet 5.5. Critic: fresh-context Claude Opus 5.5 or, for one N64 packet, Codex GPT-6.1 Terra. The N64 raw critic file later changed after a sealed review bundle was bound; preserve the original sealed verdicts, don't promote the subsequently different raw verdict. The incident receipt is `n64-basics/REVIEW_RAW_MUTATION_INCIDENT_v1.json`. NOAA had one nonsemantic nested JSON field removed with an explicit author schema-repair receipt, followed by fresh independent review.

## Ownership and next strict gates

1. SCO-295 checks the frozen C1 registry, all received source SHA, mask and role spans, then performs actual Nemotron/LFM native-vocabulary scoring on this exact admitted input. Do **not** infer factual certification from teacher logits.
2. SCO-301 must provide post-trained instruction-teacher weight/tokenizer and template revisions, EOS handling, native logits, target alignment and probability-mass/cache receipts. Do not confuse pretrained Base checkouts with the two approved production instruction-teacher candidates.
3. Model launch needs fresh per-GPU reservation and hardware-safety admission. User authorization of a free RTX 4090 does **not** override the unresolved `nvlddmkm` system event 153 and other active GPU2 reservations. No model was evicted and no scoring GPU was launched here.
4. SCO-302 may then consume fixed scored shard with identical student init, tokenizer, source multiset, targets, position count, optimizer, QAT schedule, and seeds in staged and integrated curricula. The physical N64 Goal remains ultimate acceptance.
5. Locked Stage A/B eval and known residual hits remain untouched and UNCLEAN. This source qualification is **scoped** and does not assert independent semantic or global disjointness.

**Actual teacher-scored shard count: zero.** **Actual downstream student consumption of these new records: zero.** This is an exact recorded admission dependency, not a placeholder claim of completion.
