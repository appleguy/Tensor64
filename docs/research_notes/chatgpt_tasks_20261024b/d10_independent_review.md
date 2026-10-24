class: deep-review
decision: Which numbers and policies in the codesign lead's v3 deliverables (tokenizer-compatibility tool and note, P1 projection policy, Q16 freeze packet) are wrong or unsupported before t64-training freezes the v3 manifest; t64-codesign applies fixes.
power: High
over-cap: owner 2026-10-24 ~1:3x PM: "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"

# Independent review of the v3 codesign deliverables, with recomputation

Owner words (2026-10-24 ~1:3x PM): "question assumptions, go deep". This is a blind second reader of work written by the agent that dispatched you; do not defer to its conclusions.

Read first (repo root /Volumes/NVM/AI_Coding_Projects/Tensor64, read-only): docs/research_notes/2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md; experiments/teacher_transfer_v1/{tokenizer_compat_v3.py,teacher_p1_map.py,teacher_cache_packet.py,kd_cache_v1.py,tt_common.py} and tests; docs/research_notes/2026-10-24_q16_trial_prereg_freeze_packet_v1.md. Inputs for recomputation (read-only): tokenizer files under /Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/downloads/{qwen3.5-35B-A3B-Base,nemotron-3.5-lightning-30B-A3B-Base,gemma-4-26B-A4B}/tokenizer.json and tokenizer_design_v1/t64_qwen_mix_16384.tokenizer.json, student experiments/t64_quality/tokenizer.json, excerpts .../distillation_tokenizer_20261022/common_train.jsonl (public web text, 1,920 documents).

Do, in order:
1. Recompute independently (your own code, not the repo's tool) boundary coverage, teacher-kept, exact-occurrence and exact-bytes fractions for the three teachers against both students. Report any disagreement larger than 0.05 percentage points and find its cause.
2. Audit the metric definitions: is "boundary coverage" the right quantity for soft-label usability? Are the SentencePiece (Gemma) byte-span rules right for leading-space handling, normalisation and byte-fallback? Is the bootstrap valid (document-level, 2,000 draws) and is the 'excluded occurrence mass' reading correct?
3. Audit the P1 policy: first-student-token projection collisions, treatment of added tokens, the Nemotron EOS-pair choice (`</s>` id 2 to student id 0 versus `<|im_end|>` id 11), and any silent mass loss.
4. Read the Q16 freeze packet for internal inconsistencies (exposure units, seeds, scorer, byte budgets, stop rules) and for statements the repo does not support.
5. For every defect, write the failing test (in the task directory) and the proposed fix as a patch-style diff. Rate each: blocks freeze / fix before use / cosmetic.

Definition of done: review_v1.md (findings table: id, file:line, claim, recomputation, severity, test, fix) plus the test files and diffs. State clearly what you could not check.
Never touch: repositories (read-only; write only in the task directory), downloads, GPU, other hosts.
