# Student tokenizer definition and adaptation: problem statement (draft v1, 2026-11-10 11:22 PST)

Status: owner-vetted (selector answers below). It states the problem we are solving, not a method. Earlier choices (16K, BPE subset of the teacher, merge closure, ASCII-only pieces) are prior work to compare against, not requirements.

## The problem
Tensor64 trains a small student language model (about 100M parameters or less) that runs on a physical Nintendo 64 at roughly 1 token/s. Its knowledge comes largely from a much larger teacher model through distillation. For **any given teacher**, we need:
1. a **student tokenizer** that represents the student's target language subset as efficiently as possible on the N64; and
2. a **published, validated way to train the student from that teacher across the two tokenizers**, including how to handle positions where the two tokenizers do not line up.

Each student tokenizer may be bespoke to its teacher. If we change teachers, we expect to rebuild the tokenizer and retrain the student.

## What "efficient" means here (owner: training effectiveness first, speed second)
- **Primary objective.** How effectively the student learns from the teacher through this tokenizer, measured as held-out student quality after a matched distillation and training budget. It is expected to track answer quality.
- **Secondary objective: N64 speed.** Each generated token costs a fixed amount plus an output-head cost that grows with vocabulary size. Fewer tokens per answer and a smaller head both save time, and they pull in opposite directions. Speed decides between candidates of similar training effectiveness. Vocabulary size is free.
- **Prompt encoding** runs on the N64 too, so it must stay cheap per input byte. Decoding is a table lookup.

## The language subset (owner-vetted)
- **In scope:** standard English short answers, chat turns and short stories.
- **Markdown:** light formatting is welcome only if it does not reduce the student's ability to write basic coherent text.
- **Out of scope:** code, other scripts and non-English characters.
- **Input:** text is normalised to the subset before encoding (for example accents to ASCII). Characters with no easy conversion may be dropped or become a single unknown token. Lossless byte fallback is NOT required.

## Distillation suitability (owner: let the evidence decide how much the tokenizers may differ)
- **Training signal.** The teacher's predictions must become usable training signal for the student.
- **Mismatched positions.** Exact correspondence is preferred where the tokenizers allow it. Approximate mappings, fallbacks, or leaving some positions out of the distillation loss are acceptable if published work supports them and we measure what is lost.
- **Teacher cost.** Teacher-side scoring cost, in teacher passes per student position, counts toward the decision.
- **Thinking teachers.** Teachers may be post-trained reasoning models. A design that keeps teacher signal for thinking tokens, even if the student trains only on answers, is a plus.

## Constraints that are real
- The student must be trainable on our hardware (WRX80 GPUs) within a normal run.
- The tokenizer table and head must fit the N64 memory plan (RDRAM plus cartridge).
- Use published techniques with external evidence, and adopt existing implementations where they exist. Do not invent a new method.

## Out of scope
Choosing the teacher (a separate decision), the model architecture, and curriculum content.

## Prior local work (inputs, not conclusions)
- LITERATURE_v1.md (/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v1/, 195 sources, 11-09/10).
- Web syntheses in /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-tok-strategy-20261109/ and t64-think-kd-20261109/; the owner rejected the keep-16K conclusion as anchored on what was already locked.
- TEACHER_FIT.md (per-teacher 16K subsets, in-sample), BAKEOFF_v2.md, SCORECARD_v1.md, and the closure-free comparison lane t-tok-closure-free.
- docs/research_notes/2026-10-23_tokenizer_design_packet_v1.md, 2026-11-03_headrank_english_tokenizer_decision_space.md, 2026-11-04_tokenizer_decode_table_sc64_placement_v1.md.

## Owner answers ({{dt}}, selector)
- **Input characters:** normalise then encode; unconvertible characters are dropped or become unknown. No material support is needed.
- **Objective:** training/distillation effectiveness first; speed second.
- **Text types:** answers and chat turns, plus short stories. Markdown only if it does not hurt basic coherence.
- **Tokenizer mismatch:** let the evidence decide. Any published method or fallback is allowed, with the loss measured.
