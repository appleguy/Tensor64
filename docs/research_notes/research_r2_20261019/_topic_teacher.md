# Research brief R2-TEACHER: choose and prove a teacher moved onto our 8K tokenizer, plus 8K vs 12K/16K

## Owner request (verbatim, 2026-10-19)
"Should we consider a 16K tokenizer, or at least compare the quality to an 8K one? It sounds like moving the trainer model to the
same tokenizer is likely the better option, I don't think we should train our own teacher. Can you prove that this can work well and
keep the quality of the model? Launching work stream to choose and compare potential trainers. Evaluate things like compute and
quality. Imagine that you have any of the resources on either of the workstations available." ("trainer" = teacher model.)
Then: "You can try 12K if that makes more sense."

## Questions
1. Candidate teachers (<= ~8B, strong English, permissive license; verify current releases including late-2026 small Qwen and
   others): size, vocab, license, reported English quality, architecture quirks that affect tooling (e.g. linear-attention layers
   and their kernels), memory and throughput on a 24 GB GPU or a large-memory Mac.
2. Transfer methods onto a much smaller target vocabulary (~250K -> 8K): ZeTT hypernetworks, FOCUS, WECHSEL-style init, ALM
   cross-tokenizer self-distillation, plain re-init + continued pretraining, subset-copy when the small vocab is mostly contained in
   the big one; reported quality retention vs compute; known failure modes for small vocabularies.
3. Proof protocol: tokenizer-independent metrics (bits-per-byte on fixed text before vs after transfer, zero-shot tasks,
   byte-level likelihood agreement with the original teacher, KD usefulness: top-k mass inside the 8K vocab, calibration), with
   thresholds justified by published numbers; GPU-hours per candidate x method on our hardware.
4. Then the KD pilot: offline vs online logits, top-k storage at our vocab, schedules, and the controlled comparison against our
   plain-training recipe at a fixed token budget.
5. 8K vs 12K vs 16K tokenizer for the student: how to build the larger tokenizers compatibly, scoring in bits-per-byte, N64 cost
   (head time scales ~linearly with vocab), effect on 128-token context coverage and on n-gram memory sparsity; and which tokenizer
   the teacher transfer should target given the answer.

## Context (may read)
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-19_teacher_transfer_stage0_receipt_v1.md`,
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-19_teacher_transfer_gpu_run_sheet_v1.md`.

## Excluded (do not open)
`2026-10-19_teacher_transfer_workstream_plan_v1.md`, `2026-10-19_distillation_upstream_survey_v1.md`,
`2026-10-19_engram_learning_and_tokenizer_transfer_survey_v1.md` (Tensor64 docs/research_notes).
