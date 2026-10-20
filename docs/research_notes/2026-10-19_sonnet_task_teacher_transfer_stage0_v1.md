# Sonnet task: teacher-on-our-tokenizer Stage 0 - pins, licenses, tokenized sets, teacher BPB + subset scorer code (2026-10-19 23:0x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Owner (22:3x): "It sounds like moving the trainer model to the same
tokenizer is likely the better option, I don't think we should train our own teacher. Can you prove that this can work well and keep
the quality of the model? Launching work stream to choose and compare potential trainers. Evaluate things like compute and quality.
Imagine that you have any of the resources on either of the workstations available." Plan:
`docs/research_notes/2026-10-19_teacher_transfer_workstream_plan_v1.md` (Stage 0 and Stage 1 rows, Part A.4 protocol).

Scope: Stage 0 on the Mac, code + CPU tests. No GPU, no WRX80 access, no training. Do NOT load Qwen or any real model for inference
on this Mac while GLM Full is decoding here (it is now; do not disturb it): write and test the code against a tiny randomly
initialised HF model built locally. Downloads are fine: set `HF_HOME` to `/Volumes/NVM/Tensor64-Private/working/hf_cache` (never
`~/.cache`, home or /tmp). Files: new `experiments/teacher_transfer_v1/` (+ tests); data under
`/Volumes/NVM/Tensor64-Private/working/teacher_transfer_v1/`.

## Do
1. Pin revisions (commit sha) and licenses from the HF API for: Qwen3.5-0.8B-Base, Qwen3.5-2B-Base, Qwen3.5-4B-Base, Olmo-3-7B
   (base), with config facts (params, vocab, tied embeddings, layer types incl. DeltaNet/linear-attention and which kernels the
   modeling code needs). Download the 0.8B and 2B tokenizers + configs; download the 0.8B weights (needed for Stage 1 later).
2. Tokenize the protocol sets (val_rescore_v1 text seed 1996 n1024; FineWeb-Edu eval docs outside the tokenizer-training ranges;
   wikitext-103 test) with our frozen 8K tokenizer and each teacher tokenizer; record bytes/token per tokenizer and set sha256.
3. `teacher_bpb.py`: BPB (total NLL bits / UTF-8 bytes on identical byte strings) for an HF causal LM on 1,024-byte windows and on
   128-student-token-equivalent windows; batch-1 CPU path and a CUDA path (for the GPU host). Test on the tiny model.
4. `subset_exact_scorer.py`: Phan-style exact scoring of text under our 8K segmentation with a teacher whose vocab contains our
   tokens (95.3% exact strings per the plan): map 8K ids to teacher ids where exact, report coverage, and compute the teacher's
   likelihood of our segmentation (the "non-canonical drift" check) - document exactly how non-mapped tokens are handled. Test on
   the tiny model with a synthetic vocab.
5. `transfer_init.py` skeleton: build the 8K embedding/head slice by row copy for exact tokens + FVT init for the rest; unit test
   that copied rows are bit-identical.
6. A GPU run sheet for Stage 2 (baseline BPB of original 0.8B/2B/4B, forward only) and Stage 3 (#1 transfer of 0.8B): exact commands,
   expected memory and hours (ANALYTIC, from the plan), inputs, outputs. I send it to the T64 Lead (queue owner).
7. Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your files,
   `git commit -m "..." -- <paths>`; push to main. Receipt: `docs/research_notes/2026-10-19_teacher_transfer_stage0_receipt_v1.md`.
