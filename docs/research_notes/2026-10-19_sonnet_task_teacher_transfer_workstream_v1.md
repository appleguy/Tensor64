# Sonnet task: teacher-on-our-tokenizer workstream plan + 8K vs 16K tokenizer protocol (2026-10-19 22:3x PDT)

From `t64-codesign`. Claude Sonnet, medium effort, ~90 min. Research + one committed plan note. No GPU/WRX80/console runs, no
downloads over 2 GB, no paid APIs. WebSearch/WebFetch primary sources (papers, repos, model cards with exact revisions, licenses).
Label REPORTED / MEASURED-LOCAL / ANALYTIC / HYPOTHESIS. Spend the time; verify actual current releases, do not assume.

## Owner request (verbatim, 2026-10-19 ~22:3x PDT)
"Should we consider a 16K tokenizer, or at least compare the quality to an 8K one? It sounds like moving the trainer model to the
same tokenizer is likely the better option, I don't think we should train our own teacher. Can you prove that this can work well and
keep the quality of the model? Launching work stream to choose and compare potential trainers. Evaluate things like compute and
quality. Imagine that you have any of the resources on either of the workstations available."
("trainer" = teacher model.)

## Context (read first)
- `2026-10-19_distillation_upstream_survey_v1.md` (note its CORRECTION block: data is not a ceiling), `2026-10-19_eval_instrument_upstream_survey_v1.md`,
  `2026-10-19_engram_learning_and_tokenizer_transfer_survey_v1.md` if it has landed (sibling task, same evening), ledger line 81.
- Our tokenizer: custom 8,192-token (find its files/spec in the repo; report path, type (BPE/unigram), byte fallback, normalization).
  Student: 11.4M unique dense params + Engram tables, 128-token context, English only. Corpus G1 (4.26-4.59B unique tokens) on WRX80;
  G2 (40-55B est.) in build. Val: fixed val seed 1996 n1024 (`val_rescore_v1`).
- Hardware (check `2026-10-17_wrx80_three_gpu_plan_and_queue_lanes_handoff_v1.md` and the ledger for exact GPUs/RAM): WRX80 (5955WX,
  ~275 GB RAM, RTX 4090 + 3090 GPUs, F: 4.4 TB free); Mac Pro (large unified memory; runs GLM Full via Colibri). Plan as if all are free.
- N64 head cost: 34.4 ms/token at vocab 8,192, d512 (MEASURED-PHYS); RDRAM high-water 6.5-6.6 MB of a 7.6 MB limit with the tied 8K
  matrix (~2.1 MB INT4).

## Part A: teachers on our tokenizer
1. Candidate teachers (<= ~8B, strong English, permissive license; verify current releases incl. late-2026 small Qwen and others):
   size, vocab, license, reported English quality, memory/throughput on a 24 GB GPU or Mac.
2. Transfer methods with open code: ZeTT hypernetworks, FOCUS, WECHSEL-style init, ALM/tokenkit cross-tokenizer distillation into the
   new vocab, plain embedding re-init + continued pretraining; reported quality retention vs compute, esp. to SMALL vocabularies.
3. PROOF PROTOCOL (the owner's "prove it keeps quality"): metrics that are tokenizer-independent: bits-per-byte on our fixed val text
   and on a public held-out set, before vs after transfer; a few standard zero-shot tasks before vs after; plus KD-usefulness checks
   (teacher top-k mass coverage in our vocab, calibration, agreement with original teacher on byte-level likelihood). Acceptance
   thresholds (e.g. BPB loss <= X% of the original). Per candidate x method: GPU-hours, memory, wall time on our hardware.
4. Then the KD pilot: teacher logits offline (top-k storage size at our vocab) vs online; student run on the 650M-token proxy vs L255
   recipe; acceptance on val NLL/BPB + the cloze instrument.

## Part B: 8K vs 16K tokenizer comparison protocol
Same data and compute, two tokenizers (how to build the 16K one compatibly), score in bits-per-byte (not per-token NLL), N64 cost in
words/s using the head cost model above (head GEMV and RDRAM fit, untied cart-resident input embedding), effect on 128-token context
coverage and Engram n-gram sparsity. Measure bytes/token for our 8K, a 16K, and the top teacher tokenizers on the same English
sample (MEASURED-LOCAL on CPU, small sample OK). Interaction: the teacher transfer must target the tokenizer we keep.

## Deliverable
`docs/research_notes/2026-10-19_teacher_transfer_workstream_plan_v1.md`: ranked teacher x method shortlist (max 4) with compute and
expected quality, the proof protocol with thresholds, a staged run plan (CPU-only steps first, then GPU steps with hours per GPU), the
8K vs 16K protocol, risks, and what not to build. <2,000 words + source table. Git: `bash scripts/check_upstream_main_only.sh`;
`git add <file>`; `git commit -m "..." -- <file>`; push main.
