# Sonnet research task: distillation from a larger teacher for Tensor64, upstream-first (2026-10-19 22:0x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Timebox ~60 min. Research + one committed note only: no GPU, no
WRX80, no console/SC64, no model downloads over 2 GB, no paid APIs. Use WebSearch/WebFetch for primary sources (papers, official
repos, model cards); record URL + version/commit/date + license for every candidate. Mark each claim REPORTED, MEASURED-LOCAL or
HYPOTHESIS.

## Owner request (verbatim, 2026-10-19 ~21:5x PDT)
"Where are we on doing these two things, maximally benefiting from state of the art and existing publications and open source
initiatives rather than just rebuilding from your intrinsic knowledge? - Try distillation from a larger teacher model. - Build a
better benchmark than MC600, which it judges too noisy for these deltas." Owner selector: I lead both, upstream-first, "except use
a sonnet medium agent(s) for research".

## Context (read these first; do not repeat them)
- Prior decision 2026-10-17 (`docs/research_notes/ULTRA_DECISION_LEDGER.md` line 81) and surveys
  `2026-10-17_gap_A_distillation_schedules_v1.md`, `..._v2.md`, `2026-10-17_gap_A_deep_research_chatgpt_v1.md`,
  `2026-10-19_capacity_prior_art_training_data_v1.md`: sequence-level KD first; no bulk cross-tokenizer logit KD. Used so far only
  for instruction following (teacher IF SFT waves 27-29: real but small lift, ~+4 pp prompt-strict).
- Fable W4 (`2026-10-19_w4_review_fable_v1.md` line 72): "top-k logit KD from a ~0.5-1B English teacher ... Test: 650M run with KD
  vs L255-650M; accept if dNLL < -0.04 and the cloze metric moves."
- Student: tiny English LMs, ~10-80M params, custom 8,192-token tokenizer, 128-token context, custom PyTorch model
  `experiments/t64_quality/t64cs_hybrid.py` (looped blocks, MoE with prev-token routing, hashed n-gram Engram tables, INT4 QAT).
  Data-limited: ~962M unique general tokens, so long runs repeat data ~10x. GPUs: WRX80 RTX 4090 + 3090 (24 GB each).

## Questions
1. Mechanisms and current SOTA, with the best primary sources and any results at <=100M students: logit KD with a same-tokenizer
   teacher (online vs offline top-k logits; storage/computation at our vocab 8,192; temperature/alpha schedules; how Gemma 2 and
   Llama 3.2 small models used teacher logits in pretraining, per their reports); cross-tokenizer KD (ULD, ALM/tokenkit, DSKD, newer);
   sequence-level / rephrased-data KD (WRAP-style rephrasing, synthetic textbook data); teacher-guided data selection (MiniPLM);
   on-policy KD (GKD, MiniLLM) for post-training; distillation scaling laws (teacher size vs student size, capacity gap, compute
   threshold) and KD under data repetition.
2. Teacher options for us: (a) train our own larger teacher with our tokenizer on our corpus (what size, cost on 4090/3090); (b) an
   open model via cross-tokenizer methods; (c) teacher-rewritten text. Pros/cons and expected gain for each, with sources.
3. Open code to reuse (repo, license, last release, maturity, fit with a custom PyTorch model): e.g. TRL GKD trainer, DistillKit,
   torchtune KD recipes, MiniPLM code, tokenkit, others found.
4. Architecture-specific notes: KD with looped/recurrent-depth models (per-loop deep supervision?), MoE students, n-gram/Engram-style
   memory tables, QAT students (self-distillation from the FP model).

## Deliverable
`docs/research_notes/2026-10-19_distillation_upstream_survey_v1.md`: (a) what changed since the 2026-10-17 verdict, if anything;
(b) a ranked list (max 3) of concrete KD experiments sized to our GPUs, each with teacher, KD method, reused code, data, compute
estimate, control, and acceptance criteria (NLL and the new cloze instrument); (c) what NOT to build. Under 1,500 words plus a
source table. Git: `bash scripts/check_upstream_main_only.sh` first; other agents share this checkout and index: `git add <file>`
then `git commit -m "..." -- <file>`; never `git add -A`; push to main.
