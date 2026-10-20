# Research brief R2-KD: distillation from a larger teacher into an N64-sized English LM

## Owner request (verbatim, 2026-10-19)
"Where are we on doing these two things, maximally benefiting from state of the art and existing publications and open source
initiatives rather than just rebuilding from your intrinsic knowledge? - Try distillation from a larger teacher model. - Build a
better benchmark than MC600, which it judges too noisy for these deltas." Later: "The idea of distillation sounds potentially
compelling to help us get more out of small parameter sizes."

## Questions
1. Mechanisms and the current state of the art, with results at <= 100M-parameter students where they exist: logit KD with a
   same-tokenizer teacher (online vs offline top-k logits; storage at vocab 8,192; temperature and KD-weight schedules; how
   recent small open models (e.g. Gemma 2/3, Llama 3.2, Qwen3/3.5, SmolLM, MobileLLM and newer) used teacher logits in
   pretraining, per their reports); cross-tokenizer KD (ULD, DSKD, ALM, newer); sequence-level / rephrased-data KD (WRAP-style
   rephrasing, synthetic textbooks); teacher-guided data selection (e.g. MiniPLM); on-policy KD (GKD, MiniLLM) for post-training.
2. Distillation scaling laws and the capacity gap: teacher size vs student size, when KD beats plain training at equal compute,
   KD with abundant vs repeated data, how much a 100-200x larger teacher helps or hurts a ~10-80M student.
3. Teacher options for us, with expected gain and cost on our GPUs: (a) an open teacher moved onto our 8K tokenizer, then
   same-tokenizer logit KD; (b) an untouched open teacher with cross-tokenizer KD; (c) teacher-rewritten / synthetic text;
   (d) training our own teacher on our tokenizer (owner leans against it; say if the evidence disagrees).
4. Architecture-specific: KD into looped / recurrent-depth students (per-loop or deep supervision?), MoE students, students with
   hashed n-gram memory tables, and QAT students (self-distillation from the full-precision model).
5. Open code to reuse (repo, license, last release, maturity, fit with a custom PyTorch model): e.g. TRL GKD trainer, DistillKit,
   torchtune KD recipes, MiniPLM, tokenkit, and anything newer.

## Context (may read)
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-19_teacher_transfer_stage0_receipt_v1.md`,
`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-19_w4_review_fable_v1.md`.

## Excluded (do not open)
`2026-10-19_distillation_upstream_survey_v1.md`, `2026-10-17_gap_A_distillation_schedules_v1.md`, `..._v2.md`,
`2026-10-17_gap_A_deep_research_chatgpt_v1.md`, `2026-10-19_teacher_transfer_workstream_plan_v1.md` (all in Tensor64 docs/research_notes).
