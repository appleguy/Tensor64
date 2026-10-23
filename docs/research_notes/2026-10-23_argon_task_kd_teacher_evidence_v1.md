# Task (Argon High): evidence review + experiment design for teacher choice in tiny-MoE + Engram knowledge distillation

**Ask.** Answer six questions with primary-source evidence and finish with a minimal experiment ladder. Web search IS needed (arXiv, Hugging Face, vendor reports). Save after each question (checkpoint): output files below grow incrementally; if quota ends, what is saved must stand alone.

**Setting (read in this order, 10 min):** `docs/research_notes/2026-10-22_distillation_tokenizer_action_v1.md`, `2026-10-23_teacher_route_cost_v1.md`, `2026-10-23_kd_teacher_conditioning_v1.md`, `2026-10-23_teacher_cache_writer_v1.md`, and the frozen KD pre-registration (`rg -n 'KD ROW B2-50' docs/research_notes/ULTRA_DECISION_LEDGER.md`). Student: tiny MoE + hashed n-gram memory (Engram), d_model 512, 8K-12K vocabulary, QAT, trained on 50 M-650 M tokens on 24 GB GPUs. KD = teacher-forced scoring of text, full-vocab logits projected to the student vocabulary, sparse cache (top-32 + tail bucket, no renormalisation, loss -tail*log(1-p_top)), targets only where student and teacher token boundaries coincide (81-88% of positions), plain CE elsewhere. Measured teacher so far: Qwen3.8-Flash-Next (post-trained, 4-bit, 125B-A6B + n-gram table) at 0.658 bits/byte, top-32 mass 0.973, 321 tok/s on the Mac. A separate Luna job is surveying which open-weight teachers exist; do not redo that.

## Questions (each: findings with sources, labels REPORTED / MEASURED-SOURCE / ANALYTIC / HYPOTHESIS, and what it means for us)
1. Base vs post-trained teacher for pretraining-stage logit KD: evidence on sharpening, calibration and soft-target richness; handling (temperature, mixing with CE, label smoothing).
2. Teacher size vs student size: capacity-gap evidence (teacher assistants, optimal ratios, when a bigger teacher stops helping) for students from ~100 M to a few B parameters; what a same-tokenizer size ladder should look like.
3. Sparse top-k logit caching: is our top-32 + tail design sound? Known bias/variance results (e.g. "Sparse Logit Sampling", arXiv 2503.16870, and later work), k needed, importance-sampling alternatives, and what to log to detect trouble.
4. Cross-tokenizer KD with partial alignment while leaving the teacher untouched: methods (likelihood matching, byte/character-level marginalisation, DSKD, MinED, universal logit distillation, others), compared with our mask-and-CE approach; the per-position weighting question (global (1-l)*mean(CE)+l*mean(valid KD) vs per-position (1-l*m)*CE_i + l*m*KD_i).
5. KD into MoE and hashed-memory students: published evidence on effects on router/expert specialization, load balance, routing collapse, and on hash-embedding or n-gram memory tables; failure modes and what to log.
6. A minimal decisive ladder: at most 6 arms, each <= ~1 GPU-hour on one 4090, reusing ONE teacher cache per tokenizer, answering 1-5 empirically, with decision rules in our style (fixed-set NLL, band +-0.0079, one seed then a second seed before adoption). Name which questions the ladder cannot answer.

## Output (all under `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/argon_kd_evidence/`)
`README.md` (what this group of files is), `summary.md` (one page, answers first), `evidence.md` (per question), `design.md` (question 6), `sources.md` (URL, date, what it supports). Finish line: all six answered, >= 20 primary sources opened (papers, code, model cards), contradictions listed, unknowns stated as unknown.

## Never
Download model weights, run GPU jobs, call paid APIs, write outside the output dir, commit, or message other agents. Authorized: a final receipt to t64-codesign (path of `summary.md` + any blocker) through the fleet's usual mail.
