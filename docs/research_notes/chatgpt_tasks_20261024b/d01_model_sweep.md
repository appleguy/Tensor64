class: writeup
decision: Which open-weight checkpoints beyond the v3 shortlist join the teacher candidate manifest or are explicitly disqualified, and which of our selection assumptions cost us a strong model; t64-training freezes the manifest, t64-codesign applies the tokenizer and N64 axes.
power: High
over-cap: owner 2026-10-24 ~1:3x PM: "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"

# Have we missed any more modern teacher models? Independent sweep with primary sources

Owner words (2026-10-24 ~1:3x PM): "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models". Earlier owner rules: use a model released in the last 6 months if possible, never older than 9 months (so released 2026-04-23 or later preferred, never before 2026-01-23); licence is never a gate (private fair use); "If you find any reasons like missing tokenizer to disqualify some candidates, that is fine."

Context: Tensor64 trains a ~90M-parameter language model for a Nintendo 64. We choose a teacher whose next-token distribution is distilled into it; the teacher only needs to produce scored likelihoods on a single 24 GB GPU (Q4 or NF4 is fine), it does not need to be chat-capable. Current v3 shortlist: Qwen3.5-35B-A3B-Base, Nemotron-3.5-Lightning-30B-A3B-Base, Gemma-4-26B-A4B, LFM2.5-8B-A1B-Base, OLMo-Hybrid-7B.

Read first (repo root /Volumes/NVM/AI_Coding_Projects/Tensor64, read-only, via Desktop Commander):
- docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md (sections 2, 4, 5, 12: the 20-checkpoint table and what was measured)
- docs/research_notes/2026-10-23_teacher_landscape_beyond_qwen_v1.md and 2026-10-23_teacher_selection_factors_and_engram_moe_plan_v1.md
- docs/research_notes/2026-10-23_teacher_survey_luna_v1.md and 2026-10-24_teacher_benchmark_v2_deep_research.md (untracked in the canonical checkout, read-only)
- docs/research_notes/2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md (the tokenizer axis; a missing tokenizer file disqualifies a candidate on that axis)

Do, in order:
1. Write your own query log FIRST (sources searched, dates, URLs) before looking at our shortlist: Hugging Face hub listings sorted by creation date and the organisation pages of Qwen, Google, NVIDIA, Meta, Mistral, Microsoft, AI2, Liquid AI, IBM, DeepSeek, Zhipu, Moonshot, MiniMax, Tencent, Baidu, ByteDance Seed, StepFun, Xiaomi, Cohere, Apple, Hugging Face, TII, inclusionAI, Arcee, plus release announcements and leaderboards. Pay special attention to anything released after 2026-10-01, which earlier surveys may predate. Then diff against the models already considered in the files above.
2. For each new candidate: hf_id, full revision sha if retrievable, creation date from the hub, stage (base or post-trained, verified from the model card or config, not the name), architecture, total and active parameters, tokenizer file present (tokenizer.json or SentencePiece model; URL) and family, weights licence (information only), plausibility of a Q4/NF4 build fitting 24 GB with at least 1.5 GiB spare (compute from file sizes, label ESTIMATE), any public likelihood or benchmark evidence, and a verdict ADD / WATCH / DISQUALIFY with the reason (disqualifying for no tokenizer file, no base weights, closed weights, or gated without access is acceptable).
3. Re-verify our five named candidates: exact hf_id, revision, stage; locate the tokenizer file URLs for LFM2.5-8B-A1B-Base and OLMo-Hybrid-7B (read the file listing only; do not download weights).
4. Question the assumptions: (a) teacher must be a base model, (b) must fit one 24 GB card resident, (c) the release window, (d) a shortlist of 3 plus 2. For each, say what it excludes and what that costs.

Definition of done: model_sweep_v1.md (query log, new-candidate table, assumptions section, one-paragraph recommendation) and model_sweep_v1.json (one record per candidate with source URLs). Every claim carries a URL; anything you could not verify is marked UNVERIFIED. No ranking by hype: separate public capability, likelihood evidence, speed, tokenizer, and transfer, which is unmeasured.
Never touch: repositories (read-only), any download of model weights, GPU or other hosts, private data, other agents.
