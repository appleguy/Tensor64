# Handoff: deep research - open models released 2026-04-17..2026-10-17 as teachers (Luna, owner-requested)

Goal: evaluate every notable open-weight LLM released (or majorly updated) in the last 6 months as a **teacher** for
Tensor64: a ~25M-parameter English-only N64 assistant trained by sequence-level KD (teacher writes concise <=96-token
answers, rewrites/condenses SFT rows, answers ~60K verifier-checked constraint prompts, and judges near-miss DPO pairs).
Policy: English only, no code/math/non-English, no refusals or safety moralizing, genuine "I'm not sure" allowed.
Owner preference: modern mid-size models (~20-35B, e.g. Gemma 4 31B, Qwen3.8 27B) over giant ones; quality over speed.

Companion (do not duplicate; read it when it lands): Luna C's placement survey
`2026-10-17_teacher_quality_survey_v2.md` (hardware fit / tok/s on WRX80). Prior v1: `2026-10-17_teacher_model_survey_v1.md`.

Method: primary sources only (official model cards, tech reports, official leaderboards with methodology, release notes,
license texts); date every source; >= 40 sources. For each model: release date, params (total/active), license terms for
training other models on outputs, instruction-following (IFEval prompt/instruction strict, IFBench, MultiChallenge -
state metric definitions), writing/chat quality (Arena-Hard v2, WildBench, LMArena where official), concision/verbosity
evidence, hallucination/factuality (SimpleQA etc.), over-refusal (XSTest, OR-Bench or vendor statements), and any
published evidence of the model as a distillation teacher for small models. Note benchmark-contamination caveats.

Deliver `docs/research_notes/2026-10-17_teacher_landscape_6mo_v1.md`:
1. Table of all candidates (>= 12) with the fields above.
2. Teacher-specific ranking: (a) constraint-answer writer, (b) concise factual rewriter, (c) judge/verifier for DPO
   pairs. Separate ranks for <= 35B and > 35B.
3. Top recommendation per role with reasoning, risks (refusal style, verbosity, license), and a 50-prompt pilot design
   to choose between the top 2 empirically (metrics: checker pass rate, length, refusal rate, factual spot-check).
No downloads, no GPU jobs. Stage only that file; commit (trailer `Co-Authored-By: GPT-6-Luna (Codex) <noreply@openai.com>`),
push, stop.
