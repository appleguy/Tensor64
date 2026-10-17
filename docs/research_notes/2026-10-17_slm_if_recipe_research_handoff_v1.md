# Handoff: how small open models learn instruction following (2026-10-17)

## Why
On the same 120 IFEval prompts (`2026-10-15_published_slm_ifeval_three_model_addendum_v1.md`), published small models score far above ours on strict prompt-level accuracy:
- Falcon-H1-Tiny-90M: 55%
- LFM2.5-230M: 54%
- Granite-4.0-H-350M: 46%
- Ours: 3–7% (`2026-10-16_lane_m_models_quality.md`)

The goal is a concrete, buildable recipe for our next SFT/post-training stage.

## Task: research from primary sources only
Use model cards, technical reports, arXiv papers, official repos and dataset cards. Cover:
- Falcon-H1(-Tiny), LFM2/2.5, Granite 4.0, SmolLM2/SmolLM3, Qwen3-0.6B, Gemma 3 270M, OLMo 2 / Tülu 3, MiniCPM.

For each model, extract:
1. Post-training stages: SFT, DPO/APO/ORPO/KTO, RLVR/GRPO, merging, distillation. Give the order and the data sizes in tokens and examples.
2. Instruction-following and constraint data: names, sizes, licences and links. Examples include Tülu 3 IF-persona / RLVR-IFeval, SmolTalk's "smol-constraints", AutoIF, Conifer, IFEval-like synthetic data, and verifiable-constraint generators.
3. Brevity and EOS handling, plus any response-length control.
4. Anything that transfers to a tiny English-only model, ≤100M parameters, with no code or math, on a 1×4090 budget (a job is ≤6 h).

Then deliver the ranked recipe:
- **Datasets:** the top 3–5 datasets to adopt. Each must pass our policy (English only; no code, math, persona or role-play; no refusal/safety boilerplate; genuine "I'm not sure" is kept). For each, give an estimated keep-rate after that screen, and whether it contaminates IFEval (prompt overlap with the 541 IFEval prompts is a hard fail).
- **Stages:** one proposed training sequence, e.g. SFT-mix → DPO on verifiable constraints, with token budgets and an explicit IFEval contamination guard.
- **Generator:** whether we should generate our own verifiable-constraint data with a local teacher (Qwen/GLM), and roughly how.

## Output
- Write `docs/research_notes/2026-10-17_slm_if_recipe_research_v1.md`: decision first, then a table per model, with every claim carrying a source link.
- Also record the dated findings, including rejected options, in z-agent `docs/research/` per the upstream-first rule (one short note).
- Do not download datasets, train, or touch WRX80 or the N64.
- Commit only your files on main behind `scripts/check_upstream_main_only.sh`. No model names in commit messages.
- Marker in the cursor State list: `- FLASH_IF_RECIPE_DONE <UTC> <commit> — <one line>`.
- Accuracy rule: if a number isn't stated in a primary source, write "not stated". Don't infer or estimate it as fact.
