# Handoff: teacher-model survey for sequence-KD (Luna, 2026-10-17)

Goal: pick teacher LLM(s) to write concise (<=96 student tokens), source-grounded English answers and
rewrite/condense existing SFT rows for Tensor64 (tiny English-only assistant; no code/math; no refusals or
safety moralizing; genuine "I'm not sure" allowed). See `docs/research_notes/ULTRA_DECISION_LEDGER.md`
(distillation verdict) and `2026-10-17_gap_A_deep_research_chatgpt_v1.md`.

Hardware (WRX80, today): 2x RTX 4090 24 GB (Ada, FP8 ok) + 2x RTX 3090 24 GB with NVLink (Ampere, no FP8).
One large model per machine at a time; prefer one GPU or the NVLink 3090 pair (TP=2).

Use fresh primary sources (Hugging Face model cards, vLLM/SGLang release notes and issues, official blogs;
dated). For each candidate released or updated through 2026-10: params/active params, quantized VRAM fit
(AWQ/GPTQ/FP8/MXFP4) on 1x24 GB and 2x24 GB, vLLM support on Ampere vs Ada, expected batched output tok/s,
English writing + instruction-following benchmark evidence (IFEval, Arena-Hard, etc.), refusal/safety
over-caution tendency, license terms that affect using outputs to train another model.
Cover at least: Qwen3/3.5+ (dense + MoE, e.g. 30B-A3B class), Gemma 3/4, Mistral Small/Medium,
Llama 3.3/4, gpt-oss, Phi, OLMo, and any newer strong open models you find. Note rejected ones and why.

Deliver `docs/research_notes/2026-10-17_teacher_model_survey_v1.md`: a ranked top 3 (throughput teacher,
quality teacher/judge, alternate), each with exact HF repo id, quant, GPU placement, launch command sketch,
and a 100M-output-token wall-clock estimate; plus a sources list with dates. Stage only that file, commit
(end message with `Co-Authored-By: GPT-6-Luna (Codex) <noreply@openai.com>`), pull --rebase, push, stop.
No GPU jobs, no downloads of model weights.
