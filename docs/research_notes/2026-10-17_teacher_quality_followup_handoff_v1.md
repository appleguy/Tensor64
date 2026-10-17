# Handoff: highest-quality teacher, even if slower (Luna C follow-up, 2026-10-17, owner-directed)

Owner: "Pick a higher quality teacher, use primary research about latest models, even if slower." Extends
`2026-10-17_teacher_model_survey_v1.md` (which optimized throughput on 24 GB GPUs).

Hardware for the teacher (WRX80, one large model at a time): RTX 3090 24 GB now (cuda:2), a second NVLink 3090 later;
256 GB DDR4 (8-channel Threadripper PRO 5955WX, 16 cores); llama.cpp/llama-swap natively on Windows (no WSL), plus the
existing native Colibri engine that already serves GLM-5.3 Flash/Full and DeepSeek V4.1 Flash on WRX80 (see z-agent
`docs/LOCAL_MODEL_RUNTIMES.md`). CPU+GPU hybrid / MoE expert offload is acceptable. The two 4090s are reserved for training.

Workload: ~60K verifier-checked constraint answers (~5M output tokens) and a few hundred thousand concise (<=96 student
tokens) factual/dialogue rewrites (~20-40M output tokens); English only; no refusals/moralizing.

Use primary sources only (official model cards, technical reports, official benchmark tables, release notes; date each).
Cover the newest open-weight frontier and near-frontier models through 2026-10 (e.g. GLM-5.x, DeepSeek V4.x, Qwen3.8
family incl. large MoE, Kimi, MiniMax, Mistral Large/Medium, Gemma 4, Llama 4.x, gpt-oss-120b, OLMo, any newer), plus
the 35B-A3B pick from v1 as the baseline. For each: total/active params, best quant that fits 24/48 GB VRAM + 256 GB RAM,
expected tok/s on this box (cite measured hybrid numbers where they exist; label estimates), instruction-following
evidence (IFEval / IFBench / Arena-Hard / MultiChallenge, metric definitions), writing quality, over-refusal evidence,
license terms for training on outputs.

Deliver `docs/research_notes/2026-10-17_teacher_quality_survey_v2.md`: ranked top 3 by quality with exact repo ids,
placement (VRAM/RAM split), engine (llama.cpp or Colibri), tok/s estimate and wall-clock for the 5M-token constraint set,
and a recommendation of quality teacher for constraints + judge vs bulk rewriter. No downloads, no GPU jobs. Stage only
that file; commit (trailer `Co-Authored-By: GPT-6-Luna (Codex) <noreply@openai.com>`), push, stop.
