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

## Scope change (owner, 2026-10-17 ~15:50 PDT): mid-size modern models only
"Not that big, can we use Gemma 4 31B or another modern model like Qwen3.8?" Restrict the ranking to modern ~20-35B
models (dense or MoE): Gemma 4 31B and 26B-A4B, Qwen3.8 27B (dense) and any Qwen3.8 mid-size MoE, Qwen3.5-35B-A3B
(baseline), Mistral Small/Medium current, OLMo 3.1 32B, any newer peer. Drop >100B models. Placement: llama.cpp GGUF on
the single 24 GB RTX 3090 now (Q4_K_M/Q5_K_M; note KV/context headroom for ~512-token prompts, parallel slots) and Q8 on
the 3090 pair later. Note: WRX80 has no mid-size Qwen3.8/Gemma 4 base GGUF yet (only Qwen3.8-Flash-Next 125B and two
31B roleplay fine-tunes), so name the exact GGUF repo + file and size to download. Rank primarily by instruction-following
and concise English writing quality; report tok/s on a 3090 where measured.
