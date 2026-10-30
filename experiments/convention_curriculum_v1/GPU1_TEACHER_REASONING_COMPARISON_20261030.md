# Tensor64 GPU1 teacher comparison, 2026-10-30

Status: MEASURED Windows-native GPU1 (second RTX 4090); all three v5 modes and three v6 source-grounded runs complete. This is TRAIN-source evaluation, not independently held-out. No Base model, cloud inference, or student training used. GPU0 training and GPU2 GLM untouched.

## Post-trained checkpoints, hashes, fit

Qwen3.8-27B Q4_K_XL: local E:/z-models/Qwen3.8-27B-UD-Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf (17,559,178,144 bytes, SHA256 3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e). Loaded 17,122 MiB GPU1. Quant publisher not independently pinned beyond local file hash.

AtomicChat Nemotron 3.5 Lightning 30B-A3B AD-IQ4_NL_L: Hugging Face AtomicChat/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF revision 14571e1092ca67401685a3a4f7de455845a384f3 (22,403,643,264 bytes, SHA256 fc3d00f18a78dd556f63536104b277bfbafeb0bf34d19a9e5ecb684e6334304c). Loaded 21,082 MiB GPU1 in both modes, full GPU offload, 8K context, fit OFF. ~3,482 MiB device headroom at model load. Source quant card gives Q8-relative mean KLD .01345 vs its AD-IQ4_NL .01728, NOT our same-panel KLD versus Unsloth UD-IQ4_NL.

Native runtime E:/z-tools/llama-b11716-win-cuda12/bin/llama-server.exe, CUDA_VISIBLE_DEVICES=1, device CUDA0 (relative to visible devices), --split-mode none, 99 layers, --fit off. Server-side low-mode reasoning budget set with LLAMA_ARG_THINK_BUDGET=256, LLAMA_ARG_REASONING_EFFORT=low, LLAMA_ARG_REASONING=on, plus enable_thinking=true request. Raw responses contain nonempty reasoning_content. Low mode is not equivalent to a guaranteed improvement.

## V5 results: 8 compact source-bound authoring packets, 16 source-absent questions

Columns are Qwen direct / Atomic Nemotron direct / same Nemotron low-reasoning.

- Persona checks: 4/4 / 4/4 / 4/4.
- Education checks (no source passage): 10/12 / 9/12 / 12/12. Regex-proxy, nonheldout, limited factuality.
- Complete well-counted JSON packets: 8/8 / 4/8 / 3/8.
- Drafts passing canonical forge.normalize_drafts without edits: 16/16 / 2/16 / 4/16.
- Total eight-packet authoring wall (model preloaded): 101.39 / 19.67 / 43.49 seconds.
- Authoring completion tokens (includes reasoning): 4,353 / 3,274 / 7,472.
- Total sixteen-probe wall: 15.44 / 5.05 / 30.0 seconds.
- Measured authoring decode: Qwen 44.7 tok/s, Nemotron direct 183.0 tok/s (unequal quant, model architecture and output contents).

Qwen was more reliable at producing schema-conformant source-grounded material, although its unsupplied N64 fact answers were confidently wrong on Expansion Pak and rumble internals. Low reasoning Nemotron fixed these source-absent fact checks but worsened JSON production. The new AD-L direct quant did not outperform the prior smaller Unsloth Nemotron UD-IQ4_NL on these tiny behavioral checks (both 9/12 educational and 2/16 forge-validated drafts). Better quant fidelity is not automatically improved instruction compliance.

## V6 source-provided ten-item stress panel, designed after seeing V5

Tests included arithmetic distractors, source-limited inference, cross-topic corrections, moon phases and seasons, tides, and turn-specific display correction. Same 10 source paragraphs/questions across three modes; source-family overlapping, NONBLIND, not a generalization benchmark.

- Original regex proxies: Qwen 10/10; Nemotron direct 8/10; Nemotron low 6/10.
- Assistant semantic review of actual 30 answers: ALL THREE 9/10, not independent blinded adjudication.
- Ten-answer inference wall (model preloaded): 13.75 / 3.72 / 18.58 seconds.
- All three: 10/10 nonempty final stop completions.

The regex assessor had BOTH false positives and negatives. All three models failed the arithmetic problem: with four ports total, one controller plugged in and two unused controllers lying on a table, THREE ports are empty. Qwen and direct Nemotron said two, low-thinking Nemotron said one. Qwen's answer contained the word three elsewhere so the old regex marked it correct. Some valid negative answers or answers that omitted optional words were marked wrong by restrictive regex. Exact original proxies were preserved. SHA256-bound, assistant-reviewed (NOT independent) per-item dispositions are private at:
  /Volumes/NVM/Tensor64-Private/working/convention_instruction_bakeoff_20261030_gpu1_v1/20261030-v6-source-reasoning-stress/MANUAL_SEMANTIC_REVIEW.json
Receipt SHA256 edc6f46f0314310f61c105b6157995932272a3e76902c42ff4bfca54351659eb.

## Recommendation

For educational authoring under a strict schema, prioritize Qwen direct (16/16 structural draft yield). It is ~4-5x slower than Nemotron direct, but offline curation does not have an interactive latency requirement. For fast, grounded short answers, Nemotron direct is compelling; keep low reasoning as an optional secondary reasoning/factual calibration mode, since it was useful on source-absent fact questions but did not help this source-grounded stress panel. The larger calibrated AD-L quant is 24-GB compatible, but no task-level improvement was verified versus the older smaller quant.

Ultra's own 8-30 visible scratchpad tokens and latent recurrent depth are SEPARATE student experiments; teacher gains do not prove student gains. See ULTRA_SHORT_REASONING_PILOT.md. At 1-2 tokens/s 30 additional tokens cost 15-30 seconds, plus setup. Require paired seed-controlled student trials on family-disjoint validation and actual N64 latency before adoption.

## Reproduce and audit

Source code:
  experiments/convention_curriculum_v1/run_gpu1_reasoning_comparison_v5.py
  experiments/convention_curriculum_v1/run_gpu1_source_reasoning_stress_v6.py
  experiments/convention_curriculum_v1/ULTRA_SHORT_REASONING_PILOT.md

Raw Windows results under F:/Tensor64-TeacherEval/results/:
  20261030-v5-qwen-off
  20261030-v5-nemotron-off
  20261030-v5-nemotron-low
  20261030-v6-source-reasoning-stress

Verified Mac private copies of all four under:
  /Volumes/NVM/Tensor64-Private/working/convention_instruction_bakeoff_20261030_gpu1_v1/

All 16 Qwen authored samples are STRUCTURAL-VALID, not human fact-reviewed or decontaminated. No training export promoted, no original cases hidden, no paid inference. Preserve the existing Paperclip source owner/slices.
