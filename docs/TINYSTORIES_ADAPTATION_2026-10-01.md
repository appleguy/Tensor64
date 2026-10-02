# TinyStories adaptation of the Tensor64 hybrid

**Date:** 2026-10-01  
**Status:** 100.48M-token adaptation complete; current model and N64 runtime shape unchanged.

## Why this run

Extending raw WikiText from 50M to 100M tokens lowered validation loss, but its generated text remained incoherent and retained WikiText markup. This experiment holds the N64-compatible hybrid, tokenizer, and runtime contract fixed while changing the training data to the simple-story domain. It begins from the saved 100M-token WikiText checkpoint, so it measures continued adaptation rather than a from-scratch TinyStories model.

## Data and setup

- Dataset: `roneneldan/TinyStories`, pinned to revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`; the dataset card identifies the license as CDLA-Sharing 1.0. Data remains local.
- Tokenizer: the existing 8,192-entry WikiText ByteLevel BPE, SHA-256 `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`. It was copied to NVM and kept unchanged so the exported weights remain compatible with the N64 ROM.
- Train split: 2,119,719 stories, 570,952,709 tokens. Validation: 21,990 stories, 5,733,573 tokens. Each record receives one LF terminator; no new EOS token was introduced. The flattened stream allows windows to cross story boundaries.
- No test split was evaluated. The reported validation losses are comparable within this fixed tokenizer and evaluation procedure.
- Data, tokenizer, checkpoints, schedules, samples, and model packs are under `eval_outputs/` on NVM. The previous WikiText source and token arrays were copied from the Mac cache to `eval_outputs/datasets/wikitext103/` before this run.
- Native macOS Apple MLX GPU training, FP32 parameters, batch 16, context 128. Each continuation started a fresh AdamW optimizer state; only model weights were carried between stages.

## Results

| Checkpoint | New TinyStories tokens in stage | Cumulative adaptation tokens | Peak learning rate | TinyStories validation NLL (start → end) | Sample unique tokens / repeated bigrams / repeated trigrams |
| --- | ---: | ---: | ---: | ---: | ---: |
| WikiText seed-42 starting point | — | 0 | — | 6.296935 | 0.5828 / 0.1543 / 0.0618 |
| Stage 1 | 20,480,000 | 20,480,000 | 1e-4 | 6.296935 → 2.190822 | 0.6106 / 0.1246 / 0.0493 |
| Stage 2 | 39,999,488 | 60,479,488 | 5e-5 | 2.190822 → 2.074420 | 0.6228 / 0.1049 / 0.0351 |
| Stage 3 | 39,999,488 | 100,478,976 | 2e-5 | 2.074420 → 2.045959 | 0.6389 / 0.0988 / 0.0420 |

The sample figures are means across 18 outputs: the same 9 frozen prompts, 100 generated tokens each, with top-k 40, temperature 0.8, and two matched sampling seeds. The metrics count tokenizer tokens; they do not measure sentence quality. Stage 3's last 20.48M tokens improved validation NLL by only 0.00696, and its repeated-trigram rate rose from stage 2's 0.0351 to 0.0420. Gains are tapering, so further training on this setup is paused.

Human inspection shows a real shift from WikiText fragments to simple-story-like paragraphs, with better local fluency. It still changes topic after the prompt, mixes characters and events, repeats phrases, and makes grammar errors. This is not yet reliably coherent text or general-purpose dialogue. The prompt set was mostly general WikiText-style prose, so the results also reveal weak prompt fidelity after the domain shift.

## Quantization and N64 run

On the TinyStories validation split:

- FP32 NLL: 2.045959.
- Symmetric per-row INT8 NLL: 2.046469, a +0.000510 nats/token difference.
- INT4 NLL: 2.245398, a +0.199439 nats/token difference. Estimated model payload is about 1.07MB, versus the N64 INT8 pack at 2,073,808 bytes.

The INT8 pack was loaded by the existing native C/libdragon runtime in Ares v148 with 8MiB RDRAM and Expansion Pak. It completed the interactive ROM's 100-token sampled decode using CPU INT8 for non-readout layers and direct INT8 RSP vocabulary readout. The ROM still reserves 2,289,776 bytes of requested live model/state memory; the pack has 52 tensors. This confirms integration with the current emulator path, not physical-console throughput.

Captured N64-side sample for `In 1945 Japan`:

> In 1945 Japan was the best butter.
>
> The little girl was so happy and she thanked the little girl for being so kind. She thanked her mom for forgiving her to make sure she would always be able to help. Once upon a time there was a little girl named Daisy. She was very lonely and loved to play. One day, Daisy wanted to explore the park. She asked her friend, the old man,

This output has story-like syntax but the opening is irrelevant, and the story still contains contradictions. Ares timing is a guest-counter measurement only; it does not validate the requested 10-seconds-per-token target on real hardware.

## Artifacts

- Training data manifest: `eval_outputs/datasets/tinystories-8k/tinystories-manifest-8192.json`.
- Final checkpoint: `eval_outputs/miniature/tinystories-finetune-stage3-lr2e-5/shortconv_periodic_gqa/seed-0044/tokens-39999488/model.safetensors`; SHA-256 `3a44a7707b522723dcea38cad46f203bed876af2c589786013f5d6640f5c5209`.
- Matched sample set: `eval_outputs/miniature/tinystories-finetune-stage3-lr2e-5/tinystories100m-matched-samples.jsonl`.
- INT8 validation report: `eval_outputs/miniature/tinystories-finetune-stage3-lr2e-5/tinystories100m-validation-quantization.json`.
- N64 model pack: `eval_outputs/miniature/tinystories-finetune-stage3-lr2e-5/tensor64-model-hybrid-seed0044-int8-39999488-v2-2026-10-01.bin`; SHA-256 `50ac8af3b684dd8f58068c77a75aab8825e1e291e095a459de38dbc19302b173`.
- User-testable ROM: `/Volumes/NVM/AI Coding Projects/Tensor64/benchmarks/n64/tensor64_prompt_demo.z64`.
- Ares capture: [`sampled N64 UI smoke report`](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-tinystories-seed0044-3word-8m-2026-10-01.md), [raw log](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-tinystories-seed0044-3word-8m-2026-10-01.log), and [preserved ROM](../benchmarks/n64/results/tensor64-prompt-demo-tinystories-hybrid-seed0044-100m-8m-2026-10-01.z64).

## Sol Medium review and next experiment

GPT-6.1 Sol Medium reviewed the distilled training and sampling evidence. Its recommendation is to pause further plain TinyStories training and first separate prompt mismatch from weak narrative coherence. The existing nine prompts are mostly general/WikiText-like, so their drift does not establish how the checkpoint continues suitable story openings. The N64 sample is a useful warning, not a sufficient coherence evaluation.

Freeze this checkpoint and compare greedy decoding, top-k 40 at temperature 0.6, and the existing top-k 40 at temperature 0.8 on 50 previously uninspected TinyStories validation openings plus the existing nine general prompts. Generate 100 tokens per prompt; use two fixed seeds for stochastic settings. Use FP32 for this diagnostic, then keep the existing INT8 result as deployment evidence. Blindly rate prompt adherence, character consistency, contradictions, repetition, and whether each continuation forms a coherent episode.

If suitable story openings and decoding improve coherence, narrow the first useful behavior to story continuation and investigate story boundaries/objective design. If drift and contradictions persist across settings, run a small matched-compute teacher-distillation pilot. Inspect the chosen teacher on these same prompts first; fluent outputs alone do not prove suitability, and the observed INT4 SmolLM2 samples were notably repetitive. INT8's +0.000510 NLL penalty is too small to explain the observed quality issues. Sol Medium judged Astra unnecessary for this empirical next step; revisit senior review only if the controlled results create a consequential architecture or model-scale conflict.
