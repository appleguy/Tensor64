# 50M hybrid sampled N64 prompt smoke

**Date:** 2026-10-01  
**Emulator:** Ares v148, native macOS arm64; 8 MiB RDRAM / Expansion Pak  
**Prompt:** `In 1945 Japan`; 100 generated tokens  
**Decode:** top-k categorical sampling, top-k 40, temperature 0.8, sampler seed 10600  
**Mode:** CPU INT8 non-readout layers + direct INT8 RSP vocabulary readout

## Result

The autorun ROM loaded and validated the complete model pack and tokenizer, then completed all 100 tokens. The output ID hash was `0962366d`; independently recomputing the logged FNV-1a over the captured token IDs produced the same value. The IDs decode with the pinned tokenizer to:

> In 1945 Japan 's Isthmi Jamaica , which was based on the Chinese 's mainland of the U.S. Navy . The war has a number of UNRA @-@ based and political and cultural and global warming network . The Soviet Union was officially formed into the war , but the United States has already signed a full @-@ scale contract for a new party . …

The sample has article-like pieces but is incoherent. Sampling makes output vary and reduces the former greedy repetition loop; it does not make the model's prose useful.

## Timing and memory

| Measurement | Result |
|---|---:|
| Forward mean per output token | 13,532,891 guest ticks |
| Token-selection mean | 263,613 guest ticks |
| Selection overhead vs. forward | 1.95% |
| Forward + selection at 46.875 MHz | 0.294 guest seconds/token |
| Model pack | 2,073,808 bytes; 52 tensors |
| Requested live model/state bytes | 2,289,776 bytes |
| System heap free after decode | 4,975,256 bytes |

This counter-derived speed is about 34× faster than the project's approximate 10-second/token target, but it is not physical-console throughput or a validated performance-approximate emulator result. It excludes full end-to-end UI cost and needs hardware calibration before making timing claims. The run also verifies 8 MiB only; it does not establish 4 MiB fit.

## Provenance and diagnostic note

- Source checkpoint SHA-256: `86f49f94701470cc8fa11d01808b99158c7ef661694b679859ff27d3e5b0f111`.
- Model pack: `tensor64-model-hybrid-seed0042-int8-49999872-v2-2026-10-01.bin`, SHA-256 `6ee0dab853c27da0c63a9208e1d71278c9dc2d0606de050be61d3de68490136b`.
- Tokenizer SHA-256: `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`.
- Smoke ROM SHA-256: `abafa7e611f87cfa84f8c82c192a5b2b0eddf43ea13f3071bee2ab11087ac16f`.
- Raw log SHA-256: `d22e8a7c0155c0f78ee33cec1367766ce990e6adcf226159265eadd1a185a5c3`.

The [raw capture log](ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-hybrid-seed42-50m-3word-8m-2026-10-01.log) predates a small diagnostic-only source fix: its per-step `top0_id` field mistakenly records the sampled ID for decode steps. The generated IDs, final hash, timing, and model output are unaffected. The source now logs the actual greedy top ID and records the sampler settings in each decode-start line. The current controller-menu ROM was rebuilt with that correction; its hash is `726651cbaa10a09436a4302cd1e94141175872416ce7fbd4afcb1046c19de7bb`.

A retry against the corrected diagnostic build was stopped after the first prefill record because the Ares run was not progressing through the prompt promptly. Its incomplete log is preserved as [`partial`](ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-hybrid-seed42-50m-3word-8m-2026-10-01-partial.log) and is not used for the completion or timing claims above.

The capture did not test controller input. Ares was closed after the smoke run; use the normal controller-menu ROM at `/Volumes/NVM/AI Coding Projects/Tensor64/benchmarks/n64/tensor64_prompt_demo.z64` for interactive testing.
