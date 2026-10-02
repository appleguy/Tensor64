# TinyStories checkpoint N64 UI smoke

**Date:** 2026-10-01  
**Emulator:** Ares v1.4.8, native macOS/ARM64  
**ROM:** `tensor64-prompt-demo-tinystories-hybrid-seed0044-100m-8m-2026-10-01.z64`  
**Result:** completed one sampled 100-token decode from the final TinyStories-adapted checkpoint.

## Configuration

- 8 MiB RDRAM with Expansion Pak enabled.
- Native libdragon `e356bf3`, GCC 16.2.0; guest CP0 counter rate reported as 46.875 MHz.
- Model: `shortconv_periodic_gqa`, TinyStories-adapted seed 44, 2,002,048 parameters, exported as a 52-tensor hybrid INT8 pack.
- Prompt fixture: `In 1945 Japan` (4 tokenizer IDs), 100 generated tokens, top-k 40, temperature 0.8, sampler seed 10600.
- Compute route: CPU INT8 for non-readout layers and direct INT8 RSP vocabulary readout.
- Checkpoint SHA-256: `3a44a7707b522723dcea38cad46f203bed876af2c589786013f5d6640f5c5209`.
- Pack SHA-256: `50ac8af3b684dd8f58068c77a75aab8825e1e291e095a459de38dbc19302b173`.
- Tokenizer SHA-256: `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`.
- ROM SHA-256: `c7cd5b4529e3dd1c799bc5a5dce62577e7c83864e3dc4e3094e04efa51fac761`.

The ROM validated all 52 tensor records, shapes, bounds, alignment, finite FP32 values, positive finite scales, and INT8 code ranges. The loader reports 2,289,776 bytes of requested live model/state memory. After decoding, Ares reported 4,975,168 bytes free in the emulated system heap.

## Decode result

The emulator log ended with `MODEL_DECODE_DONE` after 100 generated tokens. Mean per-token forward time was 13,526,142 guest ticks; token selection averaged 263,392 ticks. Combined, that is about 0.294 guest-counter seconds per token at the configured 46.875 MHz rate.

Decoded with the exact tokenizer, the sample was:

> In 1945 Japan was the best butter.
>
> The little girl was so happy and she thanked the little girl for being so kind. She thanked her mom for forgiving her to make sure she would always be able to help. Once upon a time there was a little girl named Daisy. She was very lonely and loved to play. One day, Daisy wanted to explore the park. She asked her friend, the old man,

This is story-like at the sentence level but derails from the prompt and mixes characters and events. It is an integration/sample check, not a coherence pass.

## Limits and files

Ares guest counters are not physical Nintendo 64 measurements and do not establish the 10-seconds-per-token target. This run also does not validate controller input or pixel output; the log confirms successful decode. The ROM was built with autorun and remains usable for opening the generated result screen in Ares.

- Raw emulator log: `ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-tinystories-seed0044-3word-8m-2026-10-01.log`
- Current ROM path: `../../tensor64_prompt_demo.z64`
- Preserved ROM copy: `tensor64-prompt-demo-tinystories-hybrid-seed0044-100m-8m-2026-10-01.z64`
