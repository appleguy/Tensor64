# Tensor64 interactive UI smoke capture — Ares v148, native macOS/arm64

This smoke capture verifies the interactive decoder's boot-to-output path with the frozen short-convolution + periodic-GQA seed-42 INT8 pack and the direct compact-INT8 RSP readout route. It uses a temporary `MODEL_UI_AUTORUN=1` build to exercise the same UI progress and result screens without host-controller input.

- Host/emulator: native macOS/arm64, Ares v148, 8,388,608 B RDRAM with Expansion Pak.
- Toolchain: libdragon `e356bf3`, GCC 16.2.0.
- Test ROM SHA-256: `f200fbb94568ec7633d546603b5fd167a74f14206287c7b255004565e3a19edc`.
- Model pack: 2,073,808 B, 52 tensors; provenance checkpoint `85944315fb2b750ae868a07af7fb3648f9461f4b0b65327f18933f05f27477eb`.
- Prompt: `In 1945 Japan` (3 words, 4 tokenizer tokens); greedy output limit: 100 tokens.
- Tokenizer verification: available in the ROM; tokenizer SHA-256 `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`.
- Readout setup: direct RSP INT8, 8,192 vocabulary rows × K128; 32,768 B dot-output buffer; no staged non-readout work.

The emulator showed the generating counter and updated decoded text during the run, then reached “Generation complete after 100 generated tokens.” The generated text was:

```text
␠=␠=␠=␠


 The first time of the season were the first time in the first season , and the first time the season was the first time in the first season . The first time , the team was the first time in the first time , and the first time the season was the first time in the first time . The team was the first time in the first season , and the first time the season was the first time in the first time . The team was the first time in
```

Here `␠` marks a literal space at the start and end of that token sequence.

Across the 99 decode-phase forward steps, median guest CP0 Count was 13,563,627 ticks (0.289 s at the instrument's 46.875 MHz Count rate); mean was 13,630,285 ticks, with a 13,059,472–14,382,972 tick range. These are Ares guest-time observations, not physical-console performance measurements or an Ares performance-approximation result.

At decode completion, the guest heap reported 3,139,160 B used and 4,976,832 B free. Model residency requested 2,289,776 B of live state; the ROM also reported 131,072 B FP32 KV state, 4,096 B FP32 convolution history, and 78,720 B planned auxiliary state. These counters exclude linked image sections and stack and should not be read as a whole-system peak.

Raw log: [`ares-v148-native-macos-arm64-model-decoder-ui-smoke-hybrid-seed42-3word-8m-2026-10-01.log`](ares-v148-native-macos-arm64-model-decoder-ui-smoke-hybrid-seed42-3word-8m-2026-10-01.log). The smoke-only autorun option is omitted from the normal menu ROM build. CUA keyboard injection did not reach Ares's emulated N64 controller in this session, so D-pad prompt selection and B-button cancellation still need a manual controller or host-input check.
