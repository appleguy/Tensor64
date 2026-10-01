# Tensor64 hybrid decoder capture — rsp_i16_staged_plus_direct_i8_readout_greedy, Ares v148, 4 MiB

**Date:** 2026-10-01

**Scope:** complete 100-token greedy decode from the frozen hybrid seed-42 INT8 v2 pack, using decoder linear backend `rsp_i16_staged_plus_direct_i8_readout_greedy`. Timed regions cover `decoder_step` forward passes; they exclude greedy selection, logging, heap sampling, and loop overhead. This is one Ares ROM capture; the median is across incremental token steps, not repeated independent runs. Component-level profiling is disabled in this capture. This is native macOS/arm64 Ares guest-counter evidence; no physical N64 or SummerCart64 performance is inferred.

## Result

- Prompt: `In 1945 Japan` (3 words, 4 tokenizer tokens).
- Host and N64 rsp_i16_staged_plus_direct_i8_readout_greedy paths generated 100 tokens with **100 identical leading tokens**.
- First generated token: `301`; last: `284`. Generated-ID FNV-1a checksum: `ec3df2ed`.
- Compared 200 top-two logit values with matching token IDs across 100 generated positions. Maximum absolute difference after rounding Ares values to 1e-6 is 7.4429932e-06; maximum top-two margin difference is 3.1500244e-06. Host top-two margins range from 0.0037150383 to 10.033556.
- This capture does not include selected-step full-logit vectors.
- Prompt-prefill forward steps: 4 calls to `decoder_step`, totaling 61,160,178 guest ticks (1.305 Ares seconds). The first generated token uses logits from the final prefill step. This implementation computes the full vocabulary logits at every prefill position.
- Incremental forward steps for outputs 1–99: min 15,314,946, median 15,782,747.0, mean 15,848,432.4, max 16,564,752 guest ticks per `decoder_step`. At 46,875,000 guest ticks/s, the mean is 0.338 Ares seconds per forward step. Greedy selection, heap sampling, output/log overhead, and main-loop work are outside the timed region; these counters do not represent full application output throughput or physical timing.
- RDRAM map: 4,194,304 bytes. Before decoder execution the residency profile used 3,044,752 B system heap and left 711,816 B free. Decoder heap snapshots: `uordblks` 3,045,592 B before, 3,045,592 B after, 3,045,592 B maximum sampled at 103 token-step boundaries; system heap free after decode 710,976 B. These snapshots do not include linked image sections or stack and are not a whole-process peak. This capture contains no selected full-logit records.
- Emulator warnings in the complete log: 0.

## Generated example

```text
In 1945 Japan = = =


 The first time of the season were the first time in the first season , and the first time the season was the first time in the first season . The first time , the team was the first time in the first time , and the first time the season was the first time in the first time . The team was the first time in the first season , and the first time the season was the first time in the first time . The team was the first time in
```

The model continues to produce repetitive, weak WikiText-style text. This run establishes a working numerical/runtime path, not useful assistant behavior or an architecture-quality result.



## Comparison and implementation boundary

The host reference reads the exact packed checkpoint and uses per-row INT8 weights, dynamic symmetric INT8 activation quantization at each packed linear operator, FP32 row-scale epilogues, FP32 RMSNorm/nonlinear/recurrent state, incremental RoPE/GQA KV, and gated depthwise convolution. The N64 path uses decoder linear backend `rsp_i16_staged_plus_direct_i8_readout_greedy`. No broader backend-performance conclusion is implied. The ROM embeds a fixed pretokenized prompt ID sequence; it does not yet tokenize arbitrary user text or implement a prompt-entry UI. This capture compares the selected top-two values at each generated step, not full-vocabulary logits. Separate full-logit reports cover selected decode states.

This fixed pretokenized prompt is one input fixture. A separate scalar-CPU capture covers A→B→A reset/replay and context-boundary checks; the staged RSP route has not yet been exercised through those cases. Arbitrary tokenizer/UI support, a dense-GQA control decoder, and physical N64 calibration remain open before runtime or architecture conclusions.

## Artifact identity

- Model pack SHA-256: `c0bbc02e60985b978beaf982ba1661d58706d0ca89290a3b6dedf27c2258015e`
- Host reference SHA-256: `817f42bdaba4a0a352b5bc3d8355a096a44a8c6fd655fa9ad67872189073d790`
- Ares log SHA-256: `d15c727c595710d1e41a6c03891e863451e23971ba3a430c0c3c60074d7d2116`
- ROM SHA-256: `b2886e25b81ac3c5fbe410fc25e71cbcddcb99119266e8bc49d907d7709ae1df`
- N64 RDRAM map: 4,194,304 bytes; Ares v148; decoder enabled through the `MODEL_WEIGHTS_FILE` DragonFS asset.

## Reproduction

From the repository root:

```sh
/Applications/Ares.app/Contents/MacOS/ares \
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=false \
  benchmarks/n64/results/tensor64-bench-model-decoder-staged-nonreadout-direct-readout-hybrid-seed42-3word-2026-10-01.z64 \
  > /tmp/tensor64-model-decoder-reproduction-3word-4m.log 2>&1
.venv/bin/python benchmarks/n64/summarize_model_decoder.py \
  --log /tmp/tensor64-model-decoder-reproduction-3word-4m.log \
  --reference benchmarks/n64/results/tensor64-model-decoder-host-reference-hybrid-seed42-3word-greedy-100-2026-10-01.json \
  --rom benchmarks/n64/results/tensor64-bench-model-decoder-staged-nonreadout-direct-readout-hybrid-seed42-3word-2026-10-01.z64 \
  --report benchmarks/n64/build/model-decoder-reproduction-3word-4m.md
```
