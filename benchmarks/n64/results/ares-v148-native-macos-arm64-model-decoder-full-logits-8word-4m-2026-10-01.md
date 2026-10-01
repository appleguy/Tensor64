# Tensor64 hybrid decoder capture — Ares v148, 4 MiB

**Date:** 2026-10-01

**Scope:** complete 100-token greedy decode from the frozen hybrid seed-42 INT8 v2 pack. Timed regions cover `decoder_step` forward passes; they exclude greedy selection, logging, heap sampling, and loop overhead. This is native macOS/arm64 Ares guest-counter evidence; no physical N64 or SummerCart64 performance is inferred.

## Result

- Prompt: `During the early years of the twentieth century,` (8 words, 13 tokenizer tokens).
- Host and N64 scalar C paths generated 100 tokens with **100 identical leading tokens**.
- First generated token: `393`; last: `261`. Generated-ID FNV-1a checksum: `41111a47`.
- Compared top-two logits with matching IDs at 200 positions. Maximum absolute difference after rounding Ares values to 1e-6 is 4.7486572e-06; maximum top-two margin difference is 3.9580688e-06 across 100 positions. Host top-two margins range from 0.0028662682 to 11.708993.
- Compared 24,576 values across 3 complete 8,192-logit vectors at output ordinals [0, 49, 99]. Maximum absolute logit difference is 9.845459e-07; mean absolute difference is 5.4029153e-08. The full-vector top-two IDs match the host at every selected step.
- Prompt-prefill forward steps: 13 calls to `decoder_step`, totaling 238,268,620 guest ticks (5.083 Ares seconds). The first generated token uses logits from the final prefill step. This implementation computes the full vocabulary logits at every prefill position.
- Incremental forward steps for outputs 1–99: min 18,396,709, median 18,851,387.0, mean 18,942,981.6, max 19,680,895 guest ticks per `decoder_step`. At 46,875,000 guest ticks/s, the mean is 0.404 Ares seconds per forward step. Greedy selection, heap sampling, output/log overhead, and main-loop work are outside the timed region; these counters do not represent full application output throughput or physical timing.
- RDRAM map: 4,194,304 bytes. Before decoder execution the residency profile used 3,011,976 B system heap and left 746,512 B free. Decoder heap snapshots: `uordblks` 3,011,976 B before, 3,012,240 B after, 3,012,176 B maximum sampled at 112 token-step boundaries; system heap free after decode 746,248 B. These snapshots do not include linked image sections or stack and are not a whole-process peak. Full-vector capture emits diagnostic log records between steps, so its final heap counters include any logging-path allocations.
- Emulator warnings in the complete log: 0.

## Generated example

```text
During the early years of the twentieth century,000 .


 = = = = = = =


 The first of the first two years of the year , the first of the first time , the first time the first time the first time , the first time the first time the first time , the first time the first time the first time , the first time the first time the first time , the first time the first time the first time , the first time the first time the first time , the first time the
```

The model continues to produce repetitive, weak WikiText-style text. This run establishes a working numerical/runtime path, not useful assistant behavior or an architecture-quality result.

## Comparison and implementation boundary

The host reference reads the exact packed checkpoint and uses per-row INT8 weights, dynamic symmetric INT8 activation quantization at each packed linear operator, FP32 row-scale epilogues, FP32 RMSNorm/nonlinear/recurrent state, incremental RoPE/GQA KV, and gated depthwise convolution. The N64 path currently performs scalar CPU INT8 dots; it does not yet use the RSP for full decoder projections. The ROM embeds a fixed pretokenized prompt ID sequence; it does not yet tokenize arbitrary user text or implement a prompt-entry UI. The selected full-logit vectors compare all vocabulary outputs at a small set of decode positions; they do not establish model quality or replace lifecycle and physical-hardware checks.

This fixed pretokenized prompt is one input fixture. Arbitrary tokenizer/UI support, reset/replay, context overflow, a dense-GQA control decoder, and measured RSP projection remain open before runtime or architecture conclusions. Physical hardware remains uncalibrated.

## Artifact identity

- Model pack SHA-256: `c0bbc02e60985b978beaf982ba1661d58706d0ca89290a3b6dedf27c2258015e`
- Host reference SHA-256: `cba91857f90e48ae0b0dcf5badd2004de26da4b90f61480f263cdfe708bc2409`
- Ares log SHA-256: `2a703d0e532e223708f60094034ba0b6d820a96bbab0cac386ffd562a99d1304`
- ROM SHA-256: `1ae42835b244c2587dff85d451cf4a46719c13a73d1c34ad7806fd41dc52a68d`
- N64 RDRAM map: 4,194,304 bytes; Ares v148; decoder enabled through the `MODEL_WEIGHTS_FILE` DragonFS asset.

## Reproduction

From the repository root:

```sh
/Applications/Ares.app/Contents/MacOS/ares \
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=false \
  benchmarks/n64/results/tensor64-bench-model-decoder-hybrid-seed42-8word-full-logits-2026-10-01.z64 \
  > /tmp/tensor64-model-decoder-reproduction-8word-4m.log 2>&1
.venv/bin/python benchmarks/n64/summarize_model_decoder.py \
  --log /tmp/tensor64-model-decoder-reproduction-8word-4m.log \
  --reference benchmarks/n64/results/tensor64-model-decoder-host-reference-hybrid-seed42-8word-full-logits-greedy-100-2026-10-01.json \
  --rom benchmarks/n64/results/tensor64-bench-model-decoder-hybrid-seed42-8word-full-logits-2026-10-01.z64 \
  --report benchmarks/n64/build/model-decoder-reproduction-8word-4m.md
```
