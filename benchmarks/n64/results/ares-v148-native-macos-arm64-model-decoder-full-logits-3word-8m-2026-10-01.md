# Tensor64 hybrid decoder capture — Ares v148, 8 MiB

**Date:** 2026-10-01

**Scope:** complete 100-token greedy decode from the frozen hybrid seed-42 INT8 v2 pack. Timed regions cover `decoder_step` forward passes; they exclude greedy selection, logging, heap sampling, and loop overhead. This is native macOS/arm64 Ares guest-counter evidence; no physical N64 or SummerCart64 performance is inferred.

## Result

- Prompt: `In 1945 Japan` (3 words, 4 tokenizer tokens).
- Host and N64 scalar C paths generated 100 tokens with **100 identical leading tokens**.
- First generated token: `301`; last: `284`. Generated-ID FNV-1a checksum: `ec3df2ed`.
- Compared top-two logits with matching IDs at 200 positions. Maximum absolute difference after rounding Ares values to 1e-6 is 7.4429932e-06; maximum top-two margin difference is 3.1500244e-06 across 100 positions. Host top-two margins range from 0.0037150383 to 10.033556.
- Compared 24,576 values across 3 complete 8,192-logit vectors at output ordinals [0, 49, 99]. Maximum absolute logit difference is 3.8149414e-06; mean absolute difference is 5.5608396e-07. The full-vector top-two IDs match the host at every selected step.
- Prompt-prefill forward steps: 4 calls to `decoder_step`, totaling 73,137,159 guest ticks (1.560 Ares seconds). The first generated token uses logits from the final prefill step. This implementation computes the full vocabulary logits at every prefill position.
- Incremental forward steps for outputs 1–99: min 18,309,447, median 18,765,033.0, mean 18,828,650.6, max 19,528,659 guest ticks per `decoder_step`. At 46,875,000 guest ticks/s, the mean is 0.402 Ares seconds per forward step. Greedy selection, heap sampling, output/log overhead, and main-loop work are outside the timed region; these counters do not represent full application output throughput or physical timing.
- RDRAM map: 8,388,608 bytes. Before decoder execution the residency profile used 3,011,976 B system heap and left 4,940,848 B free. Decoder heap snapshots: `uordblks` 3,011,976 B before, 3,012,248 B after, 3,012,248 B maximum sampled at 103 token-step boundaries; system heap free after decode 4,940,576 B. These snapshots do not include linked image sections or stack and are not a whole-process peak. Full-vector capture emits diagnostic log records between steps, so its final heap counters include any logging-path allocations.
- Emulator warnings in the complete log: 0.

## Generated example

```text
In 1945 Japan = = =


 The first time of the season were the first time in the first season , and the first time the season was the first time in the first season . The first time , the team was the first time in the first time , and the first time the season was the first time in the first time . The team was the first time in the first season , and the first time the season was the first time in the first time . The team was the first time in
```

The model continues to produce repetitive, weak WikiText-style text. This run establishes a working numerical/runtime path, not useful assistant behavior or an architecture-quality result.

## Comparison and implementation boundary

The host reference reads the exact packed checkpoint and uses per-row INT8 weights, dynamic symmetric INT8 activation quantization at each packed linear operator, FP32 row-scale epilogues, FP32 RMSNorm/nonlinear/recurrent state, incremental RoPE/GQA KV, and gated depthwise convolution. The N64 path currently performs scalar CPU INT8 dots; it does not yet use the RSP for full decoder projections. The ROM embeds a fixed pretokenized prompt ID sequence; it does not yet tokenize arbitrary user text or implement a prompt-entry UI. The selected full-logit vectors compare all vocabulary outputs at a small set of decode positions; they do not establish model quality or replace lifecycle and physical-hardware checks.

This fixed pretokenized prompt is one input fixture. Arbitrary tokenizer/UI support, reset/replay, context overflow, a dense-GQA control decoder, and measured RSP projection remain open before runtime or architecture conclusions. Physical hardware remains uncalibrated.

## Artifact identity

- Model pack SHA-256: `c0bbc02e60985b978beaf982ba1661d58706d0ca89290a3b6dedf27c2258015e`
- Host reference SHA-256: `716cf85bc6257664a7e5ed070c56b8af9eab1efc56e6227b8edaea1267c3797a`
- Ares log SHA-256: `aa471f2f389854284a96d2714dcad8aa7ebb100d00fae915916a63df2db556f9`
- ROM SHA-256: `35bdcb5b3eee3fcfd2384b794897597bab5c3330b0b71949ea93c6f6aeae294b`
- N64 RDRAM map: 8,388,608 bytes; Ares v148; decoder enabled through the `MODEL_WEIGHTS_FILE` DragonFS asset.

## Reproduction

From the repository root:

```sh
/Applications/Ares.app/Contents/MacOS/ares \
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=true \
  benchmarks/n64/results/tensor64-bench-model-decoder-hybrid-seed42-3word-full-logits-2026-10-01.z64 \
  > /tmp/tensor64-model-decoder-reproduction-3word-8m.log 2>&1
.venv/bin/python benchmarks/n64/summarize_model_decoder.py \
  --log /tmp/tensor64-model-decoder-reproduction-3word-8m.log \
  --reference benchmarks/n64/results/tensor64-model-decoder-host-reference-hybrid-seed42-3word-full-logits-greedy-100-2026-10-01.json \
  --rom benchmarks/n64/results/tensor64-bench-model-decoder-hybrid-seed42-3word-full-logits-2026-10-01.z64 \
  --report benchmarks/n64/build/model-decoder-reproduction-3word-8m.md
```
