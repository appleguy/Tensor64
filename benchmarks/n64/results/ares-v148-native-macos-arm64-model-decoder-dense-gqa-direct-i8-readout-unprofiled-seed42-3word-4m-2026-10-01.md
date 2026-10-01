# Tensor64 dense_gqa decoder capture — CPU INT8 plus direct INT8 RSP readout, Ares v148, 4 MiB

**Date:** 2026-10-01

**Scope:** complete 100-token greedy decode from the frozen dense_gqa seed-42 INT8 v2 pack, using scalar CPU INT8 non-readout projections plus direct compact-INT8 RSP vocabulary readout. Timed regions cover `decoder_step` forward passes; they exclude greedy selection, logging, heap sampling, and loop overhead. This is one Ares ROM capture; the median is across incremental token steps, not repeated independent runs. Component-level profiling is disabled in this capture. This is native macOS/arm64 Ares guest-counter evidence; no physical N64 or SummerCart64 performance is inferred.

## Result

- Prompt: `In 1945 Japan` (3 words, 4 tokenizer tokens).
- Host and N64 CPU INT8 plus direct INT8 RSP readout paths generated 100 tokens with **100 identical leading tokens**.
- First generated token: `264`; last: `264`. Generated-ID FNV-1a checksum: `a6e9bbdc`.
- Compared 200 top-two logit values with matching token IDs across 100 generated positions. Maximum absolute difference after rounding Ares values to 1e-6 is 0.026672086; maximum top-two margin difference is 0.027901037. Host top-two margins range from 0.00082159042 to 12.128314.
- This capture does not include selected-step full-logit vectors.
- Prompt-prefill forward steps: 4 calls to `decoder_step`, totaling 50,173,238 guest ticks (1.070 Ares seconds). The first generated token uses logits from the final prefill step. This implementation computes the full vocabulary logits at every prefill position.
- Incremental forward steps for outputs 1–99: min 12,630,777, median 14,060,279.0, mean 14,240,213.4, max 16,361,220 guest ticks per `decoder_step`. At 46,875,000 guest ticks/s, the mean is 0.304 Ares seconds per forward step. Greedy selection, heap sampling, output/log overhead, and main-loop work are outside the timed region; these counters do not represent full application output throughput or physical timing.
- RDRAM map: 4,194,304 bytes. Before decoder execution the residency profile used 3,232,168 B system heap and left 524,432 B free. Decoder heap snapshots: `uordblks` 3,232,448 B before, 3,232,448 B after, 3,232,448 B maximum sampled at 103 token-step boundaries; system heap free after decode 524,152 B. These snapshots do not include linked image sections or stack and are not a whole-process peak. This capture contains no selected full-logit records.
- Emulator warnings in the complete log: 0.
- Resident model: 2,477,200 B requested live allocation, including 393,216 B FP32 KV state, 0 B convolution history, and 78,720 B planned auxiliary workspace; 56 validated tensor records.

## Generated example

```text
In 1945 Japan , and the first time of the season , the first time of the season , the first time of the season . The following year , the team was the first time to be the first time in the season .


 = = = = =


 The first season of the season , the first time of the season , was the first time in the season . The following year , the team was the first time to be the first time in the season . The following year ,
```

The model continues to produce repetitive, weak WikiText-style text. This run establishes a working numerical/runtime path, not useful assistant behavior or an architecture-quality result.



## Comparison and implementation boundary

The host reference reads the exact packed checkpoint and uses per-row INT8 weights, dynamic symmetric INT8 activation quantization at each packed linear operator, FP32 row-scale epilogues, FP32 RMSNorm/nonlinear/state, incremental RoPE/GQA KV, and this mixer schedule: RoPE grouped-query attention in all six layers; no convolution state. The N64 path uses scalar CPU INT8 non-readout projections plus direct compact-INT8 RSP vocabulary readout. This is native Ares guest-counter evidence, not a calibrated N64 backend-speed result. The ROM embeds a fixed pretokenized prompt ID sequence; it does not yet tokenize arbitrary user text or implement a prompt-entry UI. This capture compares the selected top-two values at each generated step, not full-vocabulary logits. Separate full-logit reports cover selected decode states.

This fixed pretokenized prompt is one input fixture. This single-prompt capture does not include A→B→A reset/replay or context-boundary checks. Arbitrary tokenizer/UI support and physical N64 calibration remain open before runtime or architecture conclusions. The other miniature mixer variant remains the matched control.

## Artifact identity

- Model pack SHA-256: `d4c4d1724b521b4d7686201404e4d888555dadebc6bd8ab0977b3578d58a0b3b`
- Host reference SHA-256: `c00926426f6576dbe059a9d6530ca58a0dda0d0184f6f381c09217f6d86f7100`
- Ares log SHA-256: `2600d3d54036338644efaf08d30464ac9ae1b4bdedcc1d1154bfaa2a8a90b5d0`
- ROM SHA-256: `618ad24db918332f1d1e4cc201d2766db59be3c89a826582d4a2bac91da5c7be`
- N64 RDRAM map: 4,194,304 bytes; Ares v148; decoder enabled through the `MODEL_WEIGHTS_FILE` DragonFS asset.

## Reproduction

From the repository root:

```sh
/Applications/Ares.app/Contents/MacOS/ares \
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=false \
  benchmarks/n64/results/tensor64-bench-model-decoder-dense-gqa-direct-i8-readout-unprofiled-seed42-3word-2026-10-01.z64 \
  > /tmp/tensor64-model-decoder-reproduction-3word-4m.log 2>&1
.venv/bin/python benchmarks/n64/summarize_model_decoder.py \
  --log /tmp/tensor64-model-decoder-reproduction-3word-4m.log \
  --reference benchmarks/n64/results/tensor64-model-decoder-host-reference-dense-seed42-3word-greedy-100-2026-10-01.json \
  --rom benchmarks/n64/results/tensor64-bench-model-decoder-dense-gqa-direct-i8-readout-unprofiled-seed42-3word-2026-10-01.z64 \
  --report benchmarks/n64/build/model-decoder-reproduction-3word-4m.md
```
