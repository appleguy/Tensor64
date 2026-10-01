# Tensor64 dense_gqa decoder capture — CPU INT8 plus direct INT8 RSP readout, Ares v148, 4 MiB

**Date:** 2026-10-01

**Scope:** complete 100-token greedy decode from the frozen dense_gqa seed-42 INT8 v2 pack, using scalar CPU INT8 non-readout projections plus direct compact-INT8 RSP vocabulary readout. Timed regions cover `decoder_step` forward passes; they exclude greedy selection, logging, heap sampling, and loop overhead. This is one Ares ROM capture; the median is across incremental token steps, not repeated independent runs. Component-level profiling is disabled in this capture. This is native macOS/arm64 Ares guest-counter evidence; no physical N64 or SummerCart64 performance is inferred.

## Result

- Prompt: `In 1945 Japan` (3 words, 4 tokenizer tokens).
- Host and N64 CPU INT8 plus direct INT8 RSP readout paths generated 100 tokens with **100 identical leading tokens**.
- First generated token: `264`; last: `264`. Generated-ID FNV-1a checksum: `a6e9bbdc`.
- Compared 200 top-two logit values with matching token IDs across 100 generated positions. Maximum absolute difference after rounding Ares values to 1e-6 is 0.026672086; maximum top-two margin difference is 0.027901037. Host top-two margins range from 0.00082159042 to 12.128314.
- Compared 73,728 values across 9 complete 8,192-logit vectors at output ordinals [0, 49, 53, 55, 59, 71, 77, 80, 99]. Maximum absolute logit difference is 0.067192078; mean absolute difference is 0.0067458778. The full-vector top-two IDs match the host at every selected step.
- Prompt-prefill forward steps: 4 calls to `decoder_step`, totaling 50,223,367 guest ticks (1.071 Ares seconds). The first generated token uses logits from the final prefill step. This implementation computes the full vocabulary logits at every prefill position.
- Incremental forward steps for outputs 1–99: min 12,644,944, median 14,072,444.0, mean 14,249,452.6, max 16,364,807 guest ticks per `decoder_step`. At 46,875,000 guest ticks/s, the mean is 0.304 Ares seconds per forward step. Greedy selection, heap sampling, output/log overhead, and main-loop work are outside the timed region; these counters do not represent full application output throughput or physical timing.
- RDRAM map: 4,194,304 bytes. Before decoder execution the residency profile used 3,232,168 B system heap and left 523,760 B free. Decoder heap snapshots: `uordblks` 3,232,448 B before, 3,232,712 B after, 3,232,712 B maximum sampled at 103 token-step boundaries; system heap free after decode 523,216 B. These snapshots do not include linked image sections or stack and are not a whole-process peak. Selected full-logit diagnostic records can add logging-path allocations.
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

The host reference reads the exact packed checkpoint and uses per-row INT8 weights, dynamic symmetric INT8 activation quantization at each packed linear operator, FP32 row-scale epilogues, FP32 RMSNorm/nonlinear/state, incremental RoPE/GQA KV, and this mixer schedule: RoPE grouped-query attention in all six layers; no convolution state. The N64 path uses scalar CPU INT8 non-readout projections plus direct compact-INT8 RSP vocabulary readout. This is native Ares guest-counter evidence, not a calibrated N64 backend-speed result. The ROM embeds a fixed pretokenized prompt ID sequence; it does not yet tokenize arbitrary user text or implement a prompt-entry UI. The selected full-logit vectors compare all vocabulary outputs at a small set of decode positions; they do not establish model quality or replace lifecycle and physical-hardware checks.

This fixed pretokenized prompt is one input fixture. This single-prompt capture does not include A→B→A reset/replay or context-boundary checks. Arbitrary tokenizer/UI support and physical N64 calibration remain open before runtime or architecture conclusions. The other miniature mixer variant remains the matched control.

## Artifact identity

- Model pack SHA-256: `d4c4d1724b521b4d7686201404e4d888555dadebc6bd8ab0977b3578d58a0b3b`
- Host reference SHA-256: `54a5a27cea2da53bcc55e7adf2441039fdfbcc5efeb6f5630195f74cb14b0af0`
- Ares log SHA-256: `f7d2fb6a54319e0cfb9be0bcc7f7443bf908e227db56091d48fa5c50962d0be0`
- ROM SHA-256: `2cb4271b8e98af7e3264e692077b0ee4c1a93d03f15a9e5b54b3d19258bdc1da`
- N64 RDRAM map: 4,194,304 bytes; Ares v148; decoder enabled through the `MODEL_WEIGHTS_FILE` DragonFS asset.

## Reproduction

From the repository root:

```sh
/Applications/Ares.app/Contents/MacOS/ares \
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=false \
  benchmarks/n64/results/tensor64-bench-model-decoder-dense-gqa-direct-i8-readout-extended-full-logits-seed42-3word-2026-10-01.z64 \
  > /tmp/tensor64-model-decoder-reproduction-3word-4m.log 2>&1
.venv/bin/python benchmarks/n64/summarize_model_decoder.py \
  --log /tmp/tensor64-model-decoder-reproduction-3word-4m.log \
  --reference benchmarks/n64/results/tensor64-model-decoder-host-reference-dense-seed42-3word-extended-full-logits-greedy-100-2026-10-01.json \
  --rom benchmarks/n64/results/tensor64-bench-model-decoder-dense-gqa-direct-i8-readout-extended-full-logits-seed42-3word-2026-10-01.z64 \
  --report benchmarks/n64/build/model-decoder-reproduction-3word-4m.md
```
