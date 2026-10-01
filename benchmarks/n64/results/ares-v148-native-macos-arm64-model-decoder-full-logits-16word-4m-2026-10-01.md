# Tensor64 hybrid decoder capture — Ares v148, 4 MiB

**Date:** 2026-10-01

**Scope:** complete 100-token greedy decode from the frozen hybrid seed-42 INT8 v2 pack. Timed regions cover `decoder_step` forward passes; they exclude greedy selection, logging, heap sampling, and loop overhead. This is native macOS/arm64 Ares guest-counter evidence; no physical N64 or SummerCart64 performance is inferred.

## Result

- Prompt: `The main reason for the change was the growing cost of maintaining equipment across the region` (16 words, 18 tokenizer tokens).
- Host and N64 scalar C paths generated 100 tokens with **100 identical leading tokens**.
- First generated token: `272`; last: `427`. Generated-ID FNV-1a checksum: `d06b8f29`.
- Compared top-two logits with matching IDs at 200 positions. Maximum absolute difference after rounding Ares values to 1e-6 is 5.578125e-06; maximum top-two margin difference is 3.5115967e-06 across 100 positions. Host top-two margins range from 0.00072431564 to 11.845778.
- Compared 24,576 values across 3 complete 8,192-logit vectors at output ordinals [0, 49, 99]. Maximum absolute logit difference is 2.856145e-06; mean absolute difference is 2.5520941e-07. The full-vector top-two IDs match the host at every selected step.
- Prompt-prefill forward steps: 18 calls to `decoder_step`, totaling 330,378,694 guest ticks (7.048 Ares seconds). The first generated token uses logits from the final prefill step. This implementation computes the full vocabulary logits at every prefill position.
- Incremental forward steps for outputs 1–99: min 18,445,520, median 18,934,233.0, mean 19,011,502.9, max 19,768,204 guest ticks per `decoder_step`. At 46,875,000 guest ticks/s, the mean is 0.406 Ares seconds per forward step. Greedy selection, heap sampling, output/log overhead, and main-loop work are outside the timed region; these counters do not represent full application output throughput or physical timing.
- RDRAM map: 4,194,304 bytes. Before decoder execution the residency profile used 3,011,984 B system heap and left 746,392 B free. Decoder heap snapshots: `uordblks` 3,011,984 B before, 3,012,248 B after, 3,012,248 B maximum sampled at 117 token-step boundaries; system heap free after decode 746,128 B. These snapshots do not include linked image sections or stack and are not a whole-process peak. Full-vector capture emits diagnostic log records between steps, so its final heap counters include any logging-path allocations.
- Emulator warnings in the complete log: 0.

## Generated example

```text
The main reason for the change was the growing cost of maintaining equipment across the region .


 = = = = = = =


 The first of the first two @-@ year @-@ old CSP was a major @-@ term extension of the United States . The first of the first two were the largest of the first two @-@ year @-@ olds , and the first two were the largest of the first two @-@ year @-@ olds . The first of the first two were the largest of the first two @-@ year @-@ olds , and the first two were
```

The model continues to produce repetitive, weak WikiText-style text. This run establishes a working numerical/runtime path, not useful assistant behavior or an architecture-quality result.

## Comparison and implementation boundary

The host reference reads the exact packed checkpoint and uses per-row INT8 weights, dynamic symmetric INT8 activation quantization at each packed linear operator, FP32 row-scale epilogues, FP32 RMSNorm/nonlinear/recurrent state, incremental RoPE/GQA KV, and gated depthwise convolution. The N64 path currently performs scalar CPU INT8 dots; it does not yet use the RSP for full decoder projections. The ROM embeds a fixed pretokenized prompt ID sequence; it does not yet tokenize arbitrary user text or implement a prompt-entry UI. The selected full-logit vectors compare all vocabulary outputs at a small set of decode positions; they do not establish model quality or replace lifecycle and physical-hardware checks.

This fixed pretokenized prompt is one input fixture. Arbitrary tokenizer/UI support, reset/replay, context overflow, a dense-GQA control decoder, and measured RSP projection remain open before runtime or architecture conclusions. Physical hardware remains uncalibrated.

## Artifact identity

- Model pack SHA-256: `c0bbc02e60985b978beaf982ba1661d58706d0ca89290a3b6dedf27c2258015e`
- Host reference SHA-256: `193bce3a2786fdf5f72d46ee7376c49ac4b3e07efeb3ab2fcafb973939624071`
- Ares log SHA-256: `041163a67f477bf99d1c45ec599e272ad3a5df891d046eb462809c7a218ab52f`
- ROM SHA-256: `50f59f5d3afe195257b475a198fd4d8e679090f4456afeaf43f73a4f6838e88e`
- N64 RDRAM map: 4,194,304 bytes; Ares v148; decoder enabled through the `MODEL_WEIGHTS_FILE` DragonFS asset.

## Reproduction

From the repository root:

```sh
/Applications/Ares.app/Contents/MacOS/ares \
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=false \
  benchmarks/n64/results/tensor64-bench-model-decoder-hybrid-seed42-16word-full-logits-2026-10-01.z64 \
  > /tmp/tensor64-model-decoder-reproduction-16word-4m.log 2>&1
.venv/bin/python benchmarks/n64/summarize_model_decoder.py \
  --log /tmp/tensor64-model-decoder-reproduction-16word-4m.log \
  --reference benchmarks/n64/results/tensor64-model-decoder-host-reference-hybrid-seed42-16word-full-logits-greedy-100-2026-10-01.json \
  --rom benchmarks/n64/results/tensor64-bench-model-decoder-hybrid-seed42-16word-full-logits-2026-10-01.z64 \
  --report benchmarks/n64/build/model-decoder-reproduction-16word-4m.md
```
