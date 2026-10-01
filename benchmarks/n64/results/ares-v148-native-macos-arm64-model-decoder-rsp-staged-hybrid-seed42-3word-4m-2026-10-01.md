# Tensor64 hybrid decoder capture — staged INT8→INT16 RSP GEMV, Ares v148, 4 MiB

**Date:** 2026-10-01

**Scope:** complete 100-token greedy decode from the frozen hybrid seed-42 INT8 v2 pack, using RSP INT16 GEMV with per-tile INT8 weight staging. Timed regions cover `decoder_step` forward passes; they exclude greedy selection, logging, heap sampling, and loop overhead. This is one Ares ROM capture; the median is across incremental token steps, not repeated independent runs. Component-level profiling is enabled in this capture. This is native macOS/arm64 Ares guest-counter evidence; no physical N64 or SummerCart64 performance is inferred.

## Result

- Prompt: `In 1945 Japan` (3 words, 4 tokenizer tokens).
- Host and N64 staged INT8→INT16 RSP GEMV paths generated 100 tokens with **100 identical leading tokens**.
- First generated token: `301`; last: `284`. Generated-ID FNV-1a checksum: `ec3df2ed`.
- Compared 200 top-two logit values with matching token IDs across 100 generated positions. Maximum absolute difference after rounding Ares values to 1e-6 is 7.4429932e-06; maximum top-two margin difference is 3.1500244e-06. Host top-two margins range from 0.0037150383 to 10.033556.
- This capture does not include selected-step full-logit vectors.
- Prompt-prefill forward steps: 4 calls to `decoder_step`, totaling 92,964,770 guest ticks (1.983 Ares seconds). The first generated token uses logits from the final prefill step. This implementation computes the full vocabulary logits at every prefill position.
- Incremental forward steps for outputs 1–99: min 23,265,281, median 23,735,246.0, mean 23,799,359.3, max 24,516,202 guest ticks per `decoder_step`. At 46,875,000 guest ticks/s, the mean is 0.508 Ares seconds per forward step. Greedy selection, heap sampling, output/log overhead, and main-loop work are outside the timed region; these counters do not represent full application output throughput or physical timing.
- RDRAM map: 4,194,304 bytes. Before decoder execution the residency profile used 3,011,984 B system heap and left 744,856 B free. Decoder heap snapshots: `uordblks` 3,012,544 B before, 3,012,544 B after, 3,012,544 B maximum sampled at 103 token-step boundaries; system heap free after decode 744,296 B. These snapshots do not include linked image sections or stack and are not a whole-process peak. This capture contains no selected full-logit records.
- Emulator warnings in the complete log: 0.

## Generated example

```text
In 1945 Japan = = =


 The first time of the season were the first time in the first season , and the first time the season was the first time in the first season . The first time , the team was the first time in the first time , and the first time the season was the first time in the first time . The team was the first time in the first season , and the first time the season was the first time in the first time . The team was the first time in
```

The model continues to produce repetitive, weak WikiText-style text. This run establishes a working numerical/runtime path, not useful assistant behavior or an architecture-quality result.

## Linear projection profile

The profile counters cover named intervals inside `linear()`. `total_ticks` also includes tensor lookup and small bookkeeping intervals, so the component columns do not sum exactly to it. `rsp_command_wait_ticks` includes block dispatch, DMA, RSP work, and `rspq_wait()`; it is not an isolated RSP compute time.

| Phase | Role | Calls | Total ticks | Quantize | CPU dot + FP32 epilogue | Activation widen | Weight staging | RSP command + wait | FP32 epilogue | Unclassified |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill | mixer | 64 | 16,943,337 | 666,456 | 0 | 41,120 | 11,535,501 | 4,100,062 | 449,565 | 150,633 |
| prefill | ffn | 72 | 27,110,998 | 996,977 | 0 | 61,821 | 18,802,834 | 6,493,659 | 584,767 | 170,940 |
| prefill | readout | 4 | 46,610,826 | 40,891 | 0 | 2,564 | 33,318,642 | 11,847,806 | 1,382,884 | 18,039 |
| decode | mixer | 1,584 | 419,152,786 | 16,605,716 | 0 | 1,017,024 | 285,231,991 | 101,435,255 | 11,112,139 | 3,750,661 |
| decode | ffn | 1,782 | 670,970,859 | 24,642,481 | 0 | 1,529,350 | 465,401,017 | 160,724,809 | 14,465,644 | 4,207,558 |
| decode | readout | 99 | 1,153,591,696 | 1,011,964 | 0 | 63,459 | 824,554,460 | 293,259,382 | 34,254,098 | 448,333 |

Across the 99 incremental `decoder_step` calls, the profiled linear operators account for 2,243,715,341 ticks (22,663,791 ticks per forward call). Nonlinearities, embedding/readout-adjacent work, attention, and the rest of each decoder step remain outside these linear totals.

RSP block setup was 2,730 ticks for 2 reusable blocks (weight tile 2,048 B; K=128 rows/tile 8; K=256 rows/tile 4); this marker is outside decoder-step timing.

## Comparison and implementation boundary

The host reference reads the exact packed checkpoint and uses per-row INT8 weights, dynamic symmetric INT8 activation quantization at each packed linear operator, FP32 row-scale epilogues, FP32 RMSNorm/nonlinear/recurrent state, incremental RoPE/GQA KV, and gated depthwise convolution. The N64 path uses RSP INT16 GEMV with per-tile INT8 weight staging. This measures the current synchronous staged projection route under Ares. It does not establish that this route, another RSP kernel, or any backend is faster on N64 hardware. The ROM embeds a fixed pretokenized prompt ID sequence; it does not yet tokenize arbitrary user text or implement a prompt-entry UI. This capture compares the selected top-two values at each generated step, not full-vocabulary logits. Separate full-logit reports cover selected decode states.

This fixed pretokenized prompt is one input fixture. A separate scalar-CPU capture covers A→B→A reset/replay and context-boundary checks; the staged RSP route has not yet been exercised through those cases. Arbitrary tokenizer/UI support, a dense-GQA control decoder, and physical N64 calibration remain open before runtime or architecture conclusions.

## Artifact identity

- Model pack SHA-256: `c0bbc02e60985b978beaf982ba1661d58706d0ca89290a3b6dedf27c2258015e`
- Host reference SHA-256: `817f42bdaba4a0a352b5bc3d8355a096a44a8c6fd655fa9ad67872189073d790`
- Ares log SHA-256: `af195f0ad579915c02f5d54af8a35106e3542e637bc2443cbe6b16a582915e96`
- ROM SHA-256: `ea02441ec4596946c7cb8fa63dc43674a9bd796da13e047c0ee28dac1af952f3`
- N64 RDRAM map: 4,194,304 bytes; Ares v148; decoder enabled through the `MODEL_WEIGHTS_FILE` DragonFS asset.

## Reproduction

From the repository root:

```sh
/Applications/Ares.app/Contents/MacOS/ares \
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=false \
  benchmarks/n64/results/tensor64-bench-model-decoder-rsp-staged-hybrid-seed42-3word-2026-10-01.z64 \
  > /tmp/tensor64-model-decoder-reproduction-3word-4m.log 2>&1
.venv/bin/python benchmarks/n64/summarize_model_decoder.py \
  --log /tmp/tensor64-model-decoder-reproduction-3word-4m.log \
  --reference benchmarks/n64/results/tensor64-model-decoder-host-reference-hybrid-seed42-3word-greedy-100-2026-10-01.json \
  --rom benchmarks/n64/results/tensor64-bench-model-decoder-rsp-staged-hybrid-seed42-3word-2026-10-01.z64 \
  --report benchmarks/n64/build/model-decoder-reproduction-3word-4m.md
```
